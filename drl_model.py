# -*- coding: utf-8 -*-
"""
drl_model.py
DRL强化学习模块：BiGRU-CTCN-MHA + PPO + 贝叶斯优化 + 周度滚动窗口
功能：基于FNN选股结果，利用日度量价数据进行周度权重优化
交易规则：周五收盘计算目标权重，下周一开盘调仓，每日开盘校准回目标权重
考虑交易成本（仅权重变动部分），剔除ST/停牌/一字板，早停机制
"""

import os
import logging
import pandas as pd
import numpy as np
import hashlib
import pickle
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import autocast, GradScaler
from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args
import config as cfg
from datetime import timedelta
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional
from risk_manager import calc_turbulence_index, risk_control, plot_turbulence
UNIFIED_HP_CACHE = os.path.join(cfg.CACHE_DIR, "drl_all_best_params.json")

# 配置日志
# 配置日志：仅输出到文件，不输出到控制台
logger = logging.getLogger("DRL")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    log_file = os.path.join(cfg.LOG_PATH, "drl_model.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


# ===================== 模型定义：BiGRU-CTCN-MHA =====================
class PolicyNetwork(nn.Module):
    """
    策略网络：BiGRU + CTCN + MultiHeadAttention
    输入：(batch, seq_len, input_dim)
        其中 input_dim = n_assets * 4 (每个资产的OHLC四个通道，已展平)
    输出：(batch, n_assets) 经过softmax的资产权重向量
    参考论文：Optimizing stock portfolios with deep reinforcement learning after FNN-based fundamental analysis
    """
    def __init__(self, input_dim: int, n_assets: int,
                 gru_hidden: int = 64, gru_layers: int = 1,
                 ctcn_channels: int = 32, kernel_size: int = 3,
                 mha_heads: int = 4, mha_drop: float = 0.2):
        super().__init__()
        self.n_assets = n_assets

        # BiGRU层：双向GRU捕获时序依赖
        self.gru = nn.GRU(input_dim, gru_hidden, gru_layers,
                          batch_first=True, bidirectional=True)
        gru_out_dim = gru_hidden * 2  # 双向拼接

        # CTCN层：时间卷积网络，使用Conv1d在时间维度上提取局部模式
        # 注意：输入形状 (batch, gru_out_dim, seq_len)，需先转置
        self.ctcn = nn.Conv1d(gru_out_dim, ctcn_channels, kernel_size,
                              padding=kernel_size // 2)

        # MultiHeadAttention：增强“跨资产”特征交互
        self.mha = nn.MultiheadAttention(ctcn_channels, mha_heads,
                                         dropout=mha_drop, batch_first=True)

        # 输出层：将最后一个时间步的特征映射到n_assets维，经softmax得到权重
        self.out = nn.Linear(ctcn_channels, n_assets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_dim)  其中 input_dim = n_assets * 4
        返回：(batch, n_assets) 权重向量（和为1，非负）
        """
        # BiGRU
        gru_out, _ = self.gru(x)                     # (batch, seq_len, gru_out_dim)
        gru_out = gru_out.transpose(1, 2)            # (batch, gru_out_dim, seq_len)

        # CTCN
        ctc_out = self.ctcn(gru_out)                 # (batch, ctcn_channels, seq_len)
        ctc_out = ctc_out.transpose(1, 2)            # (batch, seq_len, ctcn_channels)

        # MHA
        attn_out, _ = self.mha(ctc_out, ctc_out, ctc_out)  # (batch, seq_len, ctcn_channels)

        # 取最后一个时间步的输出
        last_out = attn_out[:, -1, :]                # (batch, ctcn_channels)

        # 输出层 + softmax
        logits = self.out(last_out)                  # (batch, n_assets)
        weights = torch.softmax(logits, dim=-1)      # 权重和为1
        return weights


class ValueNetwork(nn.Module):
    """
    Critic网络：结构与PolicyNetwork相同，但输出单一标量值V(s)
    用于PPO中的优势函数估计
    """
    def __init__(self, input_dim: int,
                 gru_hidden: int = 64, gru_layers: int = 1,
                 ctcn_channels: int = 32, kernel_size: int = 3,
                 mha_heads: int = 4, mha_drop: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(input_dim, gru_hidden, gru_layers,
                          batch_first=True, bidirectional=True)
        gru_out_dim = gru_hidden * 2
        self.ctcn = nn.Conv1d(gru_out_dim, ctcn_channels, kernel_size,
                              padding=kernel_size // 2)
        self.mha = nn.MultiheadAttention(ctcn_channels, mha_heads,
                                         dropout=mha_drop, batch_first=True)
        # 价值头：两层全连接
        self.fc = nn.Sequential(
            nn.Linear(ctcn_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x)
        gru_out = gru_out.transpose(1, 2)
        ctc_out = self.ctcn(gru_out)
        ctc_out = ctc_out.transpose(1, 2)
        attn_out, _ = self.mha(ctc_out, ctc_out, ctc_out)
        last_out = attn_out[:, -1, :]
        value = self.fc(last_out)
        return value.squeeze(-1)  # (batch,)


# ===================== PPO算法封装 =====================
class PPOAgent:
    """
    PPO算法实现，包含Clipped Surrogate Objective和GAE优势估计
    参数均来自config.DRL_BAYES_PARAMS
    """
    def __init__(self,
                 policy_net: PolicyNetwork,
                 value_net: ValueNetwork,
                 lr: float,
                 gamma: float,
                 lam: float,
                 clip_eps: float,
                 epochs: int,
                 batch_size: int,
                 device: torch.device):
        self.policy_net = policy_net
        self.value_net = value_net
        self.optimizer = optim.Adam(
            list(policy_net.parameters()) + list(value_net.parameters()), lr=lr
        )
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self.scaler = GradScaler() if device.type == 'cuda' else None

    def update(self,
               states: torch.Tensor,
               actions: torch.Tensor,
               log_probs_old: torch.Tensor,
               returns: torch.Tensor,
               advantages: torch.Tensor,
               show_progress=False) -> float:
        """
        PPO更新步骤，使用mini-batch进行多轮优化
        返回平均损失
        """
        dataset = TensorDataset(states, actions, log_probs_old, returns, advantages)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0, pin_memory=False)
        total_loss = 0.0
        # 确保网络处于训练模式（因为 collect_trajectory 里用了 eval，这里必须切回来）
        self.policy_net.train()
        self.value_net.train()

        epoch_iter = range(self.epochs)
        if show_progress:
            from tqdm import tqdm
            epoch_iter = tqdm(epoch_iter, desc="PPO更新", unit="epoch", leave=True)
        for _ in epoch_iter:
            epoch_loss = 0.0
            for s_batch, a_batch, lp_old_batch, ret_batch, adv_batch in loader:
                s_batch = s_batch.to(self.device)
                a_batch = a_batch.to(self.device)
                lp_old_batch = lp_old_batch.to(self.device)
                ret_batch = ret_batch.to(self.device)
                adv_batch = adv_batch.to(self.device)

                self.optimizer.zero_grad()
                if self.scaler is not None:
                    with autocast(device_type=self.device.type):
                        # 前向计算 (Forward)
                        probs = self.policy_net(s_batch)
                        alpha = probs + 1e-8
                        dist = torch.distributions.Dirichlet(alpha)
                        log_probs_new = dist.log_prob(a_batch)
                        entropy = dist.entropy().mean()
                        values = self.value_net(s_batch).squeeze()

                        # 损失计算 (PPO Clipped Loss)
                        ratio = torch.exp(log_probs_new - lp_old_batch)
                        surr1 = ratio * adv_batch
                        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_batch
                        policy_loss = -torch.min(surr1, surr2).mean()
                        # 价值损失
                        value_loss = nn.MSELoss()(values, ret_batch)
                        # 总损失（鼓励探索的熵正则项）
                        loss = policy_loss + 0.5 * value_loss - 0.05 * entropy

                    # ---------- 反向传播 (Backward) ----------
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    probs = self.policy_net(s_batch)
                    alpha = probs + 1e-8
                    dist = torch.distributions.Dirichlet(alpha)
                    log_probs_new = dist.log_prob(a_batch)
                    entropy = dist.entropy().mean()
                    values = self.value_net(s_batch).squeeze()
                    ratio = torch.exp(log_probs_new - lp_old_batch)
                    surr1 = ratio * adv_batch
                    surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_batch
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = nn.MSELoss()(values, ret_batch)
                    loss = policy_loss + 0.5 * value_loss - 0.05 * entropy
                    loss.backward()
                    self.optimizer.step()
                epoch_loss += loss.item()
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.5)

            total_loss += epoch_loss / len(loader)
            if show_progress:
                epoch_iter.set_postfix(avg_loss=total_loss / (_ + 1))
        return total_loss / self.epochs


# ===================== 数据预处理与环境交互 =====================
def build_state_tensor(df_quote: pd.DataFrame,
                       stock_list: List[str],
                       df_csi800: pd.DataFrame,          # 新增：中证800指数数据
                       lookback: int = 10) -> Dict[pd.Timestamp, torch.Tensor]:
    """
    根据给定股票列表，从量价数据中提取OHLC价格，构建状态张量。
    返回字典: {日期: tensor of shape (n_assets, 4, lookback)}
    其中 n_assets = len(stock_list) + 1 (包含现金)
    现金资产价格恒为1，收益率由无风险利率确定（在奖励中体现）。

    重要：数据缺失日（剔除/停牌）不做填充，而是通过前向填充保留最近有效值，
          但在实际交易中会通过可交易过滤处理。这里的状态构建仅用于提供历史价格信息。
    """
    # 筛选股票
    df = df_quote[df_quote['stock_code'].isin(stock_list)].copy()
    df = df.sort_values(['stock_code', 'date'])

    # 准备中证800指数收盘价序列（index=date，列名='close'）
    csi_close = df_csi800.set_index('date')['close'].sort_index()

    # 构建每个价格列的pivot表 (index=date, columns=stock_code)
    pivots = {}
    for price_col in ['open', 'high', 'low', 'close']:
        piv = df.pivot(index='date',
                       columns='stock_code',
                       values=price_col)
        piv = piv.reindex(columns=stock_list)  # 确保所有股票列都存在，缺失填 NaN

        # 1. 指数调整：对每个停牌日（原始 NaN）用指数比例填充
        # 停牌股票指数估值计算公式为：调整价格=停牌价格×（所属行业指数最新收盘价/所属行业指数停牌日收盘价
        piv_filled = piv.copy()
        for stk in piv_filled.columns:
            series = piv_filled[stk]
            # 找到所有缺失位置
            nan_dates = series[series.isna()].index
            if len(nan_dates) == 0:
                continue
            # 找到停牌前最后一个有效日期和价格
            valid_dates = series.dropna().index
            if len(valid_dates) == 0:
                continue
            # 对每个缺失日期，找到最近的前一个有效日期
            for d in nan_dates:
                # noinspection PyTypeChecker
                last_valid_date = valid_dates[valid_dates < d][-1] if any(valid_dates < d) else None
                if last_valid_date is None:
                    continue
                last_valid_price = series[last_valid_date]
                if d in csi_close.index and last_valid_date in csi_close.index:
                    csi_ratio = csi_close[d] / csi_close[last_valid_date]
                    piv_filled.loc[d, stk] = last_valid_price * csi_ratio
                    # 如果指数数据缺失，则暂不填充（后续统一前向填充）

        # 2. 前向+后向填充所有缺失值：消除所有剩余 NaN（不影响交易决策，因交易时会被过滤）
        #    - ffill: 停牌日沿用前一日价格（符合业界惯例）
        #    - bfill: 处理数据起始部分的缺失（如上市前日期）
        piv_filled = piv_filled.fillna(method='ffill').fillna(method='bfill')
        # 3. 将处理好的完整价格表存入 pivots 字典，供后续构建状态张量使用
        pivots[price_col] = piv_filled

    # 获取所有日期（对齐）
    dates = pivots['open'].index

    # 现金资产：价格恒为1，占据第一列
    cash_df = pd.DataFrame(1.0, index=dates, columns=['CASH'])
    for k in pivots:
        pivots[k] = pd.concat([cash_df, pivots[k]], axis=1)

    # 构建滚动窗口状态张量
    states = {}
    # 转换为numpy数组加速
    open_arr = pivots['open'].values  # (T, n_assets)
    high_arr = pivots['high'].values
    low_arr = pivots['low'].values
    close_arr = pivots['close'].values

    # n_assets = open_arr.shape[1]
    for i in range(lookback, len(dates)):
        date = dates[i]
        # 获取窗口切片 (lookback, n_assets)
        win_open = open_arr[i-lookback:i, :]
        win_high = high_arr[i-lookback:i, :]
        win_low = low_arr[i-lookback:i, :]
        win_close = close_arr[i-lookback:i, :]
        # 避免除零
        win_open = np.nan_to_num(win_open, nan=0.0)
        win_high = np.nan_to_num(win_high, nan=0.0)
        win_low = np.nan_to_num(win_low, nan=0.0)
        win_close = np.nan_to_num(win_close, nan=0.0)

        # 归一化：除以窗口最后一日的收盘价（避免前视偏差：使用i-1日收盘价）
        # 注意：这里用i-1日的收盘价进行归一化，使得状态反映相对于最近收盘的变化
        last_close = close_arr[i-1, :]  # (n_assets,)
        # 避免除零
        last_close = np.nan_to_num(last_close, nan=1.0)
        last_close = np.where(last_close == 0, 1.0, last_close)

        # 对每个价格序列分别归一化
        norm_open = win_open / last_close - 1.0
        norm_high = win_high / last_close - 1.0
        norm_low = win_low / last_close - 1.0
        norm_close = win_close / last_close - 1.0

        # 堆叠为 (n_assets, 4, lookback)
        state_tensor = np.stack([norm_open.T, norm_high.T, norm_low.T, norm_close.T], axis=1)
        states[date] = torch.tensor(state_tensor, dtype=torch.float32)

    return states


def compute_return_matrix(df_quote: pd.DataFrame,
                          stock_list: List[str],
                          dates: List[pd.Timestamp],
                          rf_daily: pd.Series,
                          log_returns=True
                          ) -> pd.DataFrame:
    """
    计算每日收益率矩阵 (index=date, columns=stock_code + 'CASH')
    现金收益率使用无风险利率rf_daily（日度）。
    停牌日收益率为0（不参与计算，但实际交易时会被过滤）。
    """
    df = df_quote[df_quote['stock_code'].isin(stock_list)].copy()
    ret_piv = df.pivot(index='date',
                       columns='stock_code',
                       values='return_with_div')
    # 新增：强制保留所有股票列，缺失填 0
    ret_piv = ret_piv.reindex(columns=stock_list, fill_value=0.0)
    # 重新索引到所有交易日，缺失填0
    ret_piv = ret_piv.reindex(dates).fillna(0.0)

    # 加入现金列
    cash_ret = rf_daily.reindex(dates).fillna(0.0).rename('CASH')
    ret_matrix = pd.concat([cash_ret, ret_piv], axis=1)
    return ret_matrix

# ===================== 辅助函数：轨迹收集与GAE计算 =====================
# -*- coding: utf-8 -*-
"""
drl_model.py 接续部分：修正后的贝叶斯优化目标函数及相关辅助函数
采用连续动作空间（Dirichlet分布），正确计算交易成本与奖励函数。
"""
def sanitize_best_params(params: dict) -> dict:
    """
    归一化超参数字典：
    - 将所有 numpy 类型转为 Python 原生类型
    - 确保 `ctcn_channels` 能被 `mha_heads` 整除（向上取整）
    """
    # 类型转换
    for k in list(params.keys()):
        v = params[k]
        if isinstance(v, np.integer):
            params[k] = int(v)
        elif isinstance(v, np.floating):
            params[k] = float(v)
        elif isinstance(v, np.ndarray):
            params[k] = v.item()
    # 整除修正
    c = params['ctcn_channels']
    h = params['mha_heads']
    if c % h != 0:
        params['ctcn_channels'] = c + (h - c % h)
    return params



def collect_trajectory(policy_net: PolicyNetwork,
                       value_net: ValueNetwork,
                       states_dict: Dict[pd.Timestamp, torch.Tensor],
                       returns_matrix: pd.DataFrame,
                       dates: List[pd.Timestamp],
                       stock_list: List[str],
                       n_assets: int,
                       gamma: float,
                       lam: float,
                       risk_lambda: float,          # 相对收益项系数 λ
                       device: torch.device,
                       max_steps: Optional[int] = None,
                       show_progress: bool = False
                       ) -> Dict[str, torch.Tensor]:
    """
    使用当前策略与环境交互，收集一条轨迹（一个episode）。
    动作采样：动作空间为连续权重向量（和为1，非负），使用Dirichlet分布进行随机采样。
    奖励函数：R_t = r_t + λ * (ρ_t - ρ_t^EW)，包含相对等权组合的超额收益项：
            r_t: 当日净收益率 (portfolio return - transaction cost)
            ρ_t: 策略组合总收益率
            ρ_t^EW: 等权组合总收益率
    交易成本：仅对权重变动部分收取双边成本 (cfg.TRANSACTION_COST_SINGLE)

    参数：
        policy_net: 策略网络
        value_net: 价值网络
        states_dict: 日期->状态张量 (n_assets, 4, lookback) 的映射
        returns_matrix: 收益率矩阵，index=日期，columns=资产（含CASH）
        dates: 有序的交易日列表
        stock_list: 当前股票池（不含CASH），用于构建等权组合
        n_assets: 资产总数（含CASH，索引0为现金）
        gamma: 折扣因子
        lam: GAE lambda
        risk_lambda: 相对收益系数 λ（来自贝叶斯优化）
        device: 计算设备
        max_steps: 最大步数，若为None则使用全部日期
    返回：
        trajectory: 包含 'states', 'actions', 'log_probs', 'rewards', 'values',
                   'returns', 'advantages' 的张量字典，形状均为 (T, ...)
    """
    policy_net.eval()
    value_net.eval()

    if max_steps is None:
        max_steps = len(dates) - 1

    states_list, actions_list, log_probs_list, rewards_list, values_list = [], [], [], [], []

    # 初始权重：全现金
    current_weights = torch.zeros(n_assets, device=device)
    current_weights[0] = 1.0

    # 构建等权组合权重（仅股票部分，不含现金，现金权重为0）
    n_stocks = len(stock_list)
    ew_weights = torch.zeros(n_assets, device=device)
    ew_weights[1:] = 1.0 / n_stocks   # 等权分配于股票部分

    # 使用 tqdm 显示轨迹收集进度
    # 进度条按需创建
    if show_progress:
        progress_bar = tqdm(range(min(max_steps, len(dates) - 1)),
                            desc="收集轨迹", unit="步", leave=True)
    else:
        progress_bar = range(min(max_steps, len(dates) - 1))
    for t in progress_bar:
        date = dates[t]
        next_date = dates[t + 1]

        # 状态构建：将 (n_assets, 4, lookback) 展平为 (1, lookback, n_assets*4)，
        # 并拼接当前权重信息
        state_mat = states_dict[date].to(device)           # (n_assets, 4, lookback)
        lookback = state_mat.shape[2]
        # 将价格通道展平：形状变为 (1, lookback, n_assets * 4)
        state_flat = state_mat.permute(2, 0, 1).reshape(1, lookback, -1)

        # 拼接当前权重信息作为状态的一部分（重复lookback次）
        weight_repeated = current_weights.unsqueeze(0).unsqueeze(0).repeat(1, lookback, 1)  # (1, lookback, n_assets)
        state_input = torch.cat([state_flat, weight_repeated], dim=-1)   # (1, lookback, n_assets*4 + n_assets)

        # 混合精度策略前向：# 前向推导动作概率与状态价值
        with torch.no_grad():
                action_probs = policy_net(state_input).squeeze(0)   # (n_assets,)
                value = value_net(state_input).squeeze(0)           # scalar

        # 使用Dirichlet分布进行随机动作采样（保证权重和为1且非负）
        alpha = action_probs + 1e-8   # 避免0
        dirichlet_dist = torch.distributions.Dirichlet(alpha)
        target_weights = dirichlet_dist.rsample()   # 重参数化采样，支持梯度（虽然此处无梯度）
        log_prob = dirichlet_dist.log_prob(target_weights)

        target_weights = torch.clamp(target_weights, min=0)  # 确保非负
        if target_weights[0] > 0.2:  # 限制现金 ≤20%
            extra = target_weights[0] - 0.2
            target_weights[0] = 0.2
            target_weights[1:] += extra / (n_assets - 1)

        # ---------- 交易成本计算 ----------
        # 权重变动绝对值之和
        # 采用双边交易成本（买入卖出各0.1%），符合config中TRANSACTION_COST_SINGLE=0.001
        turnover = torch.abs(target_weights[1:] - current_weights[1:]).sum().item()
        cost_rate = turnover * cfg.TRANSACTION_COST_SINGLE

        # ---------- 下一日收益 ----------
        ret_vec = torch.tensor(returns_matrix.loc[next_date].values,
                               dtype=torch.float32, device=device)
        # 组合收益率（不含成本）
        portfolio_return = torch.dot(target_weights, ret_vec)
        # 等权组合收益率
        ew_return = torch.dot(ew_weights, ret_vec)

        # 扣除成本后的净收益率
        net_return = portfolio_return - cost_rate

        # 对数净收益 r_t = ln(1 + net_return)
        log_net_return = torch.log(1 + net_return)

        # ---------- 奖励函数（含相对收益项） ----------
        # R_t = r_t + λ * (ρ_t - ρ_t^EW)
        # 这里使用净收益率作为r_t（对数收益率近似为简单收益率，因日收益率较小）
        reward = log_net_return + risk_lambda * (portfolio_return - ew_return)
        # 新增：如果现金占比过高，施加惩罚，鼓励分散持仓
        cash_weight = target_weights[0].item()
        reward = reward - cfg.CASH_PENALTY * cash_weight  # 惩罚，可根据效果调整惩罚系数（如 0.02、0.05、0.1等）

        # 强化交易成本惩罚，遏制高频换手
        reward = reward - cfg.COST_PENALTY * turnover

        # 记录
        states_list.append(state_input.squeeze(0).cpu())   # (lookback, input_dim)
        actions_list.append(target_weights.cpu())          # (n_assets,)
        log_probs_list.append(log_prob.cpu())
        rewards_list.append(reward.cpu())
        values_list.append(value.cpu())


        current_weights = target_weights
        # 更新当前权重和进度条后缀
        if show_progress and t % 50 == 0:
            progress_bar.set_postfix_str(f"Reward: {reward.item():.6f}")

    # 转换为设备张量
    states = torch.stack(states_list).to(device)        # (T, lookback, input_dim)
    actions = torch.stack(actions_list).to(device)      # (T, n_assets)
    log_probs = torch.stack(log_probs_list).to(device)  # (T,)
    rewards = torch.stack(rewards_list).to(device)      # (T,)
    values = torch.stack(values_list).to(device)        # (T,)

    # 计算GAE优势函数和回报（rewards/values 已在 device 上，compute_gae 内部创建的张量也会在相同设备）
    returns, advantages = compute_gae(rewards, values, gamma, lam, device)
    trajectory = {
        'states': states,
        'actions': actions,
        'log_probs': log_probs,
        'rewards': rewards,
        'values': values,
        'returns': returns,
        'advantages': advantages
    }
    return trajectory


def compute_gae(rewards: torch.Tensor,
                values: torch.Tensor,
                gamma: float,
                lam: float,
                device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算广义优势估计（GAE）和折扣回报。
    参数：
        rewards: (T,) 奖励序列
        values: (T,) 状态价值序列
        gamma: 折扣因子
        lam: GAE lambda
    返回：
        returns: (T,) 折扣回报
        advantages: (T,) 优势函数（已标准化）
    """
    T = len(rewards)
    returns = torch.zeros(T, device=device)
    advantages = torch.zeros(T, device=device)

    gae = 0.0
    next_value = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        returns[t] = advantages[t] + values[t]
        next_value = values[t]

    # 标准化优势以稳定训练
    if advantages.std() > 1e-8:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return returns, advantages


def evaluate_policy(policy_net: PolicyNetwork,                     #待评估的策略网络
                    states_dict: Dict[pd.Timestamp, torch.Tensor], #验证集的状态字典（日期→张量）
                    returns_matrix: pd.DataFrame,                  #验证集的收益率矩阵
                    dates: List[pd.Timestamp],                     #验证集的日期列表
                    stock_list: List[str],                         #股票列表（不含现金）
                    n_assets: int,                                 #资产总数（含现金）
                    device: torch.device                           #计算设备
                    ) -> float:
    """
    作用
    在最终训练过程中，每隔若干次更新，用当前策略在验证/测试集上评估其平均日收益率，用于早停判断与回测（基于验证集性能，避免过拟合）。
    逻辑
    使用确定性动作（取策略网络输出的概率归一化作为权重），不采样。
    模拟从全现金开始，逐日交易，计算扣除交易成本后的净收益率，累加求平均。
    成本计算方式与训练一致，但不包含奖励函数中的相对收益项（λ=0），因为评估只需要策略的真实绝对收益。
    返回：平均日收益率（标量）
    """
    # 3. 在验证集上评估策略（确定性动作，不采样）
    policy_net.eval()
    current_weights = torch.zeros(n_assets, device=device)
    current_weights[0] = 1.0

    # 构建等权组合权重（与训练轨迹一致）
    n_stocks = len(stock_list)
    ew_weights = torch.zeros(n_assets, device=device)
    ew_weights[1:] = 1.0 / n_stocks

    total_return = 0.0
    count = 0
    for t in range(len(dates) - 1):
        date = dates[t]
        next_date = dates[t + 1]
        state_mat = states_dict[date].to(device)
        window_size = state_mat.shape[2]
        # # 计算输入维度
        # sample_state = states_train[dates_train[0]]  # (n_assets, 4, lookback)
        # lookback = sample_state.shape[2]
        state_flat = state_mat.permute(2, 0, 1).reshape(1, window_size, -1)
        weight_repeated = current_weights.unsqueeze(0).unsqueeze(0).repeat(1, window_size, 1)
        state_input = torch.cat([state_flat, weight_repeated], dim=-1)

        with torch.no_grad():
            action_probs = policy_net(state_input).squeeze(0)
            # 确定性动作：直接取alpha归一化的概率作为目标权重（即期望权重）
            target_weights = action_probs / (action_probs.sum() + 1e-8)

        turnover = torch.abs(target_weights[1:] - current_weights[1:]).sum().item()
        cost_rate = turnover * cfg.TRANSACTION_COST_SINGLE

        ret_vec = torch.tensor(returns_matrix.loc[next_date].values,
                               dtype=torch.float32, device=device)
        portfolio_return = torch.dot(target_weights, ret_vec)
        net_return = portfolio_return - cost_rate

        # 注意：这里使用真实净收益率（λ=0），不使用塑造后的奖励值相对收益项，
        # 因为只是评估，不需要奖励函数中的相对项，否则评估结果会受 λ 影响，不能反映策略的真实盈利能力。
        total_return += net_return.item()
        count += 1
        current_weights = target_weights

    avg_daily_return = total_return / count if count > 0 else 0.0
    return avg_daily_return


def create_drl_objective(train_data: Tuple,
                         val_data: Tuple,
                         stock_list: List[str],
                         n_assets: int,
                         device: torch.device,
                         input_dim: int,
                         max_steps: int
                         ):
    """
    创建并返回用于贝叶斯优化的目标函数（闭包）。
    目标：目标函数接收一组超参数，在训练集上进行有限步数的PPO训练，
    然后在验证集上评估策略的平均日收益率（或夏普比率），返回负的该指标。
    闭包内部会使用 gp_minimize 调用，每次调用相当于一组超参数的评估。

    参数：
        train_data: 训练集数据，格式为 (states_dict, returns_matrix, dates)
        val_data: 验证集数据，格式为 (states_dict, returns_matrix, dates)
        stock_list: 股票列表（不含CASH）
        n_assets: 资产数量（含CASH）
        device: 计算设备

    返回：
        objective: 可调用函数，输入为超参数列表，输出为标量损失值
        space: 超参数搜索空间列表
        input_dim: 状态输入维度（用于后续模型构建）
    """
    states_train, returns_train, dates_train = train_data
    states_val, returns_val, dates_val = val_data

    # 超参数搜索空间，严格按照config.DRL_BAYES_PARAMS
    space = [
        Integer(*cfg.DRL_BAYES_PARAMS['gru_layers'], name='gru_layers'),
        Integer(*cfg.DRL_BAYES_PARAMS['gru_hidden_dim'], name='gru_hidden_dim'),
        Integer(*cfg.DRL_BAYES_PARAMS['ctcn_kernel_size'], name='ctcn_kernel_size'),
        Integer(*cfg.DRL_BAYES_PARAMS['ctcn_channels'], name='ctcn_channels'),
        Integer(*cfg.DRL_BAYES_PARAMS['mha_heads'], name='mha_heads'),
        Real(*cfg.DRL_BAYES_PARAMS['mha_dropout'], name='mha_dropout'),
        Real(*cfg.DRL_BAYES_PARAMS['risk_aversion_lambda'], name='risk_aversion_lambda'),
        Real(*cfg.DRL_BAYES_PARAMS['ppo_gamma'], name='ppo_gamma'),
        Real(*cfg.DRL_BAYES_PARAMS['ppo_lambda'], name='ppo_lambda'),
        Real(*cfg.DRL_BAYES_PARAMS['ppo_clip_range'], name='ppo_clip_range'),
        Real(*cfg.DRL_BAYES_PARAMS['ppo_learning_rate'][:2],
             prior=cfg.DRL_BAYES_PARAMS['ppo_learning_rate'][2],
             name='ppo_learning_rate'),
        Integer(*cfg.DRL_BAYES_PARAMS['ppo_batch_size'], name='ppo_batch_size'),
        Integer(*cfg.DRL_BAYES_PARAMS['ppo_epochs'], name='ppo_epochs'),
    ]

    @use_named_args(space)
    def objective(**params):

        params = sanitize_best_params(params)
        # # 确保 ctcn_channels 是 mha_heads 的倍数，避免 MHA 报错
        # n_heads = int(params['mha_heads'])
        # ctc = int(params['ctcn_channels'])
        # if ctc % n_heads != 0:
        #     ctc = ctc + (n_heads - ctc % n_heads)  # 向上取整
        # # 将整数参数显式转换为 Python int，防止 np.int64 导致 PyTorch 报错（gp_minimize 可能返回 np.int64）
        # gru_hidden = int(params['gru_hidden_dim'])
        # gru_layers = int(params['gru_layers'])
        # kernel_size = int(params['ctcn_kernel_size'])
        # mha_heads = int(params['mha_heads'])
        # ppo_batch_size = int(params['ppo_batch_size'])
        # ppo_epochs = int(params['ppo_epochs'])

        # 1. 构建网络
        policy_net = PolicyNetwork(
            input_dim=input_dim,
            n_assets=n_assets,
            gru_hidden=params['gru_hidden_dim'],
            gru_layers=params['gru_layers'],
            ctcn_channels=params['ctcn_channels'],
            kernel_size=params['ctcn_kernel_size'],
            mha_heads=params['mha_heads'],
            mha_drop=params['mha_dropout']
        ).to(device)

        value_net = ValueNetwork(
            input_dim=input_dim,
            gru_hidden=params['gru_hidden_dim'],
            gru_layers=params['gru_layers'],
            ctcn_channels=params['ctcn_channels'],
            kernel_size=params['ctcn_kernel_size'],
            mha_heads=params['mha_heads'],
            mha_drop=params['mha_dropout']
        ).to(device)

        agent = PPOAgent(
            policy_net, value_net,
            lr=params['ppo_learning_rate'],
            gamma=params['ppo_gamma'],
            lam=params['ppo_lambda'],
            clip_eps=params['ppo_clip_range'],
            epochs=params['ppo_epochs'],
            batch_size=params['ppo_batch_size'],
            device=device
        )

        # 2. 在训练集上进行有限次数的策略更新
        num_updates = 20   # 为加快贝叶斯优化，只做少量更新
        for update_i in range(num_updates):
            traj = collect_trajectory(
                policy_net, value_net,
                states_train, returns_train, dates_train,
                stock_list, n_assets,
                gamma=params['ppo_gamma'],
                lam=params['ppo_lambda'],
                risk_lambda=params['risk_aversion_lambda'],
                device=device,
                max_steps=max_steps,
                show_progress = False  # 贝叶斯优化内关闭进度条
            )
            agent.update(
                traj['states'].to(device),
                traj['actions'].to(device),
                traj['log_probs'].to(device),
                traj['returns'].to(device),
                traj['advantages'].to(device)
            )

        avg_daily_return = evaluate_policy(policy_net, states_val, returns_val, dates_val,
                                   stock_list, n_assets, device)
        return -avg_daily_return   # 最小化负收益即最大化收益

    return objective, space

# -*- coding: utf-8 -*-
"""
drl_model.py 接续部分：主滚动训练函数 drl_rolling_train 及其辅助函数
在贝叶斯优化目标函数 create_drl_objective 之后，实现完整的周度滚动训练与回测流程。
"""

# ===================== 辅助函数：日期与周度调仓相关 =====================
def get_week_rebalance_dates(trading_days: List[pd.Timestamp]) -> Tuple[List[pd.Timestamp], List[pd.Timestamp]]:
    """
    根据交易日历，返回用于周度调仓的周五计算日和周一执行日。
    规则：周五 (weekday=4) 收盘后计算目标权重，下一个交易日（通常为周一）开盘执行。
    如果周五后第一个交易日不是周一（如节假日），则顺延到最近交易日。

    返回：
        calc_dates: 周五计算日列表（用于计算目标权重）
        exec_dates: 对应的执行日列表（调仓日）
    """
    calc_dates = []
    exec_dates = []
    for i, d in enumerate(trading_days):
        if d.weekday() == cfg.REBALANCE_CALC_DAY:   # 周五
            # 寻找下一个交易日作为执行日
            if i + 1 < len(trading_days):
                exec_d = trading_days[i + 1]
                # 理论上周五之后应为周一，但可能因节假日顺延，因此只要存在下一个交易日即可
                calc_dates.append(d)
                exec_dates.append(exec_d)
    return calc_dates, exec_dates


# ===================== 训练验证测试数据准备 =====================
def prepare_rolling_data_for_drl(df_quote: pd.DataFrame,
                                 selected_stocks: List[str],
                                 start_date: pd.Timestamp,
                                 end_date: pd.Timestamp,
                                 rf_daily: pd.Series,
                                 df_csi800: pd.DataFrame,
                                 lookback: int = 10) -> Tuple[Dict, pd.DataFrame, List]:
    """
    为给定时间段准备状态字典、收益率矩阵和交易日列表。
    注意：仅使用该时间段内的数据，不涉及未来信息。
    """
    # 筛选时间段
    mask = (df_quote['date'] >= start_date) & \
           (df_quote['date'] <= end_date)
    df_period = df_quote[mask].copy()

    # 获取该时段内所有交易日
    trading_days = sorted(df_period['date'].unique())
    if len(trading_days) < lookback + 5:
        return {}, pd.DataFrame(), []

    # 构建状态张量, 传入CSI800指数数据
    states_dict = build_state_tensor(df_period, selected_stocks, df_csi800, lookback)

    # 使用状态字典的键作为有效交易日，确保日期对齐
    valid_dates = sorted(states_dict.keys())
    if len(valid_dates) < lookback + 2:
        return {}, pd.DataFrame(), []

    # 构建收益率矩阵，使用传入的无风险利率
    returns_matrix = compute_return_matrix(df_period, selected_stocks, valid_dates, rf_daily)

    return states_dict, returns_matrix, valid_dates


def filter_single_stock_tradable(stock_data: pd.DataFrame) -> dict:
    """
    判断某只股票在当日是否可买入/卖出。
    stock_data: 该股票当日的行情数据（DataFrame，只有一行）
    返回: {'buy': bool, 'sell': bool}
    """
    if stock_data.empty:
        return {'buy': False, 'sell': False}
    # 无成交量 or 无有效价格
    vol = stock_data['trading_volume'].iloc[0]
    if pd.isna(vol) or vol <= 0:
        return {'buy': False, 'sell': False}
    # 一字板判断
    limit_status = stock_data['limit_status'].iloc[0]
    high = stock_data['high'].iloc[0]
    low = stock_data['low'].iloc[0]
    limit_up = stock_data['limit_up_price'].iloc[0]
    limit_down = stock_data['limit_down_price'].iloc[0]
    if pd.isna(limit_up) or pd.isna(limit_down):
        return {'buy': False, 'sell': False}

    can_buy = True
    can_sell = True
    # 一字涨停：买不进（最低价 >= 涨停价），但可以卖出
    if limit_status == 1 and low >= limit_up:
        can_buy = False
    # 一字跌停：卖不出（最高价 <= 跌停价），但可以买入
    if limit_status == -1 and high <= limit_down:
        can_sell = False
    return {'buy': can_buy, 'sell': can_sell}


# ===================== 策略回测函数（用于验证集或测试集） =====================
def backtest_policy(policy_net: PolicyNetwork,
                    states_dict: Dict[pd.Timestamp, torch.Tensor],
                    returns_matrix: pd.DataFrame,
                    dates: List[pd.Timestamp],
                    stock_list: List[str],
                    n_assets: int,
                    device: torch.device,
                    df_quote: pd.DataFrame,                     # 新增，用于可交易性过滤
                    calc_dates: List[pd.Timestamp],             # 周度计算日（周五）
                    rf_daily: pd.Series = None,            # 新增：日度无风险利率序列
                    initial_weights: Optional[np.ndarray] = None,
                    turb_df: Optional[pd.DataFrame] = None,
                    initial_suspend: Optional[Dict[str, int]] = None
                    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, int]]:
    """
    使用训练好的策略网络进行回测，返回每日权重DataFrame和净值Series。
    完全模拟实盘规则：
        - 每周五收盘后计算目标权重（使用当日收盘数据）。
        - 下周一开盘时执行调仓，并扣除交易成本。
        - 除执行日外的每个交易日开盘，将持仓权重按照最近目标权重进行买卖校准
          （即“每日开盘校准”），同样考虑交易成本和可交易性。
        - 对于一字板/停牌等不可操作股票：冻结买卖，资金/持仓顺延
        - 退市/ST/停牌超期强制清仓
        - 交易成本仅计算实际成交部分
    参数：
        policy_net: 策略网络
        states_dict, returns_matrix, dates: 回测时段数据
        stock_list: 股票列表（不含CASH）
        n_assets: 资产总数（含CASH）
        device: 计算设备
        df_quote: 量价数据，用于过滤可交易股票
        calc_dates: 周五计算日列表
        initial_weights: 期初持仓权重（长度 n_assets），若为None则默认为全现金
    返回：
        weights_df: index=日期, columns=资产（含CASH）的每日收盘后实际持仓权重
        nav_series: index=日期, 每日收盘后净值
    """

    policy_net.eval()
    n_days = len(dates)
    if n_days < 2:
        return pd.DataFrame(), pd.Series(), {}

    # --- 初始化 ---
    total_asset = 1.0  # 总资产
    current_weights = np.zeros(n_assets)  # 包含现金（索引0）的权重向量
    current_weights[0] = 1.0  # 期初全现金

    asset_names = ['CASH'] + stock_list

    # 处理期初持仓延续
    if initial_weights is not None:
        current_weights = initial_weights.copy()
        cash_pool = initial_weights[0] * total_asset  # 期初总资产为1，所以 cash = weight[0]
    else:
        current_weights[0] = 1.0   # 全现金，权重100%
        cash_pool = 1.0

    # 冻结的卖出指令：{stock_idx: (shares_to_sell, sell_price)}，以股数为单位
    pending_sell = {i: 0.0 for i in range(1, n_assets)}  # 待卖出股数（用市值表示，便于计算）

    # 停牌计数器
    if initial_suspend is not None:
        suspend_counter = initial_suspend.copy()
    else:
        suspend_counter = {stk: 0 for stk in stock_list}

    # 记录每个股票最后一次已知的有效收盘价（用于强制清仓）
    last_valid_price = {stk: np.nan for stk in stock_list}
    # 每日记录哪些股票刚复牌（昨日停牌 → 今日有成交量）
    resumed_today = set()

    # 构建可交易性判断所需的数据索引（加速）
    quote_by_date = {d: df_quote[df_quote['date'] == d] for d in dates}

    # 每日无风险利率序列（用于资金池增值）
    if rf_daily is None:
        rf_series = pd.Series(0.0, index=dates)
    else:
        rf_series = rf_daily.reindex(dates).fillna(0.0)

    # 记录
    weights_record = []         # 每日收盘后的实际权重（经过市场涨跌）
    nav_record = [total_asset]  # 净值，index与dates对齐，第一个元素为期初（dates[0]前）
    date_list = []              # 权重对应的日期
    target_weights_cache = {}   # 目标权重缓存：计算日 -> 目标权重向量 (numpy)

    for i in tqdm(range(len(dates) - 1), desc="回测进度", unit="日", leave=True):
        date = dates[i]
        next_date = dates[i + 1]

        # ----- 步骤0. 更新最后有效价格 & 判断刚复牌股票 -----
        for idx, stk in enumerate(stock_list, start=1):
            row_today = quote_by_date.get(date, pd.DataFrame())
            stock_data_today = row_today[row_today['stock_code'] == stk]
            if not stock_data_today.empty and stock_data_today['trading_volume'].iloc[0] > 0:
                # 今日有正常交易，更新最后有效价
                last_valid_price[stk] = stock_data_today['close'].iloc[0]
                # 如果昨天停牌（计数器 >=1），则今天刚复牌
                if suspend_counter[stk] >= 1:
                    resumed_today.add(stk)
            # 否则今日仍停牌，不做更新

        # -----  湍流风控：先计算目标权重（不受风控影响） -----
        # ---------- 步骤1：若当日为周五计算日，计算新的目标权重 ----------
        if date in calc_dates and date in states_dict:
            # 周五，计算目标权重并缓存（即使后续可能被风控覆盖，也要存）
            state_mat = states_dict[date].to(device)
            lookback = state_mat.shape[2]
            state_flat = state_mat.permute(2, 0, 1).reshape(1, lookback, -1)
            # 当前权重（用于状态拼接）
            weight_tensor = torch.tensor(current_weights, dtype=torch.float32, device=device)
            weight_repeated = weight_tensor.unsqueeze(0).unsqueeze(0).repeat(1, lookback, 1)
            state_input = torch.cat([state_flat, weight_repeated], dim=-1)

            with torch.no_grad():
                action_probs = policy_net(state_input).squeeze(0)
                # 确定性动作：直接取归一化后的概率作为目标权重
                target_w = action_probs / (action_probs.sum() + 1e-8)
            target_weights_cache[date] = target_w.cpu().numpy()

        # ----- 步骤2：湍流风控：若要求空仓，则强制所有股票目标权重为0 -----
        pos = 1  # 默认持仓
        if turb_df is not None:
            # turb_df 包含 date 和 position 列，1=持仓，0=空仓
            turb_row = turb_df[turb_df['date'] == date]
            if not turb_row.empty:
                pos = turb_row['position'].iloc[0]
        if pos == 0:
            # 空仓日：将所有股票的目标权重设为0，现金为1，并在当日开盘执行卖出
            target_w_raw = np.zeros(n_assets)
            target_w_raw[0] = 1.0
        else:
            # ---------- 步骤3：确定今日的目标权重（用于开盘校准或执行调仓） ----------
            # 找到最近的计算日（≤ date）且有缓存的目标权重
            cached_dates = sorted(target_weights_cache.keys())
            calc_candidates = [c for c in calc_dates if c <= date and c in cached_dates]
            if calc_candidates:
                # 非周五，使用最近一个周五的目标权重
                recent_calc = max(calc_candidates)
                target_w_raw = target_weights_cache[recent_calc].copy()
            else:
                # 若尚无计算日，则目标权重等于当前权重（无操作）
                target_w_raw = current_weights.copy()

        # ----- 4. 退市/ST/停牌超期处理：调整目标权重 -----
        target_w_adjusted = target_w_raw.copy()
        for idx, stk in enumerate(stock_list, start=1):
            row = quote_by_date.get(date, pd.DataFrame())
            stock_data = row[row['stock_code'] == stk]
            if not row.empty and not stock_data.empty:
                status = stock_data['trading_status'].iloc[0]
                if status != 1:                      # ST、*ST等异常状态
                    # 非正常交易，强制清仓（目标权重置0）
                    target_w_adjusted[idx] = 0.0
                    # 清空待卖出指令（直接按收盘价卖出）
                    pending_sell[idx] = 0.0
            # 注意：不再对无数据的情况立即归零，留给 suspend_counter 处理

            # 停牌超期（连续停牌 >= 一个季度）强制清仓
            if suspend_counter[stk] >= cfg.TRADING_DAYS_PER_QUARTER:
                # 强制按最后有效价清仓
                if not np.isnan(last_valid_price.get(stk, np.nan)):
                    sell_value = current_weights[idx] * total_asset  # 当前市值 = 最后有效价 × 股数
                    # 扣除交易成本
                    cash_pool += sell_value * (1 - cfg.TRANSACTION_COST_SINGLE)
                    current_weights[idx] = 0.0
                    pending_sell[idx] = 0.0
                    # 超期清仓后重置计数器
                    suspend_counter[stk] = 0
                else:
                    # 完全没有有效价格，直接归零
                    current_weights[idx] = 0.0

        # 重新归一化目标权重（若总和大于0）
        sum_target = target_w_adjusted.sum()
        if sum_target > 1e-8:
            target_w_adjusted /= sum_target
        else:
            target_w_adjusted = np.zeros(n_assets)
            target_w_adjusted[0] = 1.0

        # ----- 5. 执行买卖计划（基于目标权重与当前持仓） -----
        # 先处理待卖指令（之前冻结的卖出）
        for idx in range(1, n_assets):
            stk = stock_list[idx - 1]
            # ---- 复牌日不交易：跳过因复牌导致的买卖 ----
            if stk in resumed_today:
                # 保持原持仓，不计算 diff_mv 也不买卖
                continue
            if pending_sell[idx] > 0:
                stk = stock_list[idx - 1]
                row = quote_by_date.get(date, pd.DataFrame())
                stock_data = row[row['stock_code'] == stk]
                can_sell = False
                if not stock_data.empty:
                    # 检查是否可卖：非停牌、非一字跌停
                    vol = stock_data['trading_volume'].iloc[0]
                    if vol > 0:
                        limit_status = stock_data['limit_status'].iloc[0]
                        limit_down = stock_data['limit_down_price'].iloc[0]
                        low = stock_data['low'].iloc[0]
                        if not (limit_status == -1 and low <= limit_down):  # 不是一字跌停
                            # 可卖出，以开盘价成交
                            sell_price = stock_data['open'].iloc[0]
                            sell_value = pending_sell[idx] * sell_price  # pending_sell 以股数记录
                            cash_pool += sell_value * (1 - cfg.TRANSACTION_COST_SINGLE)
                            # 更新持仓市值
                            current_mv = current_weights[idx] * total_asset
                            current_mv -= sell_value
                            current_weights[idx] = current_mv / total_asset if total_asset > 0 else 0.0
                            pending_sell[idx] = 0.0
                            can_sell = True
                if not can_sell:
                    # 仍不可卖，延续到下一日，不调整
                    pass

        # 计算当前各资产市值
        current_mv = current_weights * total_asset
        target_mv = target_w_adjusted * total_asset
        diff_mv = target_mv - current_mv

        # 交易计划
        for idx in range(1, n_assets):
            stk = stock_list[idx - 1]
            row = quote_by_date.get(date, pd.DataFrame())
            stock_data = row[row['stock_code'] == stk]
            # 判断可交易性
            tradable = filter_single_stock_tradable(stock_data)  # 需要实现该函数
            if diff_mv[idx] > 1e-10:  # 说明目标市值大于当前市值，需要买入该股票。
                if not tradable['buy']:
                    # 无法买入，资金留在现金
                    continue
                buy_value = diff_mv[idx]
                # 无限资金：现金池可以变为负，不缩放买入量
                cash_pool -= buy_value * (1 + cfg.TRANSACTION_COST_SINGLE)
                current_mv[idx] += buy_value
            elif diff_mv[idx] < -1e-10:  # 说明目标市值小于当前市值，需要卖出该股票。
                sell_value = -diff_mv[idx]
                if not tradable['sell']:
                    # 无法卖出，冻结该卖出指令
                    current_price = stock_data['open'].iloc[0] if not stock_data.empty else 0.0
                    if current_price > 0:
                        shares_to_sell = sell_value / current_price
                        pending_sell[idx] += shares_to_sell
                    continue
                # 可卖出
                sell_value_exec = sell_value
                cash_pool += sell_value_exec * (1 - cfg.TRANSACTION_COST_SINGLE)
                current_mv[idx] -= sell_value_exec

        # ----- 6. 收盘后资产更新 -----
        # 现金获得无风险收益
        cash_pool *= (1 + rf_series.get(date, 0.0))
        # 股票收益
        ret_vec = returns_matrix.loc[next_date].values
        # 注意：returns_matrix 包含了现金列（索引0），但现金收益已单独计算，此处仅更新股票
        stock_ret = ret_vec[1:]
        current_mv[1:] *= (1 + stock_ret)

        # 重新计算总资产
        total_asset = cash_pool + current_mv[1:].sum()
        # 更新权重
        current_weights[0] = cash_pool / total_asset if total_asset > 0 else 1.0
        current_weights[1:] = current_mv[1:] / total_asset if total_asset > 0 else 0.0

        # ---------- 新增：检查持仓股票状态，若 ST/停牌超期（退市），强制清仓（目标权重调整为0） ----------
        # 停牌计数器更新
        for idx, stk in enumerate(stock_list, start=1):
            if date in quote_by_date:
                row = quote_by_date[date][quote_by_date[date]['stock_code'] == stk]
                # 有成交量为正常交易，否则视为停牌/退市
                if row.empty or (row['trading_volume'].iloc[0] <= 0):
                    suspend_counter[stk] += 1
                else:
                    suspend_counter[stk] = 0
            else:
                suspend_counter[stk] += 1

        # 记录
        weights_record.append(current_weights.copy())
        nav_record.append(total_asset)
        date_list.append(next_date)
        # ★ 清空本日复牌股票的“今天复牌”标记
        resumed_today.clear()

    # 构建输出DataFrame
    weights_df = pd.DataFrame(weights_record, index=date_list, columns=asset_names)
    nav_series = pd.Series(nav_record[1:], index=date_list)  # 第一个元素是期初净值1.0，通常不计入，对齐weight
    return weights_df, nav_series, suspend_counter


# ===================== 主滚动训练函数 =====================
def drl_rolling_train(df_quote: pd.DataFrame,
                      fnn_selection: pd.DataFrame,
                      df_rf: pd.DataFrame,
                      df_csi800: pd.DataFrame,
                      ) -> Tuple[pd.DataFrame, pd.Series]:
    """
    DRL周度滚动训练与回测主函数。
    执行步骤：
        1. 遍历每个测试季度；
        2. 确定滚动窗口（训练集、验证集、测试集）；
        3. 贝叶斯优化超参数（带缓存）；
        4. 使用最优超参数在 (训练+验证) 上训练最终模型；
        5. 在测试集上回测，并考虑跨季度持仓延续与湍流风控；
        6. 汇总所有季度结果。
    参数:
        df_quote: 量价数据（已清洗，包含上市天数、ST/停牌等信息）
        fnn_selection: FNN选股结果，需包含quarter, stock_code, selected列
    返回:
        drl_weights: 每日权重DataFrame (index=date, columns=stock_code+CASH)
        drl_nav: 策略净值Series
    """
    logger.info("=" * 80)
    logger.info("开始DRL周度滚动训练与回测（BiGRU-CTCN-MHA + PPO + 贝叶斯优化 + 湍流指数风控）")
    logger.info("=" * 80)

    # 0. 回测结果缓存检查与加载：
    # 创建一个唯一的缓存键（哈希值）
    quarters = sorted(fnn_selection['quarter'].unique())
    cache_key = hashlib.md5(
        (str(quarters) +
         str(cfg.DRL_TRAIN_YEARS) +
         str(cfg.DRL_VAL_QUARTERS) +
         str(cfg.DRL_TEST_QUARTERS) +
         str(cfg.SEED)).encode('utf-8')
    ).hexdigest()
    cache_file = os.path.join(cfg.CACHE_DIR, f"drl_results_{cache_key}.pkl")
    # 如果缓存文件存在，直接加载并返回结果
    if os.path.exists(cache_file):
        tqdm.write(f"✅ 从缓存加载DRL回测结果: {cache_file}")
        logger.info(f"✅ 从缓存加载DRL回测结果: {cache_file}")
        with open(cache_file, 'rb') as f:
            final_weights, final_nav = pickle.load(f)
            return final_weights, final_nav

    # ----- 1. 加载统一超参数缓存 -----
    global_hp_cache = {}
    if os.path.exists(UNIFIED_HP_CACHE):
        try:
            with open(UNIFIED_HP_CACHE, 'r') as f:
                global_hp_cache = json.load(f)
            tqdm.write(f"📦 加载统一超参数缓存，共 {len(global_hp_cache)} 条记录")
            logger.info(f"📦 加载统一超参数缓存，共 {len(global_hp_cache)} 条记录")
        except Exception as e:
            tqdm.write(f"⚠️ 超参数缓存加载失败: {e}")
            logger.warning(f"超参数缓存加载失败: {e}")

    msg = f"共有 {len(quarters)} 个测试季度需要处理"
    tqdm.write(msg)
    logger.info(msg)

    # 全局交易日历及周度调仓日期
    all_trading_days = sorted(df_quote['date'].unique())
    global_calc_dates, global_exec_dates = get_week_rebalance_dates(all_trading_days)
    msg = f"周度调仓计算日数量: {len(global_calc_dates)}, 执行日数量: {len(global_exec_dates)}"
    tqdm.write(msg)
    logger.info(msg)

    # 存储所有季度回测结果
    all_weights_list = []
    all_nav_list = []

    # 跨季度持仓延续变量
    carry_over_weights = None
    global_suspend = {}  # 跨季度累积停牌天数

    # 在季度循环开始前，准备无风险利率日序列（对齐交易日历）
    rf_daily = df_rf.set_index('date')['daily_rf_rate']
    rf_daily = rf_daily.reindex(all_trading_days).fillna(method='ffill')  # 填充缺失日期（通常无缺失）

    # 2. 逐季度滚动外层季度循环 (使用 滚动打印 跟踪整体进度)
    for q_idx, quarter in enumerate(quarters):
        quarter_start_time = time.time()
        logger.info("=" * 50)
        logger.info(f"处理季度 {q_idx+1}/{len(quarters)}: {quarter}")

        # updated_suspend = {}
        # nav_series = pd.Series(dtype=float)

        # 2.1 获取本季度选中股票
        selected_df = fnn_selection[(fnn_selection['quarter'] == quarter) & (fnn_selection['selected'])]
        selected_stocks = selected_df['stock_code'].tolist()
        if len(selected_stocks) == 0:
            msg = f"季度 {quarter} 无选中股票，跳过"
            tqdm.write(msg)
            logger.warning(msg)
            continue
        n_assets = len(selected_stocks) + 1  # +1 for CASH
        msg = f"选中股票数量: {len(selected_stocks)}"
        tqdm.write(msg)
        logger.info(msg)

        # 2.2 确定滚动窗口日期范围
        quarter_start, quarter_end = pd.Period(quarter).start_time, pd.Period(quarter).end_time
        test_start, test_end = quarter_start, quarter_end
        val_end = test_start - timedelta(days=1)
        val_start = val_end - pd.DateOffset(months=3) + timedelta(days=1)
        train_end = val_start - timedelta(days=1)
        train_start = train_end - timedelta(days=365 * cfg.DRL_TRAIN_YEARS)

        msg = (
            f"=== 滚动窗口：训练({train_start.date()}~{train_end.date()})，"
            f"验证({val_start.date()}~{val_end.date()})，"
            f"测试({test_start.date()}~{test_end.date()})，"
            f"测试目标({quarter}) ==="
        )
        tqdm.write(msg)
        logger.info(msg)

        # 2.3 准备数据
        lookback = 10
        price_dim = n_assets * 4 #价格信息：每个资产有 4 个价格通道（open, high, low, close），所以 n_assets * 4 维。
        weight_dim = n_assets  #当前权重信息：作为状态的一部分，将当前持仓权重（n_assets 维）重复拼接在每个时间步上，所以再加 n_assets 维。
        input_dim = price_dim + weight_dim  # 每个时间步的特征维度 = n_assets * 4 + n_assets
        train_states, train_returns, train_dates = prepare_rolling_data_for_drl(
            df_quote, selected_stocks, train_start, train_end, rf_daily, df_csi800, lookback)
        val_states, val_returns, val_dates = prepare_rolling_data_for_drl(
            df_quote, selected_stocks, val_start, val_end, rf_daily, df_csi800, lookback)
        test_states, test_returns, test_dates = prepare_rolling_data_for_drl(
            df_quote, selected_stocks, test_start, test_end, rf_daily, df_csi800, lookback)

        if len(train_dates) < 100 or len(val_dates) < 20:
            msg = f"训练或验证数据不足，跳过季度 {quarter}"
            tqdm.write(msg)
            logger.warning(msg)
            continue

        train_data = (train_states, train_returns, train_dates)
        val_data = (val_states, val_returns, val_dates)

        # --- 新增：超参数缓存检查 ---
        hp_cache_key = hashlib.md5(
            (str(train_states.keys()) + str(cfg.SEED) + str(quarter)).encode('utf-8')
        ).hexdigest()

        best_params = global_hp_cache.get(hp_cache_key)
        if best_params is not None:
            # 将所有 numpy 类型转为 Python 原生类型（避免 int64 等问题）
            best_params = sanitize_best_params(best_params)
            # 如果缓存存在，直接从统一缓存加载超参数
            tqdm.write(f"📦 从统一缓存加载超参数，跳过贝叶斯优化，共 {len(best_params)} 条记录")
            logger.info(f"📦 从统一缓存加载超参数，跳过贝叶斯优化，共 {len(best_params)} 条记录")
        # --- 超参数缓存检查结束 ---

        else:
            msg = f"🔍 缓存不存在，开始贝叶斯优化超参数（共 {cfg.DRL_BAYES_N_CALLS} 轮，早停耐心 {cfg.DRL_BAYES_EARLY_STOP_PATIENCE} 次）..."
            tqdm.write(msg)
            logger.info(msg)

            # ----- 贝叶斯优化前准备 -----
            objective_func, space = create_drl_objective(
                train_data, val_data,
                selected_stocks, n_assets,
                cfg.DEVICE, input_dim,
                max_steps=cfg.DRL_BAYES_MAX_STEPS)  # 显式指定参数名

            # 贝叶斯优化早停配置（可使用 config 中的参数，例如 DRL_EARLY_STOP）
            patience_counter = 0
            best_loss_so_far = float('inf')
            best_params_candidate = None
            bayes_evaluations = 0  # 新增：记录评估次数

            # 创建贝叶斯优化进度条
            drl_bayes_pbar = tqdm(total=cfg.DRL_BAYES_N_CALLS, desc="DRL贝叶斯优化", unit="轮", leave=True)

            # 执行 gp_minimize
            def callback(opt_res):
                nonlocal patience_counter, best_loss_so_far, best_params_candidate, bayes_evaluations
                bayes_evaluations += 1  # 每次评估加1
                # 最后一次评估的参数和损失
                last_params = opt_res.x_iters[-1]
                last_loss = opt_res.func_vals[-1]
                n_done = len(opt_res.func_vals)

                # 更新进度条后缀，显示当前最优收益
                drl_bayes_pbar.set_postfix({
                    '贝叶斯优化轮次': f'{n_done}/{cfg.DRL_BAYES_N_CALLS}，',
                    '最优损失': f'{best_loss_so_far:.6f}' if best_loss_so_far != float('inf') else 'N/A',
                    '当前损失': f'{last_loss:.6f}',
                    '早停耐心': f'{patience_counter}/{cfg.DRL_BAYES_EARLY_STOP_PATIENCE}'
                })
                drl_bayes_pbar.update(1)  # 每评估一次前进一格

                if last_loss < best_loss_so_far - cfg.DRL_BAYES_EARLY_STOP_TOL:
                    best_loss_so_far = last_loss
                    best_params_candidate = last_params
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= cfg.DRL_BAYES_EARLY_STOP_PATIENCE:
                        # 抛出 StopIteration 终止优化，gp_minimize 会捕获并返回当前最优
                        raise StopIteration

            res = None  # 初始化，避免 UnboundLocalError
            try:
                res = gp_minimize(
                    func=objective_func,
                    dimensions=space,
                    n_calls=cfg.DRL_BAYES_N_CALLS,
                    random_state=cfg.SEED,
                    n_jobs=cfg.NUM_WORKERS,
                    callback=callback,
                    verbose=False   # 关键：关闭 gp_minimize 自身的详细打印
                )

            except StopIteration:
            # 早停捕获，最终使用 best_params_candidate
                tqdm.write(f"⏹️ DRL 贝叶斯优化早停 (耐心 {cfg.DRL_BAYES_EARLY_STOP_PATIENCE} 轮无改善)")
            finally:
                drl_bayes_pbar.close()

            # 提取最优参数（若有早停，使用最佳候选值）
            if best_params_candidate is not None:
                final_x = best_params_candidate
                msg = (f"✅ 贝叶斯优化完成（早停），共评估 {bayes_evaluations} 组，"
                       f"最佳验证损失: {best_loss_so_far:.6f}")
            else:
                final_x = res.x
                n_evals = len(res.func_vals)  # 从结果中获取评估次数
                msg = (f"✅ 贝叶斯优化完成，共评估 {n_evals} 组，"
                       f"最佳损失: {res.fun:.6f}")
            logger.info(msg)
            tqdm.write(msg)

            best_params = {
                'gru_layers': final_x[0],
                'gru_hidden_dim': final_x[1],
                'ctcn_kernel_size': final_x[2],
                'ctcn_channels': final_x[3],
                'mha_heads': final_x[4],
                'mha_dropout': final_x[5],
                'risk_aversion_lambda': final_x[6],
                'ppo_gamma': final_x[7],
                'ppo_lambda': final_x[8],
                'ppo_clip_range': final_x[9],
                'ppo_learning_rate': final_x[10],
                'ppo_batch_size': final_x[11],
                'ppo_epochs': final_x[12],
            }
            best_params = sanitize_best_params(best_params)  # <--- 统一修正

            # 优化结束后，超参数存入统一缓存保存
            global_hp_cache[hp_cache_key] = best_params
            with open(UNIFIED_HP_CACHE, 'w') as f:
                json.dump(global_hp_cache, f, indent=2)
            msg = f"✅ DRL超参数已存入统一缓存: {UNIFIED_HP_CACHE}"
            tqdm.write(msg)
            logger.info(msg)

        msg = f"'状态': '超参优化完成'，季度 {quarter} 最优超参数: {best_params}"
        tqdm.write(msg)
        logger.info(msg)

        # 2.5 训练最终模型
        msg = f"使用最优超参数训练最终模型..."
        print(msg)
        logger.info(msg)

        # ========== DRL 模型缓存检查 ==========
        model_path = os.path.join(cfg.MODEL_PATH, f"{cfg.MODEL_PREFIX['drl']}{quarter}.pth")
        if os.path.exists(model_path):
            print(f"⚡ 已存在DRL模型，直接加载: {model_path}")
            policy_net = PolicyNetwork(
                input_dim=input_dim, n_assets=n_assets,
                gru_hidden=best_params['gru_hidden_dim'],
                gru_layers=best_params['gru_layers'],
                ctcn_channels=best_params['ctcn_channels'],
                kernel_size=best_params['ctcn_kernel_size'],
                mha_heads=best_params['mha_heads'],
                mha_drop=best_params['mha_dropout']
            ).to(cfg.DEVICE)
            policy_net.load_state_dict(torch.load(model_path, map_location=cfg.DEVICE))
            # 加载后直接跳过训练，使用 policy_net 进行回测
            # 注意：此时没有 value_net，因为回测不需要 value_net，所以没问题。
        else:

            combined_states = {**train_states, **val_states}
            combined_returns = pd.concat([train_returns, val_returns])
            combined_dates = sorted(set(train_dates) | set(val_dates))

            policy_net = PolicyNetwork(
                input_dim=input_dim, n_assets=n_assets,
                gru_hidden=best_params['gru_hidden_dim'],
                gru_layers=best_params['gru_layers'],
                ctcn_channels=best_params['ctcn_channels'],
                kernel_size=best_params['ctcn_kernel_size'],
                mha_heads=best_params['mha_heads'],
                mha_drop=best_params['mha_dropout']
            ).to(cfg.DEVICE)
            value_net = ValueNetwork(
                input_dim=input_dim,
                gru_hidden=best_params['gru_hidden_dim'],
                gru_layers=best_params['gru_layers'],
                ctcn_channels=best_params['ctcn_channels'],
                kernel_size=best_params['ctcn_kernel_size'],
                mha_heads=best_params['mha_heads'],
                mha_drop=best_params['mha_dropout']
            ).to(cfg.DEVICE)

            agent = PPOAgent(
                policy_net, value_net,
                lr=best_params['ppo_learning_rate'],
                gamma=best_params['ppo_gamma'],
                lam=best_params['ppo_lambda'],
                clip_eps=best_params['ppo_clip_range'],
                epochs=best_params['ppo_epochs'],
                batch_size=best_params['ppo_batch_size'],
                device=cfg.DEVICE
            )

            num_updates = cfg.DRL_NUM_UPDATES
            best_policy_state = None
            best_val_return = -float('inf')
            patience_counter = 0  # 早停检查(循环前初始化)

            train_pbar = tqdm(range(num_updates),
                              desc=f"PPO训练 {quarter}",
                              unit="轮",
                              leave=True,
                              dynamic_ncols=True)
            loss = None
            update_step = None
            for update_step in train_pbar:
                traj = collect_trajectory(
                    policy_net, value_net,
                    combined_states, combined_returns, combined_dates,
                    selected_stocks, n_assets,
                    gamma=best_params['ppo_gamma'],
                    lam=best_params['ppo_lambda'],
                    risk_lambda=best_params['risk_aversion_lambda'],
                    device=cfg.DEVICE,
                    max_steps = min(cfg.DRL_TRAIN_MAX_STEPS, len(combined_dates)-1),
                    show_progress = False  # 由外层 train_pbar 负责进度
                )

                # 只调用一次 update，并记录损失 loss 用于日志
                loss = agent.update(
                    traj['states'].to(cfg.DEVICE),
                    traj['actions'].to(cfg.DEVICE),
                    traj['log_probs'].to(cfg.DEVICE),
                    traj['returns'].to(cfg.DEVICE),
                    traj['advantages'].to(cfg.DEVICE),
                    show_progress=False   # 不显示更新内部epoch进度条
                )

                # 每 5 次更新评估一次验证集性能（避免过于频繁）
                if update_step % 5 == 0:
                    # 使用当前策略在验证集上评估（简化回测）
                    val_return = evaluate_policy(policy_net, val_states,
                                                 val_returns, val_dates,
                                                 selected_stocks, n_assets,
                                                 cfg.DEVICE)

                    # 更新进度条后缀
                    train_pbar.set_postfix({
                        '更新步数step': f'{update_step}/{num_updates}',
                        '损失loss': f'{loss:.6f}',
                        '验证收益val_ret': f'{val_return:.6f}',
                        '当前最优best': f'{best_val_return:.6f}',
                        '早停耐心': f'{patience_counter}/{cfg.DRL_EARLY_STOP}'
                    })
                    # 输出详细日志
                    msg = (f"更新步数 {update_step}/{num_updates}, "
                           f"损失: {loss:.6f}, "
                           f"验证收益: {val_return:.6f}, "
                           f"当前最优: {best_val_return:.6f}")
                    logger.info(msg)

                    # 记录最佳模型
                    if val_return > best_val_return:
                        best_val_return = val_return
                        patience_counter = 0  # 早停检查
                        best_policy_state = policy_net.state_dict()
                    else:
                        patience_counter += 1
                        if patience_counter >= cfg.DRL_EARLY_STOP:
                            train_pbar.close()  # 加上这一行，关闭进度条，保留最终状态
                            logger.info(f"验证集收益连续 {cfg.DRL_EARLY_STOP} 次未提升，早停于第 {update_step+1} 轮")
                            break
                else:
                    # 即使不评估，也更新 loss 显示
                    train_pbar.set_postfix({'更新步数step': f'{update_step}/{num_updates}',
                                            '损失loss': f'{loss:.4f}',
                                            '当前最优best': f'{best_val_return:.6f}',
                                            '早停耐心': f'{patience_counter}/{cfg.DRL_EARLY_STOP}'})
            # 输出训练总结
            final_train_loss = loss if loss is not None else float('nan')
            if update_step is not None:
                total_updates = update_step + 1
            else:
                total_updates = 0
            if patience_counter >= cfg.DRL_EARLY_STOP:
                msg = (f"DRL训练早停于第 {total_updates} 轮，最终损失: {final_train_loss:.6f}，"
                       f"验证收益: {best_val_return:.6f}")
            else:
                msg = (f"DRL训练完成，共 {total_updates} 轮，最终损失: {final_train_loss:.6f}，"
                       f"验证收益: {best_val_return:.6f}")
            tqdm.write(msg)
            logger.info(msg)
            # 训练结束后加载最佳模型
            if best_policy_state is not None:
                policy_net.load_state_dict(best_policy_state)
                msg = f"✅ 最终模型训练完成，恢复最佳模型，验证收益: {best_val_return:.6f}"
                tqdm.write(msg)
                logger.warning(msg)
            else:
                msg = f"⚠️ 最终模型训练完成，未找到更好的模型，使用最后保存的模型"
                tqdm.write(msg)
                logger.warning(msg)

            # 保存模型
            torch.save(policy_net.state_dict(), model_path)
            msg = f"模型已保存: {model_path}"
            tqdm.write(msg)
            logger.info(msg)

        # 2.6 测试期回测
        # ----- 回测本测试季度 -----
        msg = f"开始测试期回测..."
        tqdm.write(msg)
        logger.info(msg)

        test_calc = [d for d in global_calc_dates if test_start <= d <= test_end]
        # 准备测试期回测（跨季度持仓延续处理）
        if q_idx == 0 or carry_over_weights is None:
            initial_w = None  # 首季度全现金
        else:
            asset_names = ['CASH'] + selected_stocks
            prev_weights = carry_over_weights.iloc[-1].values  # 上季度末权重
            initial_w = np.zeros(n_assets)
            initial_w[0] = 1.0  # 默认全现金
            current_asset_set = set(asset_names)
            for idx, asset in enumerate(carry_over_weights.columns):
                if asset == 'CASH':
                    continue
                if asset in current_asset_set:
                    new_idx = asset_names.index(asset)
                    initial_w[new_idx] = prev_weights[idx]

            initial_w[0] = 1.0 - initial_w[1:].sum()
            if initial_w[0] < 0:
                initial_w = initial_w / initial_w.sum()
                msg = f"季度 {quarter} 跨季度权重超1，已缩放"
                tqdm.write(msg)
                logger.info(msg)

        turb_cache = os.path.join(cfg.CACHE_DIR, f"turb_signal_{quarter}.parquet")
        if os.path.exists(turb_cache):
            print(f"⚡ 从缓存加载湍流信号: {turb_cache}")
            df_turb_signal = pd.read_parquet(turb_cache)
        else:
            # 湍流指数计算：只取测试期前 TURBULENCE_WINDOW 天 + 测试期数据
            # 1. 获取测试期之前的交易日（用于暖启动，需要测试期前足够多的历史湍流指数用于分位数）
            # 多取一个季度的数据作为暖启动（约 63 个交易日）
            print(f"缓存不存在，开始湍流指数计算")
            trading_days_all = sorted(df_quote['date'].unique())
            before_test = [d for d in trading_days_all if d < test_start]
            if len(before_test) < cfg.TURBULENCE_WINDOW * 2:
                # 如果历史不够多，则使用所有可用历史
                warmup_start = before_test[0] if before_test else test_start
            else:
                warmup_start = before_test[-cfg.TURBULENCE_WINDOW * 2]  # 取测试期前恰好 2 * TURBULENCE_WINDOW 个交易日开始的日期

            # 2. 筛选需要的数据：从 warmup_start 到 test_end（本季度所选股票而不是全市场股票）
            df_quote_window = df_quote[(df_quote['stock_code'].isin(selected_stocks)) &
                                       (df_quote['date'] >= warmup_start) &
                                       (df_quote['date'] <= test_end)]

            # 3. 计算湍流指数（内部会用 cfg.TURBULENCE_WINDOW 作为滑动窗口大小）
            df_turb_all = calc_turbulence_index(df_quote_window)

            # 4. 只保留测试期部分用于风控信号
            # 但前面产生的历史湍流指数已存在于 df_turb_all 中
            # 取整个 df_turb_all 传给 risk_control，并在函数内部自己按日期截取测试期
            # 这样 risk_control 就能用到测试期之前的历史湍流指数来计算分位数
            df_turb_signal = risk_control(df_turb_all, threshold_quantile=cfg.RISK_THRESHOLDS[2])
            # 最后再只保留测试期部分用于回测（backtest_policy只用到测试期的position）
            df_turb_signal = df_turb_signal[df_turb_signal['date'].between(test_start, test_end)]
            # 保存缓存
            df_turb_signal.to_parquet(turb_cache, index=False)
            print(f"✅ 湍流风控信号已缓存至 {turb_cache}")

        plot_turbulence(df_turb_signal,
                        threshold_line=df_turb_signal['threshold'],
                        recover_line=df_turb_signal['recover_threshold'],
                        suffix=str(quarter))          # 加上季度标识

        # 准备本季度股票的初始停牌天数（从全局计数器继承）
        init_suspend = {stk: global_suspend.get(stk, 0) for stk in selected_stocks}
        # 2. 调用回测，传入实时的风控信号
        weights_df, nav_series, updated_suspend = backtest_policy(
            policy_net,
            test_states, test_returns, test_dates,
            selected_stocks, n_assets,
            cfg.DEVICE,
            df_quote=df_quote,
            calc_dates=test_calc,
            initial_weights=initial_w,
            turb_df = df_turb_signal,
            # turb_df = None,
            initial_suspend=init_suspend
        )
        global_suspend.update(updated_suspend)

        if not weights_df.empty:
            # 净值乘以季度初累计资金（保持连续性）
            if all_nav_list:
                prev_final_nav = all_nav_list[-1].iloc[-1]
            else:
                prev_final_nav = 1.0
            nav_series = nav_series * prev_final_nav

            all_weights_list.append(weights_df)
            all_nav_list.append(nav_series)
            carry_over_weights = weights_df  # 更新跨季度持仓

            # 在测试回测的净值计算完后（all_nav_list.append(nav_series) 附近）
            elapsed = time.time() - quarter_start_time  # 需要记录 quarter_start_time = time.time()
            tqdm.write(
                f"季度滚动进度: {q_idx+1}/{len(quarters)} [{elapsed//3600:02.0f}:{elapsed%3600//60:02.0f}:{elapsed%60:05.2f}] "
                f"最新完成: {quarter} 选中股票数: {len(selected_stocks)} "
                f"测试结束净值: {nav_series.iloc[-1]:.4f}"
            )
            logger.info(f"测试期结束净值: {nav_series.iloc[-1]:.4f}")

    # 3. 合并所有季度结果
    if not all_weights_list:
        msg = f"未生成任何回测结果"
        tqdm.write(msg)
        logger.error(msg)
        return pd.DataFrame(), pd.Series()

    final_weights = pd.concat(all_weights_list).sort_index()
    final_nav = pd.concat(all_nav_list).sort_index()
    final_nav = final_nav[~final_nav.index.duplicated(keep='first')]

    # 保存结果到缓存
    with open(cache_file, 'wb') as f:
        pickle.dump((final_weights, final_nav), f) # type: ignore
    msg = f"✅ DRL回测结果已缓存: {cache_file}"
    tqdm.write(msg)
    logger.info(msg)

    # 保存结果图表
    final_weights.to_csv(os.path.join(cfg.RESULT_PATH, "drl_daily_weights.csv"))
    final_nav.to_csv(os.path.join(cfg.RESULT_PATH, "drl_nav.csv"))
    msg = f"✅ DRL周度滚动训练与回测完成，DRL权重和净值已保存至 {cfg.RESULT_PATH}"
    tqdm.write(msg)
    logger.info(msg)
    return final_weights, final_nav