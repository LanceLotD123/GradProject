# -*- coding: utf-8 -*-
"""
fnn_model.py
FNN前馈神经网络 + 贝叶斯超参优化 + 季度滚动窗口
功能：基于财务特征+行业虚拟变量 → 季度选前10%（100支）
早停：连续5期验证集损失无提升
依赖：config.py, fundamental_processor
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
from sklearn.preprocessing import OneHotEncoder
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args
import config as cfg
from tqdm import tqdm

# 配置日志：仅输出到文件，不输出到控制台
logger = logging.getLogger("FNN")
# 设置级别，但不再添加独立的StreamHandler，避免与根日志器重复
logger.setLevel(logging.INFO)
logger.propagate = False  # 阻止传播到根日志器

# 如果尚未添加处理器，添加一个文件处理器
if not logger.handlers:
    log_file = os.path.join(cfg.LOG_PATH, "fnn_model.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


# --------------------- FNN 模型定义 ---------------------
class FNN(nn.Module):
    def __init__(self, input_dim, hidden_layers, hidden_units, dropout_rate, activation):
        super().__init__()
        act_dict = {
            'relu': nn.ReLU(),
            'gelu': nn.GELU(),
            'sigmoid': nn.Sigmoid(),
            'tanh': nn.Tanh()
        }
        act = act_dict.get(activation, nn.ReLU())
        layers = []
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_units))
            layers.append(act)
            layers.append(nn.Dropout(dropout_rate))
            in_dim = hidden_units
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# --------------------- 数据准备：按季度窗口分割 ---------------------
def prepare_rolling_data(df_fund: pd.DataFrame, selected_feats: list) -> tuple:
    """
    将财务数据按季度整理为时序列表，每个元素为某一季度的截面数据
    返回: list of DataFrames, 每个元素为该季度所有股票的特征+标签
    """
    df = df_fund.copy()
    industry_col = 'industry_code_new'

    # 确保日期列为 datetime
    df['statement_date'] = pd.to_datetime(df['statement_date'])
    df['quarter'] = df['statement_date'].dt.to_period('Q')
    print("有效季度财务数据（含对应收益标签）的 statement_date 范围：", df['statement_date'].min(), df['statement_date'].max())

    # 按季度分组
    quarters = sorted(df['quarter'].unique())
    print(f"原始季度数: {len(quarters)}, 见下")
    print(quarters)
    # 在构造 data_by_quarter 之前添加
    # 每个季度提取特征（包含行业虚拟变量）
    data_by_quarter = {}

    for q in tqdm(quarters, desc="准备季度数据", unit="季度", leave=True):
        df_qt = df[df['quarter'] == q].copy()
        if df_qt.empty:
            continue

        # 特征列：选中的财务特征 + 行业虚拟变量
        # 只保留需要的数值特征
        feat_available = [f for f in selected_feats if f in df_qt.columns]
        if not feat_available:
            logger.warning(f"季度 {q} 无任何选中特征，跳过")
            print(f"季度 {q} 无任何选中特征，跳过")
            continue

        X_raw = df_qt[feat_available].values.astype(np.float32)
        y = df_qt[cfg.LABEL_COL].values.astype(np.float32).reshape(-1, 1)
        stock_codes = df_qt['stock_code'].values
        industry_codes = df_qt[industry_col].values

        if df_qt[industry_col].isna().any():
            missing_count = df_qt[industry_col].isna().sum()
            logger.warning(f"季度 {q} 中有 {missing_count} 条记录的行业代码缺失，将被剔除。")

        # 剔除缺失标签或特征的行
        valid_mask = (~np.isnan(y).flatten() &
                      ~np.isnan(X_raw).any(axis=1) &
                      ~pd.isna(industry_codes))  # 注意 industry_codes 可能是字符串，用 pd.isna 通用
        if not valid_mask.any():
            logger.warning(f"季度 {q} 所有股票数据均无效（标签/特征/行业缺失），跳过")
            tqdm.write(f"季度 {q} 所有股票数据均无效（标签/特征/行业缺失），跳过")
            continue
        X_raw = X_raw[valid_mask]
        y = y[valid_mask]
        stock_codes = stock_codes[valid_mask]
        industry_codes = industry_codes[valid_mask]

        data_by_quarter[q] = {
            'X_raw': X_raw,
            'y': y,
            'stock_code': stock_codes,
            'industry': industry_codes
        }

    # 转换为按时间排序的列表
    sorted_quarters = sorted(data_by_quarter.keys())
    data_list = [data_by_quarter[q] for q in sorted_quarters]
    return data_list, sorted_quarters


# --------------------- 训练与验证 ---------------------
def train_fnn(model, train_loader, val_loader, epochs, lr, device, early_stop_patience, show_progress=False):
    best_model_state = None
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_val_loss = float('inf')
    patience_counter = 0  # 早停检查

    # 使用 tqdm 包裹 epoch 循环（可选）
    epoch_iter = range(epochs)
    if show_progress:
        epoch_iter = tqdm(epoch_iter,
                          desc="FNN训练",
                          unit="epoch",
                          leave=True,
                          position=0,
                          postfix={'训练损失': float('nan'),
                                   '验证损失': float('nan'),
                                   '最优损失': float('nan'),
                                   '早停耐心': f'{patience_counter}/{early_stop_patience}'})
    for epoch in epoch_iter:
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        train_loss /= len(train_loader.dataset)

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        val_loss /= len(val_loader.dataset)

        # 保留验证损失最低的模型/早停检查
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0  # 早停检查
            best_model_state = model.state_dict()
        else:  # 早停检查
            patience_counter += 1
            # if patience_counter >= early_stop_patience:
            #     logger.info(f"早停于 epoch {epoch+1}, 最优验证损失: {best_val_loss:.6f}")
            #     break

        if show_progress:
            # 更新进度条后缀，显示当前最优收益
            epoch_iter.set_postfix({
                '训练损失': f'{train_loss:.6f}',
                '验证损失': f'{val_loss:.6f}',
                '最优验证损失': f'{best_val_loss:.6f}',
                '早停耐心': f'{patience_counter}/{early_stop_patience}'
            })
        if patience_counter >= early_stop_patience:
            if show_progress:
                # 先关闭进度条，避免后续输出覆盖它
                epoch_iter.close()
                tqdm.write(f"⏹️ 早停于 Epoch {epoch + 1}, 最优验证损失: {best_val_loss:.6f}")
                logger.info(f"早停于 epoch {epoch + 1}, 最优验证损失: {best_val_loss:.6f}")
            break
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return model, best_val_loss


# --------------------- 贝叶斯优化目标函数 ---------------------
def create_objective(X_train, y_train, X_val, y_val, input_dim):
    """
    返回一个可在贝叶斯优化中调用的目标函数（闭包）
    参数 test_idx 是当前滚动窗口的测试季度索引（用于选择验证集）
    """

    # 定义超参数空间
    space = [
        Integer(*cfg.FNN_BAYES_PARAMS['hidden_layers'], name='hidden_layers'),
        Integer(*cfg.FNN_BAYES_PARAMS['hidden_units'], name='hidden_units'),
        Real(*cfg.FNN_BAYES_PARAMS['dropout_rate'], name='dropout_rate'),
        Real(*cfg.FNN_BAYES_PARAMS['learning_rate'][:2], prior=cfg.FNN_BAYES_PARAMS['learning_rate'][2], name='learning_rate'),
        Integer(*cfg.FNN_BAYES_PARAMS['batch_size'], name='batch_size'),
        Categorical(cfg.FNN_BAYES_PARAMS['activation'], name='activation')
    ]

    @use_named_args(space)
    def objective(**params):
        # 构建模型
        model = FNN(
            input_dim=input_dim,
            hidden_layers=params['hidden_layers'],
            hidden_units=params['hidden_units'],
            dropout_rate=params['dropout_rate'],
            activation=params['activation']
        ).to(cfg.DEVICE)

        # 创建DataLoader
        train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
        val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
        train_loader = DataLoader(train_dataset, batch_size=int(params['batch_size']), shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=int(params['batch_size']) * 2, shuffle=False)

        # 训练（固定epochs较少用于快速评估）
        _, val_loss = train_fnn(
            model, train_loader, val_loader,
            epochs=100,  # 贝叶斯优化内部用较少epochs
            lr=params['learning_rate'],
            device=cfg.DEVICE,
            early_stop_patience=5
        )
        return val_loss

    return objective, space


# --------------------- 主滚动训练函数 ---------------------
def fnn_rolling_train(df_quote: pd.DataFrame,
                      df_fund: pd.DataFrame,
                      best_features: list,
                      df_pool: pd.DataFrame,
                      rebal_dates: list
                      ) -> pd.DataFrame:
    """
    季度滚动窗口训练+选股
    返回：每个测试季度的选股结果 DataFrame，包含季度标识、股票代码、预测得分、是否选中（前10%）
    """
    _ = df_quote  # 保持接口，实际未使用
    # 如果删除 df_quote 参数，main.py 中调用处也要删除，可能影响其他模块（比如将来需要用到量价数据）。
    # 保留参数是防御性编程，_ = df_quote 是为了消除 PyCharm 的“未使用参数”警告。

    logger.info("=" * 60)
    logger.info("开始FNN季度滚动训练与选股")

    df_pool['stock_code'] = df_pool['stock_code'].astype(str)

    # 1. 创建一个唯一的缓存键（哈希值），用于判断当前输入是否与之前相同

    pool_hash = hashlib.md5(
        pd.util.hash_pandas_object(
            df_pool[['rebalance_date', 'stock_code']].sort_values(['rebalance_date', 'stock_code'])).values.tobytes()
    ).hexdigest()
    # 生成简短描述
    desc = f"T{cfg.FNN_TRAIN_QUARTERS}_V{cfg.FNN_VAL_QUARTERS}_" \
           f"F{len(best_features)}_S{cfg.SEED}"
    cache_key = hashlib.md5(
        (str(sorted(best_features)) + #接收到 best_features 后立即排序（不改变原列表，排序副本）
         str(cfg.FNN_TRAIN_QUARTERS) +
         str(cfg.FNN_VAL_QUARTERS) +
         str(cfg.FNN_TEST_QUARTERS) +
         str(cfg.SEED) +
         str(sorted(rebal_dates)) +  # 确保顺序一致
         pool_hash
         ).encode('utf-8')
    ).hexdigest()
    cache_file = os.path.join(cfg.CACHE_DIR, f"fnn_selection_{desc}_{cache_key}.pkl")

    UNIFIED_HP_CACHE = os.path.join(cfg.CACHE_DIR, "fnn_all_best_params.json")
    global_hp_cache = {}
    if os.path.exists(UNIFIED_HP_CACHE):
        try:
            with open(UNIFIED_HP_CACHE, 'r') as f:
                global_hp_cache = json.load(f)
            tqdm.write(f"📦 加载统一超参数缓存，共 {len(global_hp_cache)} 条记录")
        except Exception as e:
            tqdm.write(f"⚠️ 统一超参数缓存加载失败: {e}")

    # 2. 如果缓存文件存在，直接加载并返回结果
    if os.path.exists(cache_file):
        msg = f"✅ 从缓存加载FNN选股结果: {cache_file}"
        logger.info(msg)
        tqdm.write(msg)
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    # 准备滚动数据
    data_list, quarters = prepare_rolling_data(df_fund, best_features)
    msg = f"有效季度数量: {len(quarters)-1}（将2011Q1（数据起始20101231）作为第一个目标季度）"
    logger.info(msg)
    tqdm.write(msg)

    # 存储所有选股结果
    all_selections = []

    # 构建一个字典：调仓日期 -> 股票列表
    pool_dict = {}
    for rebal_date in rebal_dates:
        stocks = df_pool[df_pool['rebalance_date'] == rebal_date]['stock_code'].unique().tolist()
        pool_dict[rebal_date] = set(stocks)

    # 辅助函数：给定季度结束日（或季度内任意一天），找到最近且<=该日期的调仓日
    def get_valid_pool(quarter_date):
        # quarter_date 是该季度的最后一天（比如 '2021-06-30'）
        valid_dates = [d for d in rebal_dates if d <= quarter_date]
        if not valid_dates:
            return set()
        latest_rebal = max(valid_dates)
        return pool_dict[latest_rebal]

    # 滚动窗口：遍历特征索引 feat_idx
    # 需要至少前序 TRAIN + VAL 个历史数据
    min_feat_idx = cfg.FNN_TRAIN_QUARTERS + cfg.FNN_VAL_QUARTERS + 1
    total_windows = len(quarters) - min_feat_idx
    print(f"开始FNN季度滚动，共需滚动 {total_windows} 个季度")
    for i, feat_idx in enumerate(range(min_feat_idx, len(quarters)), start=1):
        start_time_q = time.time()
        feat_quarter = quarters[feat_idx]  # 使用的财务数据季度
        test_target_quarter = feat_quarter + 3  # 预测的目标收益季度

        msg = f"--- 测试目标季度: {test_target_quarter}，使用财务: {feat_quarter} ---"
        logger.info(msg)

        # 调仓日匹配：使用目标季度的结束日
        valid_stocks = get_valid_pool(test_target_quarter.end_time)
        if not valid_stocks:
            msg = f"测试目标季度 {test_target_quarter} 无有效股票池，跳过"
            logger.warning(msg)
            tqdm.write(msg)
            continue

        # 划分训练/验证/测试集（全部基于特征索引 feat_idx）
        train_start = max(0, feat_idx - cfg.FNN_TRAIN_QUARTERS - cfg.FNN_VAL_QUARTERS)
        train_end = feat_idx - cfg.FNN_VAL_QUARTERS
        val_start = train_end
        val_end = feat_idx  # 验证集用到 feat_idx-1，测试用 feat_idx

        # 边界检查：若数据不足，跳过该季度
        if train_end <= train_start or val_end <= val_start:
            msg = f"测试的目标季度 {test_target_quarter} 数据不足，跳过"
            logger.warning(msg)
            tqdm.write(msg)
            continue
        if train_end >= len(data_list) or val_end >= len(data_list):
            msg = f"测试的目标季度 {test_target_quarter} 索引越界，跳过"
            logger.warning(msg)
            tqdm.write(msg)
            continue

        # 构建提示信息
        if val_start < val_end:
            msg = (f"=== 滚动窗口：训练({quarters[train_start]}~{quarters[val_start - 1]})，"
                   f"验证({quarters[val_start]}~{quarters[val_end - 1]})，"
                   f"测试({feat_quarter})，测试目标({test_target_quarter}) ===")
        else:
            msg = (f"=== 滚动窗口：训练({quarters[train_start]}~{quarters[feat_idx - 1]})，"
                   f"测试({feat_quarter})，测试目标({test_target_quarter}) ===")
        logger.info(msg)  # 写入日志文件
        tqdm.write(msg)  # 输出到控制台（不打断进度条）


        # ========== 动态行业编码 ==========
        # 收集训练期和验证期的行业代码（仅用于拟合编码器）
        industry_train_val = []
        for j in range(train_start, train_end):
            industry_train_val.extend(data_list[j]['industry'])
        for j in range(val_start, val_end):
            industry_train_val.extend(data_list[j]['industry'])

        # 防御性检查
        if len(industry_train_val) == 0:
            msg = f"目标季度 {test_target_quarter} 无行业数据，跳过"
            logger.warning(msg)
            tqdm.write(msg)
            continue

        # 拟合 OneHotEncoder（基于历史行业类别）
        industry_encoder = OneHotEncoder(
            sparse_output=False,
            drop='first' if cfg.DROP_ONE_INDUSTRY else None,
            handle_unknown='ignore',  # 测试集中可能出现新行业，忽略
            dtype = np.float32  # 添加这一行
        )
        industry_encoder.fit(np.array(industry_train_val).reshape(-1, 1))


        # 转换训练集
        X_train_raw = np.vstack([data_list[j]['X_raw'] for j in range(train_start, train_end)])
        y_train = np.vstack([data_list[j]['y'] for j in range(train_start, train_end)])
        industry_train = np.concatenate([data_list[j]['industry'] for j in range(train_start, train_end)])
        industry_train_encoded = industry_encoder.transform(np.array(industry_train).reshape(-1, 1))
        X_train = np.hstack([X_train_raw, industry_train_encoded])

        # 转换验证集
        X_val_raw = np.vstack([data_list[j]['X_raw'] for j in range(val_start, val_end)])
        y_val = np.vstack([data_list[j]['y'] for j in range(val_start, val_end)])
        industry_val = np.concatenate([data_list[j]['industry'] for j in range(val_start, val_end)])
        industry_val_encoded = industry_encoder.transform(np.array(industry_val).reshape(-1, 1))
        X_val = np.hstack([X_val_raw, industry_val_encoded])

        # 转换测试集（使用 feat_idx 对应的财务数据）
        # 测试集（使用 feat_idx 对应的财务数据）
        test_data = data_list[feat_idx]
        # 获取测试数据中属于股票池的索引
        mask = [code in valid_stocks for code in test_data['stock_code']]
        if not any(mask):
            msg = f"测试的目标季度 {test_target_quarter} 股票池内无可用财务数据，跳过"
            logger.warning(msg)
            tqdm.write(msg)
            continue
        # y_test = test_data['y']
        X_test_raw = test_data['X_raw'][mask]
        stock_test = test_data['stock_code'][mask]
        industry_test = test_data['industry'][mask]
        industry_test_encoded = industry_encoder.transform(np.array(industry_test).reshape(-1, 1))
        X_test = np.hstack([X_test_raw, industry_test_encoded])

        # 在动态编码后，计算 input_dim
        input_dim = X_train.shape[1]  # 注意 X_train 已经在动态编码中生成


        # ========== 贝叶斯超参数优化（含早停） ==========
        # --- 超参数缓存检查 ---
        # 为当前季度创建一个缓存键（哈希值），该键基于训练数据的形状和随机种子
        hp_key = hashlib.md5(
            (str(X_train.shape) + str(cfg.SEED) + str(test_target_quarter)).encode('utf-8')
        ).hexdigest()

        best_params = global_hp_cache.get(hp_key)
        if best_params is not None:
            # 从内存中读取，不输出任何控制台消息，进度条不受影响
            best_params = {k: int(v) if k in ['hidden_layers',
                                              'hidden_units',
                                              'batch_size'] else v for k,v in best_params.items()}
            msg = f"📦 从统一缓存加载超参数，跳过贝叶斯优化"
            tqdm.write(msg)
            logger.info(msg)  # 仅写入日志文件
        else:
            # 首次遇到该季度，执行贝叶斯优化
            msg = (f"🔍 缓存不存在，开始贝叶斯优化超参数（共 {cfg.FNN_BAYES_N_CALLS} 轮，"
                   f"早停耐心 {cfg.FNN_BAYES_EARLY_STOP_PATIENCE} 次）...")
            logger.info(msg)
            tqdm.write(msg)  # 输出一次提示（首次会出现，之后不会再出现）

            # def bayes_callback(res):
            #     n_done = len(res.func_vals)
            #     print(f"  贝叶斯优化 {n_done}/{cfg.FNN_BAYES_N_CALLS}，当前最优损失: {res.fun:.6f}")
            #     logger.info(f"贝叶斯优化迭代 {n_done}/{cfg.FNN_BAYES_N_CALLS} 完成，当前最优损失: {res.fun:.6f}")

            obj_func, space = create_objective(X_train, y_train, X_val, y_val, input_dim)

            eval_history = []  # 记录 (params, loss)
            # 贝叶斯优化早停配置（可使用 config 中的参数，例如 FNN_EARLY_STOP）
            patience_counter = 0
            best_loss_so_far = float('inf')
            best_params_candidate = None

            # 创建贝叶斯优化进度条
            fnn_bayes_pbar = tqdm(total=cfg.FNN_BAYES_N_CALLS, desc="FNN贝叶斯优化", unit="轮", leave=True)

            def callback(opt_res):
                nonlocal patience_counter, best_loss_so_far, best_params_candidate, eval_history
                # 最后一次评估的参数和损失
                last_params = opt_res.x_iters[-1]
                last_loss = opt_res.func_vals[-1]
                eval_history.append((last_params, last_loss))
                n_done = len(opt_res.x_iters)

                # 更新进度条后缀，显示当前最优收益
                fnn_bayes_pbar.set_postfix({
                    '贝叶斯优化轮次': f'{n_done}/{cfg.FNN_BAYES_N_CALLS}，',
                    '最优损失': f'{best_loss_so_far:.6f}' if best_loss_so_far != float('inf') else 'N/A',
                    '当前损失': f'{last_loss:.6f}',
                    '耐心': f'{patience_counter}/{cfg.FNN_BAYES_EARLY_STOP_PATIENCE}'
                })
                fnn_bayes_pbar.update(1)  # 每评估一次前进一格

                if last_loss < best_loss_so_far - cfg.FNN_BAYES_EARLY_STOP_TOL:
                    best_loss_so_far = last_loss
                    best_params_candidate = last_params
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= cfg.FNN_BAYES_EARLY_STOP_PATIENCE:
                        # 抛出 StopIteration 终止优化，gp_minimize 会捕获并返回当前最优
                        raise StopIteration

            res = None  # 初始化，避免 UnboundLocalError
            try:
                res = gp_minimize(
                    func=obj_func,
                    dimensions=space,
                    n_calls=cfg.FNN_BAYES_N_CALLS,  # 优化迭代次数
                    random_state=cfg.SEED,
                    n_jobs=cfg.NUM_WORKERS,    # 避免多进程与PyTorch冲突
                    callback=callback,  # 每轮迭代后更新进度条
                    verbose=False   # 关键：关闭 gp_minimize 自身的详细打印
                )


            except StopIteration:
            # 早停捕获，最终使用 best_params_candidate
                tqdm.write(f"⏹️ 贝叶斯优化早停 (耐心 {cfg.FNN_BAYES_EARLY_STOP_PATIENCE} 轮无改善)")
            finally:
                fnn_bayes_pbar.close()

            # 优化结束，提取最优参数（若有早停，使用最优候选值）,输出最终结果到控制台和日志
            if best_params_candidate is not None:
                final_x = best_params_candidate
                msg = f"✅ 贝叶斯优化完成，最优验证损失: {best_loss_so_far:.6f}，"
                print(msg)
                logger.info(msg)
            else:
                final_x = res.x
                msg = f"✅ 贝叶斯优化完成，最优损失: {res.fun:.6f}"
                print(msg)
                logger.info(msg)

            best_params = {
                'hidden_layers': int(final_x[0]),
                'hidden_units': int(final_x[1]),
                'dropout_rate': float(final_x[2]),
                'learning_rate': float(final_x[3]),
                'batch_size': int(final_x[4]),
                'activation': final_x[5]
            }

            # 存入统一缓存并立即写回文件
            global_hp_cache[hp_key] = best_params
            with open(UNIFIED_HP_CACHE, 'w') as f:
                json.dump(global_hp_cache, f, indent=2)
            tqdm.write(f"✅ 超参数已存入统一缓存")

        msg = f"最优超参数: {best_params}"
        tqdm.write(msg)
        logger.info(msg)

        # ========== 模型缓存检查（训练或加载） ==========
        model_path = os.path.join(cfg.MODEL_PATH, f"{cfg.MODEL_PREFIX['fnn']}{test_target_quarter}.pth")
        if os.path.exists(model_path):
            print(f"⚡ 模型已存在，直接加载: {model_path}")
            model = FNN(
                input_dim=input_dim,
                hidden_layers=best_params['hidden_layers'],
                hidden_units=best_params['hidden_units'],
                dropout_rate=best_params['dropout_rate'],
                activation=best_params['activation']
            ).to(cfg.DEVICE)
            model.load_state_dict(torch.load(model_path, map_location=cfg.DEVICE))
        else:

            # 使用最优参数训练最终模型（训练集=训练+验证）
            X_final = np.vstack([X_train, X_val])
            y_final = np.vstack([y_train, y_val])

            model = FNN(
                input_dim=input_dim,
                hidden_layers=best_params['hidden_layers'],
                hidden_units=best_params['hidden_units'],
                dropout_rate=best_params['dropout_rate'],
                activation=best_params['activation']
            ).to(cfg.DEVICE)

            # 训练最终模型，使用早停（监控验证集损失需单独切分一部分）
            train_dataset = TensorDataset(torch.tensor(X_final), torch.tensor(y_final))
            val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))  # ✅ 使用独立的验证集
            train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], shuffle=True, num_workers=0)
            val_loader = DataLoader(val_dataset, batch_size=best_params['batch_size'] * 2, shuffle=False)

            model, _ = train_fnn(
                model, train_loader, val_loader,
                epochs=cfg.FNN_EPOCHS,  # 最终训练较多epochs
                lr=best_params['learning_rate'],
                device=cfg.DEVICE,
                early_stop_patience=cfg.FNN_EARLY_STOP,
                show_progress = True  # 显示进度条
            )

            # 保存模型
            torch.save(model.state_dict(), model_path)
            msg = f"模型已保存: {model_path}"
            tqdm.write(msg)
            logger.info(msg)

        # 在测试集上预测
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(X_test).to(cfg.DEVICE)).cpu().numpy().flatten()

        # 构建该季度选股结果
        df_test = pd.DataFrame({
            'quarter': test_target_quarter,
            'stock_code': stock_test,   # 使用动态编码时保存的 stock_test
            'pred_return': pred
        })
        # 按预测收益降序，取前 FNN_TOP_WEIGHT_RATIO 比例的股票
        df_test = df_test.sort_values('pred_return', ascending=False)
        top_n = max(1, int(len(df_test) * cfg.FNN_TOP_WEIGHT_RATIO))
        df_test['selected'] = False
        df_test.iloc[:top_n, df_test.columns.get_loc('selected')] = True
        all_selections.append(df_test)
        # # 在选股完成后，更新进度条后缀，显示最新完成的季度和选股数量
        elapsed_q = time.time() - start_time_q
        hours, rem = divmod(elapsed_q, 3600)
        minutes, seconds = divmod(rem, 60)
        time_str = f"{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"
        print(
            f"季度滚动进度: {i}/{total_windows} [{time_str}] 最新完成: {test_target_quarter} 选中股票数: {top_n} 模型已保存")

    # 合并所有季度结果
    if not all_selections:
        logger.error("未生成任何选股结果")
        return pd.DataFrame()
    result_df = pd.concat(all_selections, ignore_index=True)

    # 保存结果到缓存
    with open(cache_file, 'wb') as f:
        pickle.dump(result_df, f) # type: ignore
    logger.info(f"✅ FNN选股结果已缓存: {cache_file}")

    # 保存选股结果
    result_path = os.path.join(cfg.RESULT_PATH, "fnn_quarterly_selection.csv")
    result_df.to_csv(result_path, index=False, encoding='utf-8-sig')
    logger.info(f"FNN选股结果已保存: {result_path}")

    # 绘制选股结果统计图（各季度选中股票数量）
    plot_fnn_selection(result_df)

    msg = f"✅ FNN季度滚动训练与选股完成"
    tqdm.write(msg)
    logger.info(msg)

    return result_df


def plot_fnn_selection(df_selection: pd.DataFrame):
    """绘制各季度选股数量图"""
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    if df_selection.empty:
        return
    # 按季度统计选中数量
    df_plot = df_selection.groupby('quarter')['selected'].sum().reset_index()
    df_plot['quarter_str'] = df_plot['quarter'].astype(str)
    plt.figure(figsize=(14, 6))
    bars = plt.bar(df_plot['quarter_str'], df_plot['selected'], color='steelblue')
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                 f'{int(height)}', ha='center', va='bottom', fontsize=8)
    plt.xticks(rotation=45)
    plt.xlabel('季度')
    plt.ylabel('选中股票数量')
    plt.title('FNN季度选股数量（前2%）')
    plt.tight_layout()
    save_path = os.path.join(cfg.RESULT_PATH, f"{cfg.PLOT_PREFIX['fnn_portfolio']}selection_count.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"选股数量图已保存: {save_path}")


# ========================== 测试运行 ==========================
if __name__ == "__main__":
    # 需要先加载数据并完成特征选择
    from data_loader import load_all_data
    from stock_pool import build_stock_pool
    from fundamental_processor import (
        get_numeric_feature_columns,  # 添加这一行
        fill_industry_median,
        winsorize_zscore,
        calc_next_quarter_return,
        rf_feature_selection
    )

    cfg.ensure_dirs()

    # 加载原始数据
    df_q, df_f, _, _ = load_all_data()

    # 构建股票池（半年调仓）
    df_pool, rebal_dates = build_stock_pool(df_q)  # 注意 build_stock_pool 返回 tuple

    # 财务数据预处理
    feature_cols = get_numeric_feature_columns(df_f)  # 获取特征列名
    df_f = fill_industry_median(df_f, feature_cols)
    df_f = winsorize_zscore(df_f, feature_cols)
    df_f = calc_next_quarter_return(df_q, df_f)
    best_feats = rf_feature_selection(df_f)

    # 执行滚动训练
    selection = fnn_rolling_train(df_q, df_f, best_feats, df_pool, rebal_dates)
    print(selection.head())