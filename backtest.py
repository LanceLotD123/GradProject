# -*- coding: utf-8 -*-
"""
backtest.py
回测模块
功能：基于DRL每日权重和湍流风控信号，计算策略实际净值与收益率，
      并与中证800基准对比，计算全部学术绩效指标。
"""

import os
import pandas as pd
import numpy as np
import config as cfg
import logging
from typing import Callable, Optional, Tuple, List, Dict
from scipy.optimize import minimize
from tqdm import tqdm
from drl_model import filter_single_stock_tradable

logger = logging.getLogger("Backtest")
logger.setLevel(logging.INFO)


def apply_risk_control(weights_df: pd.DataFrame,
                       turb_df: pd.DataFrame,
                       ) -> pd.DataFrame:
    """
    将湍流风控信号应用到每日权重上，生成实际持仓权重。
    规则：若当日position=0（空仓），则将权重全部分配给现金（权重列 'CASH' = 1.0，其余为0）。
          若position=1（持仓），则保持原有权重（已在DRL回测中考虑了校准，此处直接使用）。
    参数：
        weights_df: DRL回测输出的每日权重，index为日期，columns包含'CASH'及股票代码
        turb_df: 风险控制信号表，包含date和position列（1持仓，0空仓）
        rf_daily: 日度无风险利率序列，用于计算空仓期间现金收益（删去，实际现金收益已在returns_matrix中包含）
    返回：
        actual_weights_df: 经过风控调整后的每日实际持仓权重
    """
    # 确保日期对齐
    turb_dict = dict(zip(turb_df['date'], turb_df['position']))
    actual_weights = weights_df.copy()
    for date, row in actual_weights.iterrows():
        pos = turb_dict.get(date, 1)  # 默认持仓
        if pos == 0:
            # 空仓：全部转为现金
            actual_weights.loc[date, :] = 0.0
            actual_weights.loc[date, 'CASH'] = 1.0
    return actual_weights


def compute_portfolio_returns(weights_df: pd.DataFrame,
                              returns_matrix: pd.DataFrame,
                              ) -> pd.Series:
    """
    根据每日持仓权重和资产收益率计算投资组合的日收益率序列。
    权重为当日开盘调仓后的目标权重（已考虑校准和风控），收益率为当日收盘价计算的收益率。
    现金资产收益率使用无风险利率。
    参数：
        weights_df: 每日实际持仓权重，index为日期，columns为资产（含CASH）
        returns_matrix: 每日资产收益率矩阵，index为日期，columns为资产（含CASH）
        rf_daily: 无风险利率序列（仅用于验证，实际现金收益已在returns_matrix中包含）
    返回：
        port_ret: 策略日收益率序列（index为日期）
    """
    # 对齐日期
    common_dates = weights_df.index.intersection(returns_matrix.index)
    if len(common_dates) < 2:
        return pd.Series(dtype=float)

    # 提取对齐后的权重矩阵和收益率矩阵
    W = weights_df.loc[common_dates].values  # (T, n_assets)
    R = returns_matrix.loc[common_dates].values  # (T, n_assets)

    # 前一天的权重乘以后一天的收益率（注意错位）
    port_ret_arr = np.sum(W[:-1] * R[1:], axis=1)

    port_ret = pd.Series(port_ret_arr, index=common_dates[1:])
    return port_ret


def compute_daily_returns_from_nav(nav_series: pd.Series) -> pd.Series:
    """从净值序列计算日收益率（用于无权重数据的情况）"""
    return nav_series.pct_change().dropna()


def compute_turnover(weights_df: pd.DataFrame,
                     exclude_cash: bool = True) -> pd.Series:
    """
    计算每日换手率（权重变动绝对值之和的一半？此处采用双边变动绝对值之和，符合学术惯例）
    公式：turnover_t = sum(|w_{t,i} - w_{t-1,i}|) / 2? 实际换手率常定义为买入或卖出量，双边和除以2。
    但交易成本已基于双边绝对值之和计算，此处为指标统计，我们计算单边换手率 = 0.5 * sum(|Δw|)。
    返回日换手率序列。
    """
    weights_df = weights_df.copy()
    if exclude_cash and 'CASH' in weights_df.columns:
        weights_df = weights_df.drop(columns=['CASH'])
    # 计算每行权重与上一行的绝对差异之和 (按行 sum)
    delta = weights_df.diff().abs().sum(axis=1)    # 每日各资产权重变化绝对值之和
    # 第一个交易日换手率为 0（因为没有前一日）
    delta.iloc[0] = 0
    # 单边换手率（双边绝对值和的一半）
    turnover = 0.5 * delta
    return turnover


def calc_performance(port_ret: pd.Series,
                     bench_ret: pd.Series,
                     rf_daily: pd.Series,
                     weights_df: Optional[pd.DataFrame] = None) -> dict:
    """
    计算所有绩效评估指标。
    参数：
        port_ret: 策略日收益率序列（index为日期）
        bench_ret: 基准日收益率序列（中证800）
        rf_daily: 无风险日利率序列
        weights_df: 每日权重DataFrame（用于计算换手率，可选）
    返回：
        metrics: 包含各指标的字典
    """
    # 对齐日期
    common_idx = port_ret.index.intersection(bench_ret.index).intersection(rf_daily.index)
    port = port_ret.loc[common_idx]
    bench = bench_ret.loc[common_idx]
    rf = rf_daily.loc[common_idx]

    if len(port) < 2:
        logger.error("有效收益率数据不足，无法计算指标")
        return {}

    # 累计净值 APV
    port_nav = (1 + port).cumprod()
    # bench_nav = (1 + bench).cumprod()   #已在main里计算
    apv = port_nav.iloc[-1]

    # 年化收益率 AR
    n_days = len(port)
    years = n_days / cfg.TRADING_DAYS_PER_YEAR
    ar = (apv) ** (1 / years) - 1 if years > 0 else 0.0

    # 年化波动率
    annual_vol = port.std() * np.sqrt(cfg.TRADING_DAYS_PER_YEAR)

    # 超额收益
    excess_ret = port - rf
    bench_excess = bench - rf

    # 夏普比率 SR (年化)
    sr = (excess_ret.mean() / excess_ret.std()) * np.sqrt(cfg.TRADING_DAYS_PER_YEAR) if excess_ret.std() > 1e-8 else 0.0

    # 索提诺比率 StR (使用下行标准差)
    downside = excess_ret[excess_ret < 0]
    downside_std = downside.std() if len(downside) > 1 else 0.0
    str_ratio = (excess_ret.mean() / downside_std) * np.sqrt(cfg.TRADING_DAYS_PER_YEAR) if downside_std > 1e-8 else 0.0

    # 最大回撤 MDD
    cumulative = (1 + port).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    mdd = drawdown.min()

    # 卡玛比率 CR
    cr = -ar / mdd if mdd < 0 else 0.0

    # 信息比率 IR (相对于基准)
    active_ret = port - bench
    ir = (active_ret.mean() / active_ret.std()) * np.sqrt(cfg.TRADING_DAYS_PER_YEAR) if active_ret.std() > 1e-8 else 0.0

    # 年化换手率 (若提供权重)
    annual_turnover = np.nan
    if weights_df is not None and not weights_df.empty:
        turnover = compute_turnover(weights_df)
        annual_turnover = turnover.mean() * cfg.TRADING_DAYS_PER_YEAR

    # 日度胜率
    win_rate = (port > 0).mean()

    # Alpha 和 Beta (CAPM)
    # 回归 port_excess = alpha + beta * bench_excess + epsilon
    if len(common_idx) > 2:
        import statsmodels.api as sm
        X = sm.add_constant(bench_excess)
        model = sm.OLS(excess_ret, X).fit()
        alpha = model.params['const'] * cfg.TRADING_DAYS_PER_YEAR  # 年化
        beta = model.params.iloc[1] if len(model.params) > 1 else 0.0
    else:
        alpha = np.nan
        beta = np.nan

    metrics = {
        "APV": apv,
        "AR": ar,
        "annual_volatility": annual_vol,
        "SR": sr,
        "StR": str_ratio,
        "MDD": mdd,
        "CR": cr,
        "IR": ir,
        "annual_turnover": annual_turnover,
        "win_rate": win_rate,
        "alpha": alpha,
        "beta": beta
    }
    return metrics


def run_deterministic_backtest(
    df_quote: pd.DataFrame,
    quarterly_stocks: Dict[str, List[str]],
    target_weight_func: Callable[[pd.Timestamp, np.ndarray, int], np.ndarray],  # (date, current_weights, n_assets) -> target_weights
    rebal_dates: List[pd.Timestamp],          # 执行日（周一）列表
    trading_days: List[pd.Timestamp],
    initial_capital: float = 1.0,
    rf_daily: Optional[pd.Series] = None,
    progress_desc: str = "回测进度"   # 新增
) -> pd.Series:
    """
    通用回测引擎：完全复刻 DRL 的交易逻辑，但目标权重由 target_weight_func 提供。
    返回净值序列。
    """
    # ---------- 预处理：季度收益矩阵缓存 ----------
    quarter_pivots = {}
    for q, stocks in quarterly_stocks.items():
        if not stocks:
            continue
        df_sub = df_quote[df_quote['stock_code'].isin(stocks)]
        pivot = df_sub.pivot(index='date', columns='stock_code', values='return_with_div')
        pivot = pivot.reindex(columns=stocks, fill_value=0.0)
        pivot = pivot.reindex(trading_days).fillna(0.0)
        quarter_pivots[q] = pivot

    # ---------- 初始化 ----------
    total_asset = initial_capital
    current_weights = np.zeros(1)          # 占位，后面动态调整
    cash_pool = initial_capital
    pending_sell = {}
    suspend_counter = {}
    last_valid_price = {}
    resumed_today = set()
    old_asset_names_global = None

    quote_by_date = {d: df_quote[df_quote['date'] == d] for d in trading_days}
    rf_series = rf_daily.reindex(trading_days).fillna(0.0) if rf_daily is not None else pd.Series(0.0, index=trading_days)

    port_nav = pd.Series(index=trading_days, dtype=float)
    port_nav.iloc[0] = initial_capital

    # # 记录是否首次初始化
    # initialized = False

    for i, date in enumerate(tqdm(trading_days, desc=progress_desc, unit="日")):
        # ---- 确定当前季度、股票列表、收益率矩阵 ----
        current_quarter = None
        for q in sorted(quarterly_stocks.keys()):
            if pd.Period(q).start_time <= date <= pd.Period(q).end_time:
                current_quarter = q
                break
        if current_quarter is None:
            current_quarter = sorted(quarterly_stocks.keys())[0]

        stock_list = quarterly_stocks[current_quarter]
        n_assets = len(stock_list)
        asset_names = ['CASH'] + stock_list
        ret_pivot = quarter_pivots[current_quarter]

        # ---- 首次或季度切换时，重建持仓向量 ----
        if current_weights is None or len(current_weights) != len(asset_names):
            if current_weights is not None and old_asset_names_global is not None:
                # 跨季度：保留重叠持股的权重，卖出非重叠，买入现金
                old_weights = current_weights.copy()
                old_asset_names = old_asset_names_global  # 需保存上一期的资产名称列表
                new_weights = np.zeros(len(asset_names))
                new_weights[0] = 1.0  # 先全现金

                for idx, old_asset in enumerate(old_asset_names):
                    if old_asset == 'CASH':
                        continue
                    if old_asset in asset_names:
                        new_idx = asset_names.index(old_asset)
                        new_weights[new_idx] = old_weights[idx]
                    else:
                        # 卖出，资金进入现金池
                        sell_value = old_weights[idx] * total_asset
                        cash_pool += sell_value * (1 - cfg.TRANSACTION_COST_SINGLE)
                new_weights[0] = cash_pool / total_asset if total_asset > 0 else 1.0
                current_weights = new_weights
                cash_pool = current_weights[0] * total_asset
            else:
                # 首日等权建仓（无成本）
                current_weights = np.zeros(len(asset_names))
                current_weights[0] = 1.0
                cash_pool = initial_capital

            # 更新辅助变量
            pending_sell = {i: 0.0 for i in range(1, len(asset_names))}
            suspend_counter = {stk: 0 for stk in stock_list}
            last_valid_price = {stk: np.nan for stk in stock_list}
            old_asset_names_global = asset_names.copy()

        # ---- 沿用昨日净值（若尚未赋值） ----
        if i > 0 and pd.isna(port_nav.iloc[i]):
            port_nav.iloc[i] = port_nav.iloc[i - 1]

        # ---- 更新有效价格、复牌判断 ----
        for idx, stk in enumerate(stock_list, start=1):
            row = quote_by_date.get(date, pd.DataFrame())
            stock_data = row[row['stock_code'] == stk]
            if not stock_data.empty and stock_data['trading_volume'].iloc[0] > 0:
                last_valid_price[stk] = stock_data['close'].iloc[0]
                if suspend_counter.get(stk, 0) >= 1:
                    resumed_today.add(stk)

        # ---- 调仓日：计算目标权重并执行交易 ----
        if date in rebal_dates and i > 0:
            # # 获取当前权重（向量）
            #             # w = current_weights.copy()
            #             # # 调用外部回调得到目标权重（等权 or MV）
            #             # target_w = target_weight_func(date, w, n_assets)
            # 当前股票部分权重（归一化）
            stock_w = current_weights[1:] / current_weights[1:].sum() if current_weights[1:].sum() > 0 else np.ones(
                n_assets) / n_assets
            target_stock_w = target_weight_func(date, stock_w, n_assets)  # 只股票，归一化
            # 扩展为包含现金头的全权重
            target_full = np.zeros(len(asset_names))
            target_full[1:] = target_stock_w / (target_stock_w.sum() + 1e-12)

            # ---- 可交易性过滤、执行交易（完全复制 backtest_policy 的逻辑） ----
            # 注意：此处的买卖逻辑与 DRL 完全一致
            for idx in range(1, len(asset_names)):
                stk = stock_list[idx - 1]
                if stk in resumed_today:
                    continue
                # 处理待卖出指令
                if pending_sell[idx] > 0:
                    row = quote_by_date.get(date, pd.DataFrame())
                    stock_data = row[row['stock_code'] == stk]
                    can_sell = False
                    if not stock_data.empty:
                        vol = stock_data['trading_volume'].iloc[0]
                        if vol > 0:
                            limit_status = stock_data['limit_status'].iloc[0]
                            limit_down = stock_data['limit_down_price'].iloc[0]
                            low = stock_data['low'].iloc[0]
                            if not (limit_status == -1 and low <= limit_down):
                                sell_price = stock_data['open'].iloc[0]
                                sell_value = pending_sell[idx] * sell_price
                                cash_pool += sell_value * (1.0 - cfg.TRANSACTION_COST_SINGLE)
                                current_mv = current_weights[idx] * total_asset
                                current_mv -= sell_value
                                current_weights[idx] = current_mv / total_asset if total_asset > 0 else 0.0
                                pending_sell[idx] = 0.0
                                can_sell = True
                    if not can_sell:
                        pass

            # 计算当前目标市值差异
            target_mv = target_full * total_asset
            current_mv = current_weights * total_asset
            diff_mv = target_mv - current_mv

            # 执行买卖
            for idx in range(1, len(asset_names)):
                stk = stock_list[idx - 1]
                row = quote_by_date.get(date, pd.DataFrame())
                stock_data = row[row['stock_code'] == stk]
                tradable = filter_single_stock_tradable(stock_data)
                if diff_mv[idx] > 1e-10:
                    if not tradable['buy']:
                        continue
                    buy_value = diff_mv[idx]
                    cash_pool -= buy_value * (1.0 + cfg.TRANSACTION_COST_SINGLE)
                    current_mv[idx] += buy_value
                elif diff_mv[idx] < -1e-10:
                    sell_value = -diff_mv[idx]
                    if not tradable['sell']:
                        current_price = stock_data['open'].iloc[0] if not stock_data.empty else 0.0
                        if current_price > 0:
                            shares_to_sell = sell_value / current_price
                            pending_sell[idx] += shares_to_sell
                        continue
                    cash_pool += sell_value * (1.0 - cfg.TRANSACTION_COST_SINGLE)
                    current_mv[idx] -= sell_value

            # 更新总资产和权重
            total_asset = cash_pool + current_mv[1:].sum()
            current_weights[0] = cash_pool / total_asset
            current_weights[1:] = current_mv[1:] / total_asset

        # ---- 收盘后：现金无风险收益 + 股票收益 ----
        if i > 0:
            ret_vec = ret_pivot.loc[date].values
            cash_pool *= (1.0 + rf_series.get(date, 0.0))
            stock_ret = ret_vec           # 注意 ret_pivot 不含现金列，所以直接对应股票索引
            current_mv = current_weights[1:] * total_asset
            current_mv *= (1.0 + stock_ret)
            total_asset = cash_pool + current_mv.sum()
            current_weights[0] = cash_pool / total_asset
            current_weights[1:] = current_mv / total_asset

        # ---- 停牌计数更新 ----
        for idx, stk in enumerate(stock_list, start=1):
            if date in quote_by_date:
                row = quote_by_date[date][quote_by_date[date]['stock_code'] == stk]
                if row.empty or (row['trading_volume'].iloc[0] <= 0):
                    suspend_counter[stk] = suspend_counter.get(stk, 0) + 1
                else:
                    suspend_counter[stk] = 0
            else:
                suspend_counter[stk] = suspend_counter.get(stk, 0) + 1

        # 记录净值
        port_nav[date] = total_asset
        resumed_today.clear()

    return port_nav.dropna()


def compute_ew_benchmark(
        df_quote: pd.DataFrame,
        quarterly_stocks: Dict[str, List[str]],      # 新参数
        rebal_dates: List[pd.Timestamp],
        trading_days: List[pd.Timestamp],
        initial_capital: float = 1.0
) -> pd.Series:
    """
    [完整版] 等权重组合滚动回测：每周/每月调仓（与传入的 rebal_dates 节奏一致）。
    规则：每月最后一个交易日调仓，等权重分配于所有给定股票。
    严格双边交易成本 cfg.TRANSACTION_COST_SINGLE，完全公平对比。
    无现金头寸，始终满仓
    """

    def ew_target_func(date, current_weights, n_assets):
        _ = date, current_weights
        return np.full(n_assets, 1.0 / n_assets)

    return run_deterministic_backtest(
        df_quote, quarterly_stocks, ew_target_func,
        rebal_dates, trading_days, initial_capital,progress_desc='EW组合回测进度'

    )

def compute_mv_benchmark(
    df_quote: pd.DataFrame,
    quarterly_stocks: Dict[str, List[str]],      # 新参数
    rebal_dates: List[pd.Timestamp],
    trading_days: List[pd.Timestamp],
    initial_capital: float = 1.0
) -> pd.Series:
    """
    [完整版] 最小方差组合滚动回测。
    规则：每月最后一个交易日滚动优化最小方差组合，约束 w>=0, sum(w)=1。
    严格扣除交易成本，完全公平对比。
    """
    def mv_target_func(date, current_weights, n_assets):
        # 获取当前季度数据
        _ = current_weights
        q = None
        for k, v in quarterly_stocks.items():
            if pd.Period(k).start_time <= date <= pd.Period(k).end_time:
                q = k
                break
        if q is None:
            q = sorted(quarterly_stocks.keys())[0]
        stocks = quarterly_stocks[q]
        # 构建收益率矩阵（取过去252日）
        df_sub = df_quote[df_quote['stock_code'].isin(stocks)]
        ret_pivot = df_sub.pivot(index='date', columns='stock_code', values='return_with_div')
        ret_pivot = ret_pivot.reindex(columns=stocks, fill_value=0.0)
        past_ret = ret_pivot.loc[:date].tail(252)
        cov = past_ret.cov().values + np.eye(n_assets) * 1e-8
        def obj(w):
            return 0.5 * w.dot(cov).dot(w)
        cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        bounds = [(0, 1) for _ in range(n_assets)]
        res = minimize(obj, np.ones(n_assets)/n_assets, method='SLSQP', bounds=bounds, constraints=cons)
        return res.x if res.success else np.full(n_assets, 1.0/n_assets)

    return run_deterministic_backtest(
        df_quote, quarterly_stocks, mv_target_func,
        rebal_dates, trading_days, initial_capital, progress_desc='MV组合回测进度'
    )


def save_metrics(metrics: dict, filename: str = "绩效指标.csv"):
    """保存指标到CSV文件"""
    df = pd.DataFrame([metrics])
    path = os.path.join(cfg.RESULT_PATH, filename)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    logger.info(f"✅ 绩效指标已保存至 {path}")


def full_backtest(drl_weights: pd.DataFrame,
                  drl_nav: pd.Series,
                  returns_matrix: pd.DataFrame,
                  bench_ret: pd.Series,
                  rf_daily: pd.Series,
                  turb_df: Optional[pd.DataFrame] = None) -> Tuple[dict, pd.Series, pd.Series]:
    """
    完整的回测流程：应用风控 → 计算策略收益率 → 计算指标 → 返回结果。
    参数：
        drl_weights: DRL模型输出的每日权重 (index=日期, columns=资产)
        drl_nav: DRL模型直接输出的净值序列 (若未提供weights可用，但建议使用weights计算更精确)
        returns_matrix: 每日资产收益率矩阵 (含现金)
        bench_ret: 基准日收益率序列
        rf_daily: 无风险日利率序列
        turb_df: 湍流风控信号DataFrame (含date和position列)
    返回：
        metrics: 绩效指标字典
        port_ret: 策略日收益率序列
        port_nav: 策略净值序列
    """
    logger.info("=" * 60)
    logger.info("开始回测与绩效评估")

    # 1. 应用风控信号
    if turb_df is not None:
        actual_weights = apply_risk_control(drl_weights, turb_df)
    else:
        actual_weights = drl_weights

    # # ========== 新增：对齐权重与收益率矩阵的列 ==========
    # # 确保 actual_weights 和 returns_matrix 包含相同的资产列，且顺序一致
    # common_cols = actual_weights.columns.intersection(returns_matrix.columns)
    # # 按字母顺序排序以固定位置（保证 CASH 仍在最前？可自定义）
    # sorted_cols = ['CASH'] + sorted([c for c in common_cols if c != 'CASH'])
    # actual_weights = actual_weights[sorted_cols]
    # returns_matrix = returns_matrix[sorted_cols]
    # # ====================================================

    # 2. 计算策略日收益率
    # 直接使用 drl_nav（已含风控）
    if drl_nav is not None and len(drl_nav) > 1:
        port_ret = drl_nav.pct_change().dropna()
    elif actual_weights is not None and not actual_weights.empty:
        # 降级方案：权重计算（作为备用）
        port_ret = compute_portfolio_returns(actual_weights, returns_matrix)
    else:
        port_ret = pd.Series(dtype=float)

    # 3. 计算净值
    if not port_ret.empty:
        port_nav = (1 + port_ret).cumprod()
    else:
        port_nav = pd.Series(dtype=float)

    # 4. 计算指标
    metrics = calc_performance(port_ret, bench_ret, rf_daily, weights_df=actual_weights)

    # 5. 保存结果
    save_metrics(metrics)
    # 保存策略净值
    nav_path = os.path.join(cfg.RESULT_PATH, "portfolio_nav.csv")
    port_nav.to_csv(nav_path, index=True, header=['NAV'])
    logger.info(f"策略净值已保存至 {nav_path}")

    logger.info("✅ 回测完成")
    return metrics, port_ret, port_nav


# ========================== 测试运行 ==========================
if __name__ == "__main__":
    # 示例：需要前置模块提供数据，此处仅演示结构
    print("Backtest module ready.")