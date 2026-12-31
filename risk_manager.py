# -*- coding: utf-8 -*-
"""
risk_manager.py
湍流指数风险控制模块
功能：每日计算湍流指数 → 超阈值次日开盘清仓 → 回落至阈值×恢复系数以下恢复交易
严格基于 config.py 参数
"""

import os
import pandas as pd
import numpy as np
import config as cfg
import matplotlib.pyplot as plt
import logging
from tqdm import tqdm

# 配置日志
logger = logging.getLogger("RiskManager")
logger.setLevel(logging.INFO)

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def calc_turbulence_index(df_quote: pd.DataFrame) -> pd.DataFrame:
    """
    计算每日湍流指数（Kritzman & Li, 2010）
    公式：d_t = (y_t - μ)ᵀ Σ⁻¹ (y_t - μ)
    其中：
        y_t 为 t 日所有股票的收益率向量（使用 Dretwd 考虑现金红利再投资）
        μ 为过去 TURBULENCE_WINDOW 个交易日收益率的样本均值向量
        Σ 为过去 TURBULENCE_WINDOW 个交易日收益率的样本协方差矩阵
    注意：停牌日收益率填0，避免计算异常；协方差矩阵可能奇异，使用伪逆。

    参数：
        df_quote: 清洗后的量价数据，必须包含 date, stock_code, return_with_div 列

    返回：
        turb_df: DataFrame，包含 date 和 turbulence 两列
    """
    logger.info("开始计算湍流指数...")
    # 提取收益率数据并构建宽表（行=日期，列=股票代码）
    ret_pivot = df_quote.pivot(index='date',
                               columns='stock_code',
                               values='return_with_div')
    # 缺失值填0（停牌日无收益）
    ret_pivot = ret_pivot.fillna(0.0)

    # 按日期排序
    ret_pivot = ret_pivot.sort_index()
    dates = ret_pivot.index
    ret_array = ret_pivot.values  # (T, N)

    window = cfg.TURBULENCE_WINDOW
    T, N = ret_array.shape
    turbulence = np.full(T, np.nan)

    # 滑动窗口计算湍流指数（从第window天开始）
    for t in tqdm(range(window, T), desc="湍流指数计算", unit="天"):
        window_data = ret_array[t - window:t, :]  # (window, N)
        # 计算样本均值 μ (N,)
        mu = np.mean(window_data, axis=0)
        # 计算样本协方差 Σ (N, N)
        # 注意：若某些股票在窗口内全是0（停牌），协方差矩阵可能奇异，使用伪逆
        cov = np.cov(window_data, rowvar=False)
        # 今日收益率向量 y_t (N,)
        y_t = ret_array[t, :]
        # 计算马氏距离
        diff = y_t - mu
        try:
            inv_cov = np.linalg.pinv(cov)  # 伪逆处理奇异矩阵
            d_t = diff @ inv_cov @ diff.T
        except np.linalg.LinAlgError:
            d_t = np.nan
        turbulence[t] = d_t

    turb_df = pd.DataFrame({
        'date': dates,
        'turbulence': turbulence
    })
    # 剔除前window-1天的NaN
    turb_df = turb_df.dropna(subset=['turbulence']).reset_index(drop=True)

    # 保存湍流指数序列
    turb_save_path = os.path.join(cfg.RESULT_PATH, "湍流指数.csv")
    turb_df.to_csv(turb_save_path, index=False, encoding='utf-8-sig')
    logger.info(f"湍流指数已保存至 {turb_save_path}")

    return turb_df


def risk_control(turb_df: pd.DataFrame,
                 threshold_quantile: float = 0.95,  #默认值，在 drl_rolling_train 中调用 risk_control 时已经显式传入了 cfg.RISK_THRESHOLDS[1]（0.95），会覆盖该默认值。
                 recover_coef: float = None,
                 min_window: int = None
                 ) -> pd.DataFrame:
    """
    根据湍流指数生成风控信号。
    规则：
        - 若当日湍流指数 > 历史阈值（基于过去数据的分位数），则次日开盘清仓（信号=-1）
        - 清仓后，逐日判断：若湍流指数回落至 阈值 × recover_coef 以下，则次日恢复满仓（信号=1）
        - 其他情况维持前一日信号（0表示无操作，沿用前序状态）
    注意：历史阈值基于已发生的所有数据计算，但为严格避免未来函数，应使用截至当日的滚动分位数。

    参数：
        turb_df: 包含 date 和 turbulence 的 DataFrame
        threshold_quantile: 阈值分位数，如0.95表示取历史湍流指数的95%分位数作为阈值
        recover_coef: 恢复系数，若为None则使用 cfg.TURBULENCE_RECOVER_THRESHOLD
        min_window: 滚动窗口最小长度（交易日数）。若为None，则默认使用 cfg.TURBULENCE_WINDOW
    返回：
        turb_df: 添加了 signal 列的 DataFrame，signal: 1=持有/恢复，-1=清仓，0=维持
    """
    if turb_df is None or turb_df.empty:
        msg = f"湍流数据为空，跳过风控"
        tqdm.write(msg)
        logger.warning(msg)
        # 返回一个全持仓的空 DataFrame，保持接口一致
        return pd.DataFrame(columns=['date', 'position', 'signal', 'threshold', 'recover_threshold'])

    if recover_coef is None:
        recover_coef = cfg.TURBULENCE_RECOVER_THRESHOLD
    if min_window is None:
        min_window = cfg.TURBULENCE_WINDOW

    logger.info(f"开始生成滚动分位数风险信号，分位数: {threshold_quantile}, 最小窗口: {min_window}")

    n = len(turb_df)
    positions = np.ones(n, dtype=int)  # 预先分配数组，1=持仓，0=空仓
    thresholds = np.full(n, np.nan)
    recover_thresholds = np.full(n, np.nan)

    is_holding = True
    for i in range(1, n):
        # 截至前一日（i-1）的所有历史湍流指数
        historical = turb_df['turbulence'].iloc[:i].values

        # 数据不足时保持持仓，不计算阈值
        if len(historical) < min_window:
            # 直接将 positions 作为新列添加到 DataFrame，无需再生成列表后再转换。
            positions[i] = 1 if is_holding else 0  # 按索引修改
            continue

        # 计算阈值（全样本分位数，可根据需要改为滚动）
        threshold = np.quantile(historical, threshold_quantile)
        recover_th = threshold * recover_coef
        # logger.info(f"湍流指数阈值 (分位数{threshold_quantile:.2f}): {threshold:.4f}, 恢复阈值: {recover_th:.4f}")  #每天打印

        thresholds[i] = threshold
        recover_thresholds[i] = recover_th

        prev_turb = turb_df['turbulence'].iloc[i-1]
        if is_holding and prev_turb > threshold:
            is_holding = False
        elif not is_holding and prev_turb < recover_th:
            is_holding = True

        # 直接将 positions 作为新列添加到 DataFrame，无需再生成列表后再转换。
        positions[i] = 1 if is_holding else 0  # 按索引修改

    turb_df['position'] = positions

    # 同时生成信号列（-1,1,0）以便其他用途
    signal_list = []
    for i in range(n):
        if i == 0:
            signal_list.append(1 if positions[i]==1 else -1)
        else:
            if positions[i] == 1 and positions[i-1] == 0:
                signal_list.append(1)   # 恢复信号
            elif positions[i] == 0 and positions[i-1] == 1:
                signal_list.append(-1)  # 清仓信号
            else:
                signal_list.append(0)   # 无变化
    turb_df['signal'] = signal_list
    # 在 risk_control 中，循环结束后添加：
    turb_df['threshold'] = thresholds
    turb_df['recover_threshold'] = recover_thresholds

    # 记录最终使用的全样本阈值（仅用于参考，不影响回测）
    full_sample_threshold = np.quantile(turb_df['turbulence'].values, threshold_quantile)
    logger.info(
        f"滚动分位数风控信号生成完成，参考全样本阈值: {full_sample_threshold:.4f}, 清仓次数: {(turb_df['signal'] == -1).sum()}")

    return turb_df


def generate_threshold_signals(turb_df: pd.DataFrame) -> dict:
    """
    测试配置中的多个阈值分位数，返回各阈值下的信号DataFrame字典。
    用于评估不同阈值对策略的影响，选择最佳阈值。
    """
    signals_dict = {}
    for q in cfg.RISK_THRESHOLDS:
        df_sig = risk_control(turb_df, threshold_quantile=q)
        signals_dict[q] = df_sig
        # 保存各阈值信号
        sig_path = os.path.join(cfg.RESULT_PATH, f"湍流风控信号_q{int(q*100)}.csv")
        df_sig.to_csv(sig_path, index=False, encoding='utf-8-sig')
    return signals_dict


def plot_turbulence(turb_df: pd.DataFrame,
                    threshold_line: pd.Series = None,
                    recover_line: pd.Series = None,
                    suffix: str = ""          # 新增后缀
                    ):
    """
    绘制湍流指数时序图，并可选择添加动态阈值线，同时显示动态滚动阈值和恢复阈值（数值在最新的数据点旁显示）。
    若提供 threshold_line (index=date, value=threshold)，则绘制。
    若 threshold_line 和 recover_line 不为空，图例会显示最后一天的数值。
    用于实时监控和展示动态阈值变化。
    turb_df 必须包含列：'date', 'turbulence', 'threshold', 'recover_threshold'
    """
    plt.figure(figsize=(16, 6))
    plt.plot(turb_df['date'], turb_df['turbulence'],
             color='steelblue', linewidth=1.0, label='湍流指数')

    # 全样本分位数参考线（静态）
    full_th = np.quantile(turb_df['turbulence'].dropna(), cfg.RISK_THRESHOLDS[1])  # 可调整分位数
    plt.axhline(y=full_th, color='red', linestyle='--', linewidth=1.5,
                label=f'全样本阈值 ({cfg.RISK_THRESHOLDS[1]*100:.0f}%分位: {full_th:.2f})')

    # 动态阈值线
    if threshold_line is not None:
        plt.plot(turb_df['date'], threshold_line,
                 color='darkorange', linewidth=1.0, label='滚动阈值(95%分位)')
    if recover_line is not None:
        plt.plot(turb_df['date'], recover_line,
                 color='green', linestyle=':', linewidth=1.0, label='滚动恢复阈值')

    plt.title("市场湍流指数与动态风控阈值", fontsize=14)
    plt.xlabel("日期", fontsize=12)
    plt.ylabel("湍流指数", fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # 修改保存路径部分
    if suffix:
        filename = f"{cfg.PLOT_PREFIX['turbulence']}index_{suffix}.png"
    else:
        filename = f"{cfg.PLOT_PREFIX['turbulence']}index.png"
    save_path = os.path.join(cfg.RESULT_PATH, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"湍流指数图表已保存: {save_path}")


def plot_risk_control_effect(turb_df: pd.DataFrame, nav_before: pd.Series, nav_after: pd.Series):
    """
    绘制风控前后净值对比图（供回测模块调用）。
    """
    plt.figure(figsize=(16, 6))
    plt.plot(nav_before.index, nav_before.values, label='风控前净值', color='gray', alpha=0.7)
    plt.plot(nav_after.index, nav_after.values, label='风控后净值', color='steelblue', linewidth=2)
    # 标记清仓区间
    turb_df = turb_df.sort_values('date')
    clear_starts = turb_df[turb_df['signal'] == -1]['date'].tolist()
    clear_ends = turb_df[turb_df['signal'] == 1]['date'].tolist()
    for start in clear_starts:
        # 找到对应的结束日
        end_candidates = [e for e in clear_ends if e > start]
        end = end_candidates[0] if end_candidates else turb_df['date'].max()
        plt.axvspan(start, end, alpha=0.2, color='red')
    plt.title("湍流风控效果对比", fontsize=14)
    plt.xlabel("日期", fontsize=12)
    plt.ylabel("净值", fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(cfg.RESULT_PATH, f"{cfg.PLOT_PREFIX['turbulence']}nav_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"风控效果对比图已保存: {save_path}")


# ========================== 测试运行 ==========================
if __name__ == "__main__":
    from data_loader import load_all_data
    cfg.ensure_dirs()
    df_q, _, _, _ = load_all_data()
    turb_df = calc_turbulence_index(df_q)
    # 测试95%分位数信号
    df_signal = risk_control(turb_df, threshold_quantile=0.95)
    print(df_signal.head())