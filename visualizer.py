# -*- coding: utf-8 -*-
"""
visualizer.py
全图表生成模块
功能：生成所有论文所需图表，包括净值对比、回撤曲线、绩效指标柱状图、权重分布热力图等。
严格基于 config.py 中的路径与命名规范。
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import config as cfg
import logging
from typing import Optional  # 修改函数签名，将 dict 改为 Optional[pd.Series]

# 配置日志
logger = logging.getLogger("Visualizer")
logger.setLevel(logging.INFO)

# 设置全局字体与样式
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10


def plot_nav_curve(port_nav: pd.Series,
                   bench_nav: pd.Series,
                   ew_nav: Optional[pd.Series] = None,
                   mv_nav: Optional[pd.Series] = None,
                   title: str = "策略及各基准净值与指数走势对比",
                   save_name: str = None,
                   ):
    """
    绘制策略净值与基准净值对比曲线。
    参数：
        port_nav: 策略净值序列，index为日期
        bench_nav: 基准净值序列，index为日期
        title: 图表标题
        save_name: 保存文件名（不含扩展名），默认使用配置前缀
    """
    if port_nav.empty or bench_nav.empty:
        logger.warning("净值序列为空，跳过净值对比图绘制")
        return

    plt.figure(figsize=(16, 6))

    plt.plot(port_nav.index, port_nav.values, label='策略净值', linewidth=2, color='steelblue')
    plt.plot(bench_nav.index, bench_nav.values, label='中证800指数 (期初=1)', linewidth=2, color='darkorange', alpha=0.8)
    if ew_nav is not None and not ew_nav.empty:
        plt.plot(ew_nav.index, ew_nav.values, label='等权重 (EW) 净值', linewidth=2, color='green', alpha=0.6,
                 linestyle='--')
    if mv_nav is not None and not mv_nav.empty:
        plt.plot(mv_nav.index, mv_nav.values, label='最小方差 (MV) 净值', linewidth=2, color='purple', alpha=0.6,
                 linestyle=':')

    plt.title(title, fontsize=14)
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('累计净值', fontsize=12)
    plt.legend()
    plt.tight_layout()

    if save_name is None:
        save_name = f"{cfg.PLOT_PREFIX['nav_comparison']}curve"
    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 净值对比图已保存: {save_path}")


def plot_drawdown_curve(port_nav: pd.Series,
                        title: str = "策略回撤曲线",
                        save_name: str = "drawdown_curve"):
    """
    绘制策略净值回撤曲线。
    参数：
        port_nav: 策略净值序列，index为日期
        title: 图表标题
        save_name: 保存文件名（不含扩展名）
    """
    if port_nav.empty:
        logger.warning("净值序列为空，跳过回撤图绘制")
        return

    # 计算回撤
    cumulative = port_nav.values
    peak = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - peak) / peak

    plt.figure(figsize=(16, 5))
    plt.fill_between(port_nav.index, 0, drawdown, color='red', alpha=0.3, label='回撤')
    plt.plot(port_nav.index, drawdown, color='darkred', linewidth=1)
    plt.title(title, fontsize=14)
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('回撤幅度', fontsize=12)
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 回撤曲线已保存: {save_path}")


def plot_metrics_bar(metric_dict: dict,
                     title: str = "策略绩效指标",
                     save_name: str = None):
    """
    绘制绩效指标柱状图（适用于数值类指标）。
    参数：
        metric_dict: 绩效指标字典，如 {'APV': 2.5, 'AR': 0.15, ...}
        title: 图表标题
        save_name: 保存文件名（不含扩展名）
    """
    if not metric_dict:
        logger.warning("指标字典为空，跳过柱状图绘制")
        return

    # 过滤掉非数值或过大/过小的指标（如alpha/beta可能异常）
    valid_metrics = {}
    for k, v in metric_dict.items():
        if isinstance(v, (int, float)) and not np.isnan(v) and np.isfinite(v):
            # 限制显示范围，避免极端值破坏图表
            if -10 <= v <= 10:
                valid_metrics[k] = v

    if not valid_metrics:
        logger.warning("无有效指标可绘制")
        return

    plt.figure(figsize=(14, 6))
    bars = plt.bar(valid_metrics.keys(), valid_metrics.values(), color='steelblue', alpha=0.8)
    plt.axhline(0, color='black', linewidth=0.8)
    plt.title(title, fontsize=14)
    plt.ylabel('数值', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    # 在柱顶添加数值标签
    for bar, val in zip(bars, valid_metrics.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()

    if save_name is None:
        save_name = f"{cfg.PLOT_PREFIX['metrics_summary']}bar"
    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 绩效指标柱状图已保存: {save_path}")

def plot_metrics_comparison(port_metrics: dict,
                            ew_metrics: dict,
                            mv_metrics: dict,
                            bench_metrics: dict,
                            title: str = "多策略绩效对比",
                            save_name: str = None):
    """
    绘制四个策略的关键绩效指标分组柱状图。
    参数：
        port_metrics, ew_metrics, mv_metrics, bench_metrics: 四个策略的绩效指标字典
        title: 图表标题
        save_name: 保存文件名（不含扩展名），默认使用配置前缀
    """
    # 定义要展示的指标（都已包含在 calc_performance 中）
    keys_order = ['APV', 'AR', 'annual_volatility', 'SR', 'StR', 'MDD', 'CR', 'IR', 'win_rate']
    # 收集数据
    data = {'策略': [], '等权重(EW)': [], '最小方差(MV)': [], '中证800 (期初=1)': []}
    valid_keys = []
    for k in keys_order:
        # 确保四个字典中都存在且为有限数值
        if (k in port_metrics and k in ew_metrics and k in mv_metrics and k in bench_metrics
                and all(np.isfinite(m[k]) for m in (port_metrics, ew_metrics, mv_metrics, bench_metrics))):
            data['策略'].append(port_metrics[k])
            data['等权重(EW)'].append(ew_metrics[k])
            data['最小方差(MV)'].append(mv_metrics[k])
            data['中证800 (期初=1)'].append(bench_metrics[k])
            valid_keys.append(k)

    if not valid_keys:
        logger.warning("无有效指标可绘制对比图")
        return

    x = np.arange(len(valid_keys))
    width = 0.2
    colors = ['steelblue', 'green', 'purple', 'darkorange']
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (label, values) in enumerate(data.items()):
        ax.bar(x + (i - 1.5) * width, values, width, label=label, color=colors[i], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(valid_keys, rotation=0)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.legend()
    ax.set_title(title, fontsize=14)
    ax.set_ylabel('数值', fontsize=12)
    plt.tight_layout()

    if save_name is None:
        save_name = f"{cfg.PLOT_PREFIX['metrics_summary']}comparison"
    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 绩效对比图已保存: {save_path}")

def plot_weight_distribution(weights_df: pd.DataFrame,
                             top_n: int = 10,
                             freq: str = 'W',        # 改为周度，避免月度采样太少
                             save_name: str = "weight_distribution"):
    """
    绘制权重分布热力图或堆叠面积图，展示持仓集中度与变化。
    此处绘制前top_n大持仓的时序堆叠面积图，其余归为“其他”。
    参数：
        weights_df: 每日权重DataFrame，index为日期，columns为资产（含CASH）
        top_n: 展示前几大持仓（按平均权重排序）
        freq: 重采样频率，'W'为周，'M'为月，若None则不重采样
        save_name: 保存文件名（不含扩展名）
    """

    print("weights_df index type:", weights_df.index.dtype)
    print("weights_df shape:", weights_df.shape)
    print("sample dates:", weights_df.index[:5])

    if weights_df.empty:
        logger.warning("权重数据为空，跳过分布图绘制")
        return

    # 确保索引为 datetime
    if not pd.api.types.is_datetime64_any_dtype(weights_df.index):
        weights_df.index = pd.to_datetime(weights_df.index)

    # 剔除CASH列，仅看股票权重
    stock_weights = weights_df.drop(columns=['CASH'], errors='ignore')
    if stock_weights.empty:
        return

    # 计算各股票平均权重，选出top_n
    # 累计权重和
    cumulative_w = stock_weights.sum()  # 每只股票的总权重贡献
    top_stocks = cumulative_w.sort_values(ascending=False).head(top_n).index.tolist()
    # 平均权重
    # mean_w = stock_weights.mean().sort_values(ascending=False)
    # top_stocks = mean_w.head(top_n).index.tolist()
    # other_stocks = [c for c in stock_weights.columns if c not in top_stocks]

    # 构建用于绘图的数据
    # 直接使用日度数据，可重采样降低数据密度
    df_plot = stock_weights[top_stocks].copy()
    # if other_stocks:
    #     df_plot['其他'] = stock_weights[other_stocks].sum(axis=1)

    # # 可选重采样（降低绘图数据量，但是会导致没有数据）
    # if freq is not None and len(df_plot) > 100:
    #     df_plot = df_plot.resample(freq).last().dropna()

    print("df_plot head:\n", df_plot.head())
    print("df_plot max:", df_plot.max().max())

    # 绘制堆叠面积图
    plt.figure(figsize=(16, 7))
    for col in top_stocks:
        plt.plot(df_plot.index, df_plot[col], label=col, linewidth=1.5, alpha=0.8)
    plt.title(f'持仓权重分布（前{top_n}大持仓）', fontsize=14)
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('权重占比', fontsize=12)
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1), ncol=1)
    plt.tight_layout()

    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 权重分布图已保存: {save_path}")


def plot_annual_returns(port_ret: pd.Series,
                        title: str = "年度收益率对比",
                        save_name: str = "annual_returns"):
    """
    绘制策略与基准的年度收益率柱状对比图（需传入包含基准的DataFrame或分别绘制）。
    此处简化，仅绘制策略年度收益。
    """
    if port_ret.empty:
        return
    annual_ret = port_ret.resample('Y').apply(lambda x: (1 + x).prod() - 1)
    annual_ret.index = annual_ret.index.year

    plt.figure(figsize=(12, 6))
    colors = ['steelblue' if x >= 0 else 'indianred' for x in annual_ret.values]
    plt.bar(annual_ret.index.astype(str), annual_ret.values, color=colors, alpha=0.8)
    plt.axhline(0, color='black', linewidth=0.8)
    plt.title(title, fontsize=14)
    plt.xlabel('年份', fontsize=12)
    plt.ylabel('收益率', fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 年度收益图已保存: {save_path}")


def plot_rolling_sharpe(port_ret: pd.Series,
                        rf_daily: pd.Series,
                        window: int = 252,
                        bench_ret: pd.Series = None,       # 新增基准收益率
                        title: str = "滚动夏普比率",
                        save_name: str = "rolling_sharpe"):
    """
    绘制滚动夏普比率曲线。
    """
    if port_ret.empty:
        return
    common_idx = port_ret.index.intersection(rf_daily.index)
    excess = port_ret.loc[common_idx] - rf_daily.loc[common_idx]
    rolling_sr = excess.rolling(window).apply(
        lambda x: (x.mean() / x.std()) * np.sqrt(cfg.TRADING_DAYS_PER_YEAR) if x.std() > 1e-8 else np.nan
    ).dropna()

    plt.figure(figsize=(16, 5))
    plt.plot(rolling_sr.index, rolling_sr.values, color='steelblue', linewidth=1.5, label='策略滚动Sharpe')
    plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)

    # 如果提供了基准收益率，也计算并绘制基准的滚动夏普
    if bench_ret is not None and not bench_ret.empty:
        bench_excess = bench_ret.loc[common_idx] - rf_daily.loc[common_idx]
        bench_rolling_sr = bench_excess.rolling(window).apply(
            lambda x: (x.mean() / x.std()) * np.sqrt(cfg.TRADING_DAYS_PER_YEAR) if x.std() > 1e-8 else np.nan
        ).dropna()
        plt.plot(bench_rolling_sr.index, bench_rolling_sr.values,
                 color='darkorange', linewidth=1.5, linestyle='--', label='中证800 (期初=1)滚动Sharpe')
    plt.legend()
    plt.title(title, fontsize=14)
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('夏普比率', fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 滚动夏普图已保存: {save_path}")


def plot_turnover_curve(weights_df: pd.DataFrame,
                        title: str = "日度换手率",
                        save_name: str = "turnover_curve"):
    """
    绘制每日换手率曲线。
    """
    if weights_df.empty:
        return
    from backtest import compute_turnover
    turnover = compute_turnover(weights_df)

    # ------ 新增诊断打印 ------
    print(">>> 换手率统计（单边）：")
    print(turnover.describe())
    delta_per_stock = weights_df.drop(columns=['CASH'], errors='ignore').diff().abs().sum(axis=1)
    print(">>> 单日权重变动绝对值之和（不含CASH）：")
    print(delta_per_stock.describe())
    non_zero = turnover[turnover > 1e-8]
    if len(non_zero) > 0:
        print(">>> 前10个非零换手率：", non_zero.head(10))
    # --------------------------

    plt.figure(figsize=(16, 4))
    plt.plot(turnover.index, turnover.values, color='purple', linewidth=1)
    plt.title(title, fontsize=14)
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('换手率', fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(cfg.RESULT_PATH, f"{save_name}.png")
    plt.savefig(save_path)
    plt.close()
    logger.info(f"✅ 换手率曲线已保存: {save_path}")


def generate_all_plots(port_nav: pd.Series,
                       bench_nav: pd.Series,
                       port_ret: pd.Series,
                       metric_dict: dict,
                       weights_df: pd.DataFrame = None,
                       rf_daily: pd.Series = None,
                       ew_nav: pd.Series = None,
                       mv_nav: pd.Series = None,
                       ew_metrics: dict = None,
                       mv_metrics: dict = None,
                       bench_metrics: dict = None,
                       bench_ret: pd.Series = None):   # 新增基准收益率序列
    """
    一键生成所有图表。
    参数：
        port_nav: 策略净值序列
        bench_nav: 基准净值序列
        port_ret: 策略日收益率序列
        metrics: 绩效指标字典
        weights_df: 每日权重DataFrame（可选）
        rf_daily: 无风险利率序列（用于滚动夏普，可选）
    """
    logger.info("=" * 60)
    logger.info("开始生成全部结果图表")

    # 1. 净值对比图（含EW、MV）
    plot_nav_curve(port_nav, bench_nav, ew_nav=ew_nav, mv_nav=mv_nav)

    # 2. 回撤曲线
    plot_drawdown_curve(port_nav)

    # 3. 绩效对比柱状图（替换原来的 plot_metrics_bar）
    if ew_metrics and mv_metrics and bench_metrics:
        plot_metrics_comparison(metric_dict, ew_metrics, mv_metrics, bench_metrics)
    else:
        # 降级为原来单策略柱状图
        plot_metrics_bar(metric_dict)

    # 4. 年度收益图（可类比修改）
    if port_ret is not None and not port_ret.empty:
        plot_annual_returns(port_ret)

    # 5. 权重分布与换手率
    if weights_df is not None and not weights_df.empty:
        plot_weight_distribution(weights_df, top_n=10, freq='W')
        plot_turnover_curve(weights_df)

    # 6. 滚动夏普比率（加入基准对比）
    if port_ret is not None and rf_daily is not None:
        plot_rolling_sharpe(port_ret, rf_daily, bench_ret=bench_ret)  # 传入bench_ret

    logger.info("✅ 所有图表生成完成")


# ========================== 测试运行 ==========================
if __name__ == "__main__":
    # 模拟数据测试
    cfg.ensure_dirs()
    dates = pd.date_range('2020-01-01', '2022-12-31', freq='B')
    np.random.seed(42)
    ret = pd.Series(np.random.randn(len(dates)) * 0.01 + 0.0005, index=dates)
    nav = (1 + ret).cumprod()
    bench_nav = nav * (1 + np.random.randn(len(dates)) * 0.005).cumprod()
    metrics = {'APV': 1.8, 'AR': 0.15, 'SR': 0.8, 'MDD': -0.25, 'win_rate': 0.52}

    generate_all_plots(port_nav=nav, bench_nav=bench_nav, port_ret=ret, metric_dict=metrics)
    print("图表测试完成")