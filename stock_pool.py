# -*- coding: utf-8 -*-
"""
stock_pool.py
股票池筛选模块
功能：每年6/12月第二个周五下一交易日，按总市值Dsmvtll选前1000
输出：股票池时序表 + 筛选结果图
"""

import os
import pandas as pd
import config as cfg
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm
from typing import List

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def get_trading_days(df_quote: pd.DataFrame) -> List[pd.Timestamp]:
    """
    从量价数据中提取有序的交易日列表
    """
    date_col = 'date'  # 在清洗后 Dataframe 中列名已统一为中文键
    trading_days = df_quote[date_col].drop_duplicates().sort_values().tolist()
    return trading_days


def get_rebalance_dates(trading_days: List[pd.Timestamp]) -> List[pd.Timestamp]:
    """
    严格实现：每年6月、12月第二个星期五的下一交易日
    完全对齐中证800调仓规则
    输入：交易日列表（按顺序排列）
    输出：调仓日期列表（均为交易日）
    """
    trading_days = pd.to_datetime(trading_days)  # 确保为 Timestamp 类型
    rebalance_dates = []

    # 确定涉及的年份范围
    years = sorted(set(d.year for d in trading_days))
    # 根据配置的月份列表过滤
    for year in years:
        for month in cfg.SELECT_STOCK_MONTHS:
            # 筛选当年当月的所有周五 (weekday=4)
            monthly_fridays = [
                d for d in trading_days
                if d.year == year and d.month == month and d.weekday() == cfg.SELECT_STOCK_WEEKDAY
            ]
            if len(monthly_fridays) >= 2:
                # 第二个周五
                second_friday = monthly_fridays[1]
                # 下一个交易日：寻找 >= second_friday + 1 的第一个交易日
                target_day = second_friday + pd.Timedelta(days=cfg.SELECT_STOCK_OFFSET)
                # 由于可能恰逢周末或节假日，需匹配最近的有效交易日
                valid_targets = trading_days[trading_days >= target_day]
                if len(valid_targets) > 0:
                    rebalance_dates.append(valid_targets[0])

    # 去重并排序
    rebalance_dates = sorted(list(set(rebalance_dates)))
    return rebalance_dates


def build_stock_pool(df_quote: pd.DataFrame) -> pd.DataFrame:
    """
    按总市值 Dsmvtll 选前1000，剔除上市<252天新股
    参数：
        df_quote: 已清洗的量价数据，需包含 list_days 列
    返回：
        df_pool: 股票池记录，列包括 stock_code
    """
    """
        严格按中证800指数编制方案构建股票池：
        - 每年6/12月第二个周五下一交易日调仓
        - 剔除上市时间不足的股票（科创板/创业板>1年，其他>1季度，市值前100例外）
        - 过去一年日均成交金额后50%剔除
        - 过去一年日均总市值前1000入选
        - 缓冲区：新样本前800优先，老样本前1200优先保留
        - 备选名单：按总市值排序的下50只（1000*5%）
    参数：
        df_quote: 已清洗的量价数据
        上市日期
    返回：
        df_pool: 股票池记录，列包括 stock_code
    """
    print("开始构建半年调仓股票池...")

    # 获取交易日历
    trading_days = get_trading_days(df_quote)
    rebal_dates = get_rebalance_dates(trading_days)
    # 强制包含回测起始日作为第一个调仓日
    start = pd.to_datetime(cfg.START_DATE)
    if start not in rebal_dates:
        rebal_dates = sorted([start] + rebal_dates)
    print(f"  生成调仓日期数量：{len(rebal_dates)}")

    if len(rebal_dates) == 0:
        raise ValueError("未生成任何调仓日期，请检查交易日数据或配置参数")

        # ---- 读取上市日期 ----
    co_path = os.path.join(cfg.QUOTE_DATA_PATH, "TRD_Co.parquet")
    if os.path.exists(co_path):
        df_co = pd.read_parquet(co_path, columns=['Stkcd', 'Listdt'])
        df_co['Listdt'] = pd.to_datetime(df_co['Listdt'])
        df_co.rename(columns={'Stkcd': 'stock_code', 'Listdt': 'list_date'}, inplace=True)
    else:
        raise FileNotFoundError(f"公司文件不存在：{co_path}")

    pool_records = []
    backup_records = []
    prev_stocks = set()  # 上期股票池

    # 从配置中获取字段名（已清洗后的中文键）
    # date_col = 'date'
    # stock_col = 'stock_code'
    # mv_col = 'total_mv'

    for rebal_date in tqdm(rebal_dates, desc="构建股票池"):
        # ---- 1. 获取当日数据并合并上市日期 ----
        df_day = df_quote[df_quote['date'] == rebal_date].copy()
        if df_day.empty:
            continue
        df_day = df_day.merge(df_co, on='stock_code', how='left')
        df_day['list_days'] = (rebal_date - df_day['list_date']).dt.days

        # ---- 2. 剔除ST/*ST ----
        before_st = len(df_day)
        df_day = df_day[~df_day['trading_status'].isin([2, 3])]

        # ---- 3. 剔除上市时间不足的股票 ----
        # 科创板(32)、创业板(16)：需 > 252 个交易日
        cond_1 = (df_day['market_type'].isin([16, 32])) & (df_day['list_days'] < 252)
        # 其他板块：需 > 63 个交易日（除非上市以来日均总市值前100）
        cond_2 = (~df_day['market_type'].isin([16, 32])) & (df_day['list_days'] < 63)
        # 对 cond_2 中的股票，如果上市以来日均总市值排在全市场前100，可以保留
        short_listed = df_day[cond_2].index
        if len(short_listed) > 0:
            # 计算上市以来日均总市值
            stock_codes_short = df_day.loc[short_listed, 'stock_code'].unique()
            since_list = df_quote[df_quote['stock_code'].isin(stock_codes_short)].copy()
            since_list = since_list[since_list['date'] >= since_list['stock_code'].map(
                lambda c: df_co[df_co['stock_code'] == c].iloc[0]['list_date'])].groupby('stock_code')[
                'total_mv'].mean()
            top100_threshold = df_day['total_mv'].nlargest(100).iloc[-1] if len(df_day) >= 100 else 0
            cond_2_allowed = short_listed[df_day.loc[short_listed, 'stock_code'].map(since_list) >= top100_threshold]
            cond_2 = cond_2 & ~df_day.index.isin(cond_2_allowed)
        df_day = df_day[~(cond_1 | cond_2)]
        after_list = len(df_day)

        # ---- 4. 计算过去一年日均成交金额与日均总市值 ----
        data_start = df_quote['date'].min()
        start_window = rebal_date - pd.DateOffset(years=1)
        # 若窗口不足一年，则使用数据起始日（即可用全部历史）
        if start_window < data_start:
            start_window = data_start
        df_window = df_quote[(df_quote['date'] >= start_window) & (df_quote['date'] <= rebal_date)]
        avg_amount = df_window.groupby('stock_code')['trading_amount'].mean()
        avg_mv = df_window.groupby('stock_code')['total_mv'].mean()
        df_day = df_day.join(avg_amount.rename('avg_amount'), on='stock_code')
        df_day = df_day.join(avg_mv.rename('avg_mv'), on='stock_code')
        df_day = df_day.dropna(subset=['avg_amount', 'avg_mv'])
        after_avg = len(df_day)

        # ---- 5. 成交金额后50%剔除 ----
        df_day = df_day.sort_values('avg_amount', ascending=False)
        cutoff = max(1, int(len(df_day) * 0.5))
        df_day = df_day.head(cutoff)
        after_amt = len(df_day)

        # ---- 6. 按总市值排序 ----
        df_day = df_day.sort_values('avg_mv', ascending=False)
        candidates = df_day.head(cfg.SELECT_STOCK_NUM)
        candidates_before_buffer = len(df_day)

        # ---- 7. 缓冲区规则 ----
        NEW_SAMPLE_CUTOFF = int(cfg.SELECT_STOCK_NUM * 0.8)  # 800
        OLD_SAMPLE_CUTOFF = int(cfg.SELECT_STOCK_NUM * 1.2)  # 1200
        BACKUP_NUM = int(cfg.SELECT_STOCK_NUM * 0.05)  # 50

        if prev_stocks:
            old_candidates = candidates[candidates['stock_code'].isin(prev_stocks)]
            old_candidates = old_candidates[old_candidates['avg_amount'].rank(pct=True) >= 0.1]  # 成交金额前90%
            old_candidates = old_candidates.nlargest(OLD_SAMPLE_CUTOFF, 'avg_mv')

            new_candidates = candidates[~candidates['stock_code'].isin(prev_stocks)]
            new_candidates = new_candidates.nlargest(NEW_SAMPLE_CUTOFF, 'avg_mv')

            pool_stocks = pd.concat([old_candidates, new_candidates]).drop_duplicates('stock_code')
            if len(pool_stocks) < cfg.SELECT_STOCK_NUM:
                remaining = candidates[~candidates['stock_code'].isin(pool_stocks['stock_code'])]
                remaining = remaining.nlargest(cfg.SELECT_STOCK_NUM - len(pool_stocks), 'avg_mv')
                pool_stocks = pd.concat([pool_stocks, remaining])
            pool_stocks = pool_stocks.head(cfg.SELECT_STOCK_NUM)
        else:
            pool_stocks = candidates.head(cfg.SELECT_STOCK_NUM)

        # ---- 8. 备选名单（前50只候补） ----
        all_ranked = df_day.sort_values('avg_mv', ascending=False)  # 当日全部股票，按总市值降序
        remaining = all_ranked[~all_ranked['stock_code'].isin(pool_stocks['stock_code'])]
        backup_stocks = remaining.nlargest(BACKUP_NUM, 'avg_mv')

        # ---- 9. 记录 ----
        pool_stocks['rebalance_date'] = rebal_date
        backup_stocks['rebalance_date'] = rebal_date
        pool_records.append(pool_stocks[['stock_code', 'rebalance_date']])
        backup_records.append(backup_stocks[['stock_code', 'rebalance_date']])

        prev_stocks = set(pool_stocks['stock_code'])
        # print(
        #     f"调仓日 {rebal_date}: "
        #     f"筛前股票数 {len(df_quote[df_quote['date'] == rebal_date])}, "
        #     f"符合条件数 {len(df_day)}, "
        #     f"候选数 {len(candidates)}")
        # ---- 新增日志输出 ----
        tqdm.write(
            f"调仓日[{rebal_date.date()}] "
            f"筛前股票数:{before_st} -> "
            f"上市过滤后:{after_list} -> "
            f"有成交额数据:{after_avg} -> "
            f"成交额前50%:{after_amt} -> "
            f"市值候选:{candidates_before_buffer} -> "
            f"最终入选:{len(pool_stocks)}"
        )

    if not pool_records:
        raise ValueError("股票池构建失败：无有效股票记录")

    df_pool = pd.concat(pool_records, ignore_index=True)
    df_backup = pd.concat(backup_records, ignore_index=True)

    '''
    stock_pool.py 中构建的 df_pool 其 stock_code 列来自 df_quote['stock_code']，后者是 str 类型，
    但 pd.concat 或 .to_csv 时可能因 pandas 的类型推断转为整数。再次用 pd.read_csv 读取时就会变成数值，
    而 data_list[feat_idx]['stock_code'] 中的股票代码是 str。
    当 get_valid_pool 返回的 valid_stocks 集合包含如 601939（整数），而 test_data['stock_code'] 包含 '601939'（字符串），
    Python 的 in 操作会返回 False，导致 mask 中本应选中的股票被剔除，数量减少。因此在 stock_pool.py 保存前强制转换回字符串，防止后续其他模块误读
    '''
    # 强制将 df_pool 和 df_backup 的股票代码转换为字符串，防止后续其他模块误读
    df_pool['stock_code'] = df_pool['stock_code'].astype(str)
    df_backup['stock_code'] = df_backup['stock_code'].astype(str)

    # 保存
    pool_save_path = os.path.join(cfg.RESULT_PATH, "半年股票池筛选结果.csv")
    df_pool.to_csv(pool_save_path, index=False, encoding='utf-8-sig')
    backup_save_path = os.path.join(cfg.RESULT_PATH, "备选名单.csv")
    df_backup.to_csv(backup_save_path, index=False, encoding='utf-8-sig')

    # ---- 在这里直接绘图 ----
    plot_stock_pool(df_pool)  # 调用同文件中的绘图函数
    print(f"✅ 股票池已保存：{pool_save_path}")
    print("调仓日数量及示例：", df_pool['rebalance_date'].unique()[:5])
    print("每个调仓日股票数：", df_pool.groupby('rebalance_date').size().head())
    return df_pool


def plot_stock_pool(df: pd.DataFrame) -> None:
    """
    绘制股票池各调仓日股票数量时序图（理想情况恒为1000）
    """
    if df.empty:
        print("股票池为空，跳过绘图")
        return

    df = df.copy()
    df['rebalance_date'] = pd.to_datetime(df['rebalance_date'])
    cnt_series = df.groupby('rebalance_date').size()

    fig, ax = plt.subplots(figsize=(16, 6))  # 加大宽度，防止拥挤
    ax.plot(cnt_series.index, cnt_series.values, marker='o', linewidth=1.5, markersize=5)
    ax.set_title("半年股票池数量时序", fontsize=14)
    ax.set_xlabel("调仓日期", fontsize=12)
    ax.set_ylabel("股票数量（目标1000）", fontsize=12)
    ax.grid(alpha=0.3)

    # 关键：设置横轴为日期，并格式化标签
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[6, 12]))  # 每年6/12月定位
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45, ha='right')
    ax.set_xlim(cnt_series.index.min(), cnt_series.index.max())

    plt.tight_layout()
    save_path = os.path.join(cfg.RESULT_PATH, f"{cfg.PLOT_PREFIX['stock_pool']}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 股票池图表已保存：{save_path}，显示调仓次数：{len(cnt_series)}")


# ========================== 测试运行 ==========================
if __name__ == "__main__":
    # 此处测试仅用于模块独立验证，需要先加载数据
    from data_loader import load_all_data

    # 确保目录存在
    cfg.ensure_dirs()

    # 加载数据（仅加载量价数据即可）
    df_q, _, _, _ = load_all_data()

    # 构建股票池
    df_pool = build_stock_pool(df_q)
    dates = sorted(df_pool['rebalance_date'].unique())

    print(f"调仓日期列表：{dates[:5]}...")

    # 绘图
    plot_stock_pool(df_pool)