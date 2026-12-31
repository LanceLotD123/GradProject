# -*- coding: utf-8 -*-
"""
data_loader.py
数据批量加载与清洗模块
功能：批量读取量价/财务/指数/无风险利率数据 → 数据清洗 → 输出标准化数据集
严格遵循：剔除新股(252天)、ST/ST*、北交所股票；剔除停牌在DRL模块处理
依赖：config.py（不修改）
"""

import os
import numpy as np
import pandas as pd
import config as cfg

# ===================== 主加载函数 =====================
def load_quote_data():
    """
    批量读取日度量价数据（TRD_Dalyr0.xlsx ~ TRD_Dalyr11.xlsx），并进行基础清洗
    返回：清洗后的 DataFrame，包含上市天数（list_days）列
    """
    print("=" * 60)
    print("开始批量读取日度量价数据...")
    merged_file = os.path.join(cfg.QUOTE_DATA_PATH, "TRD_Dalyr.parquet")
    if not os.path.exists(merged_file):
        raise FileNotFoundError(f"未找到合并后的量价文件：{merged_file}，请先运行格式转换/检查路径。")

    df_quote = pd.read_parquet(merged_file)

    print(f"原始量价数据行数：{len(df_quote)}")

    # 字段重命名：统一使用中文键名（便于后续代码可读性）
    rename_dict = {v: k for k, v in cfg.QUOTE_FIELDS.items()}
    df_quote.rename(columns=rename_dict, inplace=True)

    # 日期列转换为 datetime 类型
    df_quote['date'] = pd.to_datetime(df_quote['date'])
    print("行情数据起始日期：", df_quote['date'].min())

    # 筛选回测区间
    start_date = pd.to_datetime(cfg.START_DATE)
    end_date = pd.to_datetime(cfg.END_DATE)
    df_quote = df_quote[(df_quote['date'] >= start_date) & (df_quote['date'] <= end_date)]

    # 数据清洗（剔除北交所、ST、计算上市天数等）
    # 1. 剔除北交所股票（market_type = 64）
    df_quote = df_quote[df_quote['market_type'].isin([1, 4, 16, 32])]  # 仅保留主板、创业板、科创板

    # # 2. 剔除当天处于 ST 或 *ST 状态的记录（交易状态 2=ST,3=*ST）
    # ★ 删除全局 ST 剔除，改为依赖 DRL 内实时判断

    # # 3. 计算每只股票的上市天数（基于数据中首次出现的日期）
    # # 注意：公司文件 (TRD_Co.parquet) 已经包含每一只股票的准确上市日期，后续在股票池构建时会利用该日期进行严格的上市时间筛选，数据加载阶段不需要也不应该重复计算。

    # # 4. 剔除上市不足252个交易日的新股
    # # 注意：不再基于list_days直接剔除，上市时间筛选已在stock_pool中处理

    # # 5. 删除辅助列 list_date（后续不再需要）
    # df_quote.drop(columns=['list_date'], inplace=True)

    # 增加交易状态完整性检查
    if 'trading_status' not in df_quote.columns:
        print("警告：量价数据缺少 'trading_status' 列，将使用正常交易状态填充")
        df_quote['trading_status'] = 1  # 假设所有记录都为正常交易

    # 6剔除成交量或成交金额为空的记录（视为无交易）
    df_quote = df_quote.dropna(subset=['trading_volume', 'trading_amount'])
    df_quote = df_quote[(df_quote['trading_volume'] > 0) & (df_quote['trading_amount'] > 0)]

    # 按股票代码和日期排序，便于后续时间序列操作
    df_quote.sort_values(['stock_code', 'date'], inplace=True, ignore_index=True)

    # # 在 df_quote 中添加对数收益列
    # df_quote['log_return'] = np.log(1 + df_quote['return_with_div'])

    print(f"清洗后量价数据行数：{len(df_quote)}")
    print(f"股票数量：{df_quote['stock_code'].nunique()}")
    print("✅ 量价数据加载清洗完成！")
    print("=" * 60)
    return df_quote


def load_fundamental_data():
    """
    批量读取财务基本面数据（FI_T1.xlsx ~ FI_T11.xlsx），合并为一张大表
    保留合并报表（Typrep = 'A'），按维度重命名特征列
    返回：合并后的财务数据 DataFrame
    """
    print("=" * 60)
    print("开始批量读取财务基本面数据...")
    merged_file = os.path.join(cfg.FUNDAMENTAL_DATA_PATH, "FI_T.parquet")
    if not os.path.exists(merged_file):
        raise FileNotFoundError(f"未找到合并后的财务文件：{merged_file}，请先运行格式转换/检查路径。")

    df_fund = pd.read_parquet(merged_file)

    # ===== 新增：字段重命名 =====
    # 将原始英文列名替换为 config 中定义的中文键名，后续所有模块统一使用中文名
    rename_dict = {v: k for k, v in cfg.FUND_FIELDS.items() if v in df_fund.columns}
    df_fund.rename(columns=rename_dict, inplace=True)
    # =========================

    # 仅保留合并报表（Typrep = 'A'）
    if 'report_type' in df_fund.columns:
        df_fund = df_fund[df_fund['report_type'] == 'A']

    # 将报表截止日期转换为 datetime
    if 'statement_date' in df_fund.columns:
        df_fund['statement_date'] = pd.to_datetime(df_fund['statement_date'])

    # 删除全为空值的列（可能存在某些维度无有效数据）
    df_fund.dropna(axis=1, how='all', inplace=True)

    print(f"财务数据清洗后样本数：{len(df_fund)}，列数：{len(df_fund.columns)}，特征数：{len(df_fund.columns) - len(cfg.FUND_FIELDS)}")
    print("✅ 财务数据加载完成！")
    print("=" * 60)
    return df_fund


def load_csi800_data():
    """
    加载中证800指数行情数据（000906perf.xlsx）
    返回：处理后的 DataFrame，包含日期和收盘价等
    """
    print("=" * 60)
    print("开始加载中证800指数数据...")

    parquet_dir = os.path.join(cfg.QUOTE_DATA_PATH, 'parquet')
    pq_file = os.path.join(parquet_dir, cfg.CSI800_FILE.replace('.xlsx', '.parquet'))
    xl_file = os.path.join(cfg.QUOTE_DATA_PATH, cfg.CSI800_FILE)

    if os.path.exists(pq_file):
        df = pd.read_parquet(pq_file)
    elif os.path.exists(xl_file):
        df = pd.read_excel(xl_file, dtype={'Index Code': str})
    else:
        raise FileNotFoundError(f"中证800指数文件不存在：{xl_file}")

    # 字段重命名
    rename_dict = {v: k for k, v in cfg.CSI800_FIELDS.items()}
    df.rename(columns=rename_dict, inplace=True)

    # 日期转换
    # 关键修正：原数据日期列是 YYYYMMDD 整数格式，必须指定 format
    df['date'] = pd.to_datetime(df['date'].astype(str), format='%Y%m%d', errors='coerce')

    # 筛选回测区间
    start_date = pd.to_datetime(cfg.START_DATE)
    end_date = pd.to_datetime(cfg.END_DATE)
    df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]

    # 仅保留需要的列（日期、收盘价）
    cols = ['date', 'close']
    df = df[cols].copy()
    df.sort_values('date', inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"中证800指数数据加载完成，交易日数：{len(df)}")
    print("✅ 中证800指数数据加载完成！")
    print("=" * 60)
    return df


def load_risk_free_data():
    """
    加载无风险利率数据（TRD_Nrrate.xlsx）
    返回：DataFrame，包含日期和日度化无风险利率
    """
    print("=" * 60)
    print("开始加载无风险利率数据...")

    parquet_dir = os.path.join(cfg.QUOTE_DATA_PATH, 'parquet')
    pq_file = os.path.join(parquet_dir, cfg.RISK_FREE_FILE.replace('.xlsx', '.parquet'))
    xl_file = os.path.join(cfg.QUOTE_DATA_PATH, cfg.RISK_FREE_FILE)

    if os.path.exists(pq_file):
        df = pd.read_parquet(pq_file)
    elif os.path.exists(xl_file):
        df = pd.read_excel(xl_file)
    else:
        raise FileNotFoundError(f"无风险利率文件不存在：{xl_file}")

    # 字段重命名
    rename_dict = {v: k for k, v in cfg.RISK_FREE_FIELDS.items()}
    df.rename(columns=rename_dict, inplace=True)

    # 日期转换
    df['date'] = pd.to_datetime(df['date'])

    # 筛选回测区间
    start_date = pd.to_datetime(cfg.START_DATE)
    end_date = pd.to_datetime(cfg.END_DATE)
    df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]

    # 日度无风险利率从百分数转换为小数（若数据本身已是小数则跳过）
    if df['daily_rf_rate'].max() > 1:
        df['daily_rf_rate'] = df['daily_rf_rate'] / 100

    df.sort_values('date', inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"无风险利率数据加载完成，交易日数：{len(df)}")
    print("✅ 无风险利率数据加载完成！")
    print("=" * 60)
    return df


def load_all_data():
    """
    加载全部数据并清洗，返回标准化数据集
    若缓存文件存在且 use_cache=True，则直接读取，否则清洗后保存缓存。
    Returns:
        df_quote (DataFrame): 日度量价数据，已合并
        df_fund (DataFrame): 财务基本面数据，已合并
        df_csi800 (DataFrame): 中证800指数收盘价
        df_rf (DataFrame): 日度无风险利率
        注意：不包括公司文件，股票池构建模块直接调用
    """

    # 无缓存，执行完整加载清洗
    print("\n" + "=" * 80)
    print(" " * 25 + "开始批量加载与清洗数据")
    print("=" * 80)

    # 1. 量价数据
    df_quote = load_quote_data()

    # 2. 财务数据
    df_fund = load_fundamental_data()

    # 3. 中证800指数
    df_csi800 = load_csi800_data()

    # 4. 无风险利率
    df_rfr = load_risk_free_data()

    print("\n" + "=" * 80)
    print(" " * 30 + "全部数据加载清洗完成！")
    print("=" * 80)

    return df_quote, df_fund, df_csi800, df_rfr


# ========================== 测试运行 ==========================
if __name__ == "__main__":
    # 确保输出目录存在
    cfg.ensure_dirs()
    # 执行数据加载
    df_q, df_f, df_idx, df_rf = load_all_data()
    # 简要预览
    print("\n量价数据预览：")
    print(df_q.head())
    print("\n财务数据预览：")
    print(df_f.head())
    print("\n中证800预览：")
    print(df_idx.head())
    print("\n无风险利率预览：")
    print(df_rf.head())