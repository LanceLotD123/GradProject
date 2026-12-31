# -*- coding: utf-8 -*-
"""
fundamental_processor.py
财务数据处理 + 随机森林特征选择模块
功能：行业中位数填充 → 1%缩尾 → Z-score标准化 → 计算下一季度复利收益率（标签）
      → 做随机森林/弹性网络特征选择，保留重要性足够强的特征
严格基于 config.py 参数
"""

import os
import pandas as pd
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold   # 或者用 RepeatedKFold
from scipy.stats.mstats import winsorize
from tqdm import tqdm
from typing import Optional
import config as cfg
import matplotlib.pyplot as plt
import warnings
import time
import logging
import json

warnings.filterwarnings('ignore')

logger = logging.getLogger("FundamentalProcessor")
logger.setLevel(logging.INFO)
if not logger.handlers:

    # 文件处理器：记录 INFO 及以上级别，保存完整日志
    log_file = os.path.join(cfg.LOG_PATH, "fundamental_processor.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    logger.propagate = False  # 阻止传播到根日志器

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 基础列名（中文，与 DataFrame 列名一致）
BASE_COLS = list(cfg.FUND_FIELDS.keys())

def get_numeric_feature_columns(df: pd.DataFrame) -> list:
    """返回 DataFrame 中的数值型特征列（排除基础列和标签列）"""
    exclude = set(BASE_COLS) | {cfg.LABEL_COL}
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

# def fill_industry_median(df_fund: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
#     """
#     按行业（Indcd）对每个财务特征列进行行业中位数填充缺失值
#     参数：
#         df_fund: 原始财务数据DataFrame（已合并、字段已重命名）
#     返回：
#         填充后的DataFrame
#     """
#     print("开始行业中位数填充缺失值...")
#     df = df_fund.copy()

#     # 确定行业代码列名（清洗后为中文键）
#     industry_col = 'industry_code_new'

#     # # 获取所有特征列（排除基础字段）
#     # base_cols = list(cfg.FUND_FIELDS.values())  # 中文键
#     # # 筛选出数值类型的特征列（排除非数值列，如字符串标签）
#     # all_feature_cols = [c for c in df.columns if c not in base_cols]
#     # numeric_feature_cols = [c for c in all_feature_cols if pd.api.types.is_numeric_dtype(df[c])]
#     #
#     print(f"  待填充原始特征数：{len(feature_cols)}")

#     def process_one_column(col):
#         series = df.groupby(industry_col)[col].transform(lambda x: x.fillna(x.median()))
#         # 若某行业全为NaN，则用全局中位数填充
#         if series.isna().any():
#             global_median = df[col].median()
#             series = series.fillna(global_median)
#         return col, series

#     start_time = time.time()
#     # 并行处理（n_jobs=-1 使用所有核）
#     results = Parallel(n_jobs=cfg.NUM_WORKERS, backend='loky')(
#         delayed(process_one_column)(col) for col in tqdm(feature_cols, desc="行业中位数填充")
#     )
#     for col, series in results:
#         df[col] = series

#     # ---------- 新增：检查并处理残留 NaN ----------
#     for col in feature_cols:
#         if df[col].isna().any():
#             nan_count = df[col].isna().sum()
#             msg = f"列 {col} 填充后仍有 {nan_count} 个 NaN，用 0 填充"
#             print(msg)
#             logger.info(msg)
#             df[col] = df[col].fillna(0)

#     elapsed = time.time() - start_time
#     msg1 = f"✅ 缺失值（行业中位数）填充完成，耗时 {elapsed:.1f}s"
#     print(msg1)
#     logger.info(msg1)
#     return df

# def winsorize_zscore(df_fund: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
#     """
#     1%分位数缩尾（Winsorize） + 按行业Z-score标准化
#     参数：
#         df_fund: 已填充缺失值的财务DataFrame
#     返回：
#         缩尾且标准化后的DataFrame
#     """
#     print("开始1%缩尾处理及按行业Z-score标准化...")
#     df = df_fund.copy()

#     industry_col = 'industry_code_new'
#     msge = f"  待处理原始特征数：{len(feature_cols)}"
#     logger.info(msge)
#     print(msge)
#     # base_cols = list(cfg.FUND_FIELDS.values())
#     # all_feature_cols = [c for c in df.columns if c not in base_cols]
#     # numeric_feature_cols = [c for c in all_feature_cols if pd.api.types.is_numeric_dtype(df[c])]
#     # 确定缩尾界限
#     limits = (cfg.OUTLIER_QUANTILE, cfg.OUTLIER_QUANTILE)

#     def process_one_column(col):
#         # 缩尾，并转为普通 ndarray 避免 masked array 与 pandas 运算冲突
#         col_data = winsorize(df[col].astype(float), limits=limits)
#         col_data = np.array(col_data)
#         # 按行业标准化
#         grouped = df.groupby(industry_col)[col]
#         mean = grouped.transform('mean')
#         std = grouped.transform('std')
#         # 当 std == 0 时，整组标准化后为 0
#         col_data = np.where(std == 0, 0, (col_data - mean) / std)
#         return col, col_data

#     start_time = time.time()
#     results = Parallel(n_jobs=cfg.NUM_WORKERS, backend='loky')(
#         delayed(process_one_column)(col) for col in tqdm(feature_cols, desc="缩尾+标准化")
#     )
#     for col, series in results:
#         df[col] = series
#     elapsed = time.time() - start_time
#     msg2 = f"✅ 缩尾与标准化完成，耗时 {elapsed:.1f}s"
#     logger.info(msg2)
#     print(msg2)

#     return df

def preprocess_rolling(df_fund: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    按年滚动预处理：行业中位数填充 → 1%缩尾 → 行业Z-score。
    第 y 年的所有统计量（中位数/均值/标准差/分位数）只取自 y 年之前的历史，
    不使用任何未来信息。

    首年（2010）无历史，退化为用当年自身统计量；该年样本不进入测试期，对结果无实质影响。
    """
    print("开始按年滚动预处理（填充 → 缩尾 → 标准化）...")
    df = df_fund.copy()
    df['statement_date'] = pd.to_datetime(df['statement_date'])
    df['year'] = df['statement_date'].dt.year
    industry_col = 'industry_code_new'

    # 只处理真实存在的列，防止 KeyError
    feature_cols = [c for c in feature_cols if c in df.columns]
    years = sorted(df['year'].unique())

    result_parts = []
    for y in tqdm(years, desc="滚动预处理", unit="年"):
        df_y = df[df['year'] == y].copy()
        hist = df[df['year'] < y]
        if hist.empty:                      # 首年无历史，退化为当年自身
            hist = df_y

        ind_codes = df_y[industry_col].values

        # ---- 一次性对全部特征列分组聚合（替代逐列循环）----
        grp = hist.groupby(industry_col)[feature_cols]
        ind_med  = grp.median()
        ind_mean = grp.mean()
        ind_std  = grp.std()

        glob_med = hist[feature_cols].median()
        lo = hist[feature_cols].quantile(cfg.OUTLIER_QUANTILE).values
        hi = hist[feature_cols].quantile(1 - cfg.OUTLIER_QUANTILE).values
        lo = np.where(np.isnan(lo), -np.inf, lo)
        hi = np.where(np.isnan(hi),  np.inf, hi)

        # ---- 1. 行业中位数填充 ----
        X = df_y[feature_cols].to_numpy(dtype=float)
        fill_mat = ind_med.reindex(ind_codes).to_numpy(dtype=float)
        fill_mat = np.where(np.isnan(fill_mat), glob_med.values, fill_mat)
        X = np.where(np.isnan(X), fill_mat, X)
        X = np.where(np.isnan(X), 0.0, X)

        # ---- 2. 1% 缩尾（边界来自 hist）----
        X = np.clip(X, lo, hi)

        # ---- 3. 行业 Z-score（均值/标准差来自 hist）----
        mean_mat = ind_mean.reindex(ind_codes).to_numpy(dtype=float)
        std_mat  = ind_std.reindex(ind_codes).to_numpy(dtype=float)
        std_mat  = np.where((std_mat == 0) | np.isnan(std_mat), np.nan, std_mat)
        X = (X - mean_mat) / std_mat
        X = np.where(np.isnan(X), 0.0, X)

        df_y[feature_cols] = X
        result_parts.append(df_y)

    df_out = pd.concat(result_parts, ignore_index=True)
    df_out.drop(columns=['year'], inplace=True, errors='ignore')
    print(f"✅ 滚动预处理完成，共 {len(years)} 个年度、{len(feature_cols)} 个特征")
    return df_out

def calc_next_quarter_return(df_quote: pd.DataFrame, df_fund: pd.DataFrame) -> pd.DataFrame:
    """
    计算下一季度复利收益率作为标签
    方法：利用日度收益率数据，计算每个股票在财报季度之后的下一个季度的累计复利收益
    参数：
        df_quote: 日度量价数据，必须包含 return_with_div 列
        df_fund: 财务数据，包含 statement_date 列
    返回：
        添加了标签列（LABEL_COL）的财务DataFrame
    """
    print("开始计算下一季度复利收益率标签...")

    # 复制并准备数据
    df_q = df_quote[['stock_code', 'date', 'return_with_div']].copy()
    df_q['date'] = pd.to_datetime(df_q['date'])
    df_q['quarter'] = df_q['date'].dt.to_period('Q')

    # 计算每个股票每个季度的累计复利收益率
    # 公式：季度收益率 = ∏(1+日收益率) - 1
    quarter_ret = df_q.groupby(['stock_code', 'quarter'])['return_with_div'].apply(
        lambda x: (1 + x).prod() - 1
    ).reset_index()
    quarter_ret.rename(columns={'return_with_div': 'quarter_return'}, inplace=True)

    # 在函数中，计算完 quarter_ret 后，添加检查点①
    # 检查季度收益率表中是否包含2014Q2的数据
    print("检查点①：quarter_ret 表中 2014Q2 的记录数：", quarter_ret[quarter_ret['quarter'] == '2014Q2'].shape[0])
    print("2014Q2 的部分数据预览：")
    print(quarter_ret[quarter_ret['quarter'] == '2014Q2'].head())

    # 准备财务数据
    df_f = df_fund.copy()
    df_f['statement_date'] = pd.to_datetime(df_f['statement_date'])
    df_f['quarter'] = df_f['statement_date'].dt.to_period('Q')

    # 财务数据的“下下个季度”
    df_f['next_quarter'] = df_f['quarter'] + 3 #有些公司年报会拖到次年 4 月底才披露

    # 在合并（merge）操作之前，添加检查点②
    # 查看即将参与合并的财务数据子集
    print("检查点②：财务数据中 2014Q1 的样本数：", df_f[df_f['statement_date'] == '2014-03-31'].shape[0])

    # 合并：将下下个季度的收益率关联到当前财务记录
    df_f = df_f.merge(
        quarter_ret,
        left_on=['stock_code', 'next_quarter'],
        right_on=['stock_code', 'quarter'],
        how='left',
        suffixes=('', '_ret')
    )

    # 重命名标签列
    df_f.rename(columns={'quarter_return': cfg.LABEL_COL}, inplace=True)

    # 在合并（merge）操作之后，计算标签NaN数量之前，添加检查点③
    # 查看合并后，数据的情况
    print("检查点③：合并后，2014Q1 的样本数：", df_f[df_f['statement_date'] == '2014-03-31'].shape[0])
    print("合并后，2014Q1 标签为 NaN 的样本数：",
          df_f[(df_f['statement_date'] == '2014-03-31') & (df_f[cfg.LABEL_COL].isna())].shape[0])

    # 寻找2024Q1
    print("2014Q1 标签NaN数量：", df_f[df_f['statement_date'] == '2014-03-31'][cfg.LABEL_COL].isna().sum())
    total_2014q1 = len(df_f[df_f['statement_date'] == '2014-03-31'])
    print(
        f"2014Q1 总记录数：{total_2014q1}，其中标签NaN数量：{df_f[df_f['statement_date'] == '2014-03-31'][cfg.LABEL_COL].isna().sum()}")

    # 删除无法计算标签的记录（未来无交易数据）
    initial_len = len(df_f)
    df_f = df_f.dropna(subset=[cfg.LABEL_COL])

    msg3 = f"  有效标签样本数：{len(df_f)} （原始{initial_len}，剔除{initial_len - len(df_f)}条无未来收益数据）"
    logger.info(msg3)
    print(msg3)

    # 删除辅助列，注意包含可能由merge产生的多余列
    drop_cols = ['quarter', 'next_quarter', 'quarter_ret', 'stock_code_ret']
    df_f.drop(columns=[c for c in drop_cols if c in df_f.columns], inplace=True, errors='ignore')

    print("✅ 下一季度收益率标签计算完成")
    return df_f

def rf_feature_selection(df_fund: pd.DataFrame, cache_path: Optional[str] = None) -> list:
    """
    分特征选择：支持 RFECV 和 ElasticNet 两种方法
    标签：下一季度复利收益率（LABEL_COL）
    保留特征重要性 > RF_FEATURE_IMPORTANCE_THRESHOLD 的指标(待定)
    参数：
        df_fund: 包含标签列的财务DataFrame
    返回：
        选中的特征列表（list of str）
    """
    # 缓存加载
    if cache_path is not None and os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            selected_features = json.load(f)
        msg = f"✅ 从缓存加载特征列表：{cache_path}，共 {len(selected_features)} 个特征"
        logger.info(msg)
        print(msg)
        print("  提示：特征重要性表及图表已保存在结果文件夹，如需重新生成请删除缓存文件。")
        return selected_features

    print("=" * 60)
    print(f"开始特征选择（方法：{cfg.FEATURE_SELECTION_METHOD}）")

    # 获取数值特征列
    feature_cols = get_numeric_feature_columns(df_fund)
    msg = f"原始特征总数：{len(feature_cols)}"
    logger.info(msg)
    print(msg)

    # 在 rf_feature_selection 函数中，准备 X, y 之前插入以下代码
    print("🔍 开始调试NaN问题...")

    # 1. 检查 y 中是否有 NaN
    if df_fund[cfg.LABEL_COL].isna().any():
        print(f"⚠️ 标签列存在 NaN，行数：{df_fund[cfg.LABEL_COL].isna().sum()}")
    else:
        print("✅ 标签列无 NaN")

    # 2. 检查 X 中是否有 NaN
    nan_counts = df_fund[feature_cols].isna().sum()
    nan_cols = nan_counts[nan_counts > 0]

    if len(nan_cols) > 0:
        print(f"❌ 发现 {len(nan_cols)} 个特征列仍有 NaN，详情：")
        print(nan_cols)

        # 进一步定位：查看有NaN的行，及其行业归属
        # 找出存在NaN的行
        rows_with_nan = df_fund[df_fund[nan_cols.index].isna().any(axis=1)]
        print(f"\n存在NaN的样本数：{len(rows_with_nan)}")

        if not rows_with_nan.empty:
            # 显示这些样本的股票代码、日期、行业和第一个有NaN的特征
            first_nan_col = nan_cols.index[0]
            problematic = rows_with_nan[['stock_code', 'statement_date', 'industry_code', first_nan_col]].head()
            print(f"\n问题样本示例（以 {first_nan_col} 列为例）：")
            print(problematic)

        # 3. 清理残留NaN（强制安全措施）
        # 在任何 X = df_fund[feature_cols].values 之前，强制填充一次
        df_fund[feature_cols] = df_fund[feature_cols].fillna(0)
        print("🛠️ 已执行强制填充，所有残留 NaN 已被替换为 0。")
    else:
        print("✅ 特征矩阵 X 无 NaN")

    # ---- 新增：预筛选（基于方差）----
        # ---- 预筛选 ----
        print("🔍 开始进行特征预筛选...")
        if cfg.PRE_SCREENING:
            from sklearn.feature_selection import VarianceThreshold
            X_temp = df_fund[feature_cols].fillna(0)
            y_temp = df_fund[cfg.LABEL_COL].fillna(0)

            # 1. 方差阈值
            selector_var = VarianceThreshold(threshold=cfg.PRE_SCREENING_VARIANCE_THRESHOLD)
            selector_var.fit(X_temp)
            mask = selector_var.get_support()
            X_temp = X_temp.loc[:, mask]
            feature_cols_var = [f for f, m in zip(feature_cols, mask) if m]
            print(f"方差筛选后特征数：{len(feature_cols_var)}")

            # 2. Spearman 相关系数筛选（利用 pandas 内置方法，速度快）
            # 计算每个特征与标签的 Spearman 秩相关系数绝对值
            spearman_corr = X_temp.corrwith(y_temp, method='spearman').abs()
            high_corr_mask = spearman_corr >= cfg.PRE_SCREENING_CORR_THRESHOLD
            kept_features = [f for f, m in zip(feature_cols_var, high_corr_mask) if m]
            print(f"Spearman 相关系数筛选(>{cfg.PRE_SCREENING_CORR_THRESHOLD})后特征数：{len(kept_features)}")

            feature_cols = kept_features
            print(f"最终预筛选保留特征数：{len(feature_cols)}")

    # 准备训练数据
    X = df_fund[feature_cols].values
    y = df_fund[cfg.LABEL_COL].values

    # 剔除含有NaN的行（理论上已经处理过，但确保安全）
    valid_mask = ~np.isnan(y)
    X = X[valid_mask]
    y = y[valid_mask]
    print(f"有效样本数：{len(y)}")

    start_time = time.time()

    if cfg.FEATURE_SELECTION_METHOD == 'ENET':
        # ========== 弹性网络 ==========

        print("使用弹性网络（ElasticNetCV）进行特征选择...")
        enet = ElasticNetCV(cv=5,
                            random_state=cfg.SEED,
                            l1_ratio=[.90, .95, .99, 1],
                            alphas=np.logspace(-4, 4, 1000),  # 更宽的 alpha 范围，增加惩罚
                            verbose=2,              # 显示交叉验证进度)
                            n_jobs=cfg.NUM_WORKERS,  # 添加这一行，利用多核加速
                            eps=1e-4
                            )
        enet.fit(X, y)
        selected_features = [feature_cols[i] for i in range(len(feature_cols)) if enet.coef_[i] != 0]
        # 获取所有特征的重要性（系数绝对值）
        all_importances = np.abs(enet.coef_)  # <-- 修改点：直接赋值给 all_importances
        elapsed = time.time() - start_time
        msg = f"弹性网络完成，耗时 {elapsed:.2f}s，保留特征总数：{len(selected_features)}"
        logger.info(msg)
        print(msg)

    elif cfg.FEATURE_SELECTION_METHOD == 'RFECV':
        # ========== RFECV ==========
        print("使用 RFECV（递归特征消除交叉验证）进行特征选择...")
        # 注意：RFECV 内部会多次训练模型，耗时较长，但没有内置进度条
        estimator = RandomForestRegressor(**cfg.RF_PARAMS)
        # 在创建 estimator 之后，创建 rfecv 之前，定义 cv_split：
        cv_split = KFold(n_splits=cfg.RF_CV, shuffle=True, random_state=cfg.SEED)  # 5折交叉验证
        rfecv = RFECV(estimator=estimator,
                      step=cfg.RFECV_STEP,
                      cv=cv_split,
                      scoring='neg_mean_squared_error',
                      min_features_to_select=cfg.RF_MIN_FEATURES,  # 强制至少保留 RF_MIN_FEATURES 个特征
                      n_jobs=cfg.NUM_WORKERS,
                      verbose=2                # 详细输出每次特征消除的进度
                      )
        rfecv.fit(X, y)

        selected_features = [feature_cols[i] for i in range(len(feature_cols)) if rfecv.support_[i]]

        # 清洗特征名
        selected_features = [str(f).strip() for f in selected_features]
        feature_cols = [str(c).strip() for c in feature_cols]

        # 获取最终模型的特征重要性
        all_importances = rfecv.estimator_.feature_importances_   # <-- 修改点：直接赋值给 all_importances
        elapsed = time.time() - start_time
        msg1 = f"RFECV 完成，耗时 {elapsed:.2f}s，选择特征数：{len(selected_features)}"
        msg2 = f"交叉验证最佳特征数量：{rfecv.n_features_}"
        logger.info(msg1 + "\n" + msg2)
        print(msg1 + "\n" + msg2)

        # 绘制 RFECV 的 CV 分数曲线，帮助决策 min_features_to_select
        try:
            # 注意：cv_results_ 可能不是按特征数排序的，需要重新组织
            df_cv = pd.DataFrame({
                'n_features': rfecv.cv_results_['n_features'],
                'mean_score': rfecv.cv_results_['mean_test_score'],
                'std_score': rfecv.cv_results_['std_test_score']
            }).sort_values('n_features', ascending=False)
            plt.figure(figsize=(10, 5))
            plt.errorbar(df_cv['n_features'], df_cv['mean_score'], yerr=df_cv['std_score'], fmt='-o')
            plt.xlabel('Number of features selected')
            plt.ylabel('Cross validation score (negative MSE)')
            plt.title('RFECV Score vs Number of Features')
            plt.grid(True)
            plt.tight_layout()
            cv_plot_path = os.path.join(cfg.RESULT_PATH, f"{cfg.PLOT_PREFIX['feature_importance']}rfecv_score.png")
            plt.savefig(cv_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ RFECV 性能曲线已保存：{cv_plot_path}")
        except Exception as e:
            print(f"无法绘制 RFECV 曲线: {e}")

    elif cfg.FEATURE_SELECTION_METHOD == 'importance':
        print("使用特征重要性排序法进行特征选择…")

        # 训练一个小型随机森林（参数可用你现有RF_PARAMS，但可稍微增强）
        rf = RandomForestRegressor(**cfg.RF_PARAMS)
        rf.fit(X, y)
        importances = rf.feature_importances_
        all_importances = importances

        # 按重要性降序排列
        sorted_idx = np.argsort(importances)[::-1]
        sorted_features = np.array(feature_cols)[sorted_idx]
        sorted_importances = importances[sorted_idx]

        # 方法1：累积重要性阈值

        if cfg.IMPORTANCE_SELECT_STRATEGY == 'threshold':
            cum_imp = np.cumsum(sorted_importances)
            n_select = np.searchsorted(cum_imp, cfg.IMPORTANCE_CUM_THRESHOLD) + 1
            print(f"基于累积重要性 {cfg.IMPORTANCE_CUM_THRESHOLD}，保留 {n_select} 个特征")
        elif cfg.IMPORTANCE_SELECT_STRATEGY == 'elbow_log': # 'elbow_log'
            # # 方法2：对数拐点：将重要性转成对数，使分布更平滑，然后寻找差分极大点
            # log_imp = np.log(sorted_importances + 1e-12)  # 避免log(0)
            # diffs = np.diff(log_imp)  # 相邻对数重要性之差（负值）
            # # 拐点：负值突然变得更负（即重要性加速下降）
            # # 取拐点位置 = 第一个差分值比前一个差分大幅下降的位置
            # # 简单做法：找负值最大的位置（即下降最快处）
            # # 找到第一个大幅下降的位置
            # elbow = np.argmax(diffs) + 2  # +2 因为 diffs 长度少1，且我们要保留elbow个特征（要保留到拐点那个特征）
            # n_select = max(elbow, cfg.IMPORTANCE_MIN_FEATURES)
            # print(f"对数拐点法自动确定的特征数：{elbow}，最终保留 {n_select} 个（下限 {cfg.IMPORTANCE_MIN_FEATURES}）")

            # 对数拐点法：几何肘部检测（点到首尾连线距离最大）
            log_imp = np.log(sorted_importances + 1e-12)  # 防 log(0)
            n = len(log_imp)
            # 归一化到 [0,1]，让数值只影响形状，不影响绝对值
            min_log = log_imp[-1]
            max_log = log_imp[0]
            if max_log - min_log < 1e-10:
                # 所有特征重要性几乎相同，保留全部
                n_select = n
            else:
                norm_log = (log_imp - min_log) / (max_log - min_log)
                x = np.arange(n)
                # 首尾点
                p1 = np.array([0, norm_log[0]])
                p2 = np.array([n - 1, norm_log[n - 1]])
                line_vec = p2 - p1
                line_len = np.linalg.norm(line_vec)
                distances = np.zeros(n)
                for i in range(n):
                    pt = np.array([i, norm_log[i]])
                    # 点到直线距离公式 |(p - p1) × line_vec| / |line_vec|
                    distances[i] = np.linalg.norm(np.cross(pt - p1, line_vec)) / line_len
                elbow_idx = np.argmax(distances)  # 距离最大点
                n_select = max(elbow_idx + 1, cfg.IMPORTANCE_MIN_FEATURES)
                n_select = min(n_select, n)  # 不能超过总数
                print(f"几何对数拐点索引：{elbow_idx}，对应特征数 {elbow_idx + 1}")

        selected_features = sorted_features[:n_select].tolist()
        print(f"最终选中特征数: {len(selected_features)}")

    else:
        raise ValueError(f"未知的特征选择方法: {cfg.FEATURE_SELECTION_METHOD}")

    # 记录所有特征重要性（用于保存 CSV）
    # 使用所有特征名称
    all_feature_names = np.array(feature_cols)

    # 创建包含所有特征重要性的 DataFrame
    importance_records = []
    for feat, imp in zip(all_feature_names, all_importances):
        # 根据特征名前缀确定维度
        if feat.startswith('F') and len(feat) >= 3:
            prefix = feat[:3]
            dim_name = cfg.FUND_CODE_PREFIX_MAP.get(prefix, prefix)
        else:
            dim_name = '其他'
        importance_records.append({'维度': dim_name,
                                   '特征': feat,
                                   '重要性': imp,
                                   '是否选中': feat in selected_features
        })

    print("✅ 最终选中的特征数量:", len(selected_features))
    matched = sum(1 for f in feature_cols if f in selected_features)
    print("✅ 在 feature_cols 中匹配到的数量:", matched)
    for f in selected_features:
        if f not in feature_cols:
            print("未匹配:", repr(f))
    # 保存特征重要性表
    df_imp = pd.DataFrame(importance_records).sort_values('重要性', ascending=False)

    imp_path = os.path.join(cfg.RESULT_PATH, "财务特征重要性.csv")
    df_imp.to_csv(imp_path, index=False, encoding='utf-8-sig')
    print(f"✅ 特征重要性表已保存：{imp_path}（基于{len(selected_features)}个特征绘图）")

    # 绘制特征重要性分布图（前50个）
    plot_feature_importance(df_imp, selected_only=True)

    # 缓存保存
    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(selected_features, f, ensure_ascii=False, indent=2)
        print(f"✅ 特征列表已缓存至：{cache_path}")

    return selected_features


def plot_feature_importance(df_imp: pd.DataFrame,
                            top_n: int = 50,
                            selected_only: bool = False
                            ) -> None:
    """
    绘制特征重要性水平条形图，按维度着色并显示维度图例。
    参数：
        df_imp: 包含 '维度', '特征', '重要性' 列的 DataFrame
        top_n: 显示前 top_n 个特征
    """
    method_name = "随机森林" if cfg.FEATURE_SELECTION_METHOD == 'RFECV' or 'importance' else "弹性网络"
    # 根据是否只绘制选中特征确定数据与标题
    if selected_only and '是否选中' in df_imp.columns:
        data = df_imp[df_imp['是否选中']].copy()
        feat_count = len(data)
        title = f"{method_name}选中特征重要性（{feat_count}个）"
    else:
        data = df_imp.head(top_n).copy()
        title = f"{method_name}特征重要性（Top {min(top_n, len(data))}）"

    # 按重要性升序排列（便于水平条形图从高到低显示）
    data = data.sort_values('重要性', ascending=True)

    # 获取唯一的维度列表，并为每个维度分配一个颜色
    unique_dims = data['维度'].unique()
    # 使用 colormap 生成颜色
    cmap = plt.get_cmap('tab20')
    colors = cmap(np.linspace(0, 1, len(unique_dims)))
    dim_color_map = {dim: colors[i] for i, dim in enumerate(unique_dims)}

    plt.figure(figsize=(12, 8))
    plt.barh(data['特征'], data['重要性'], color=[dim_color_map[d] for d in data['维度']])

    # 添加图例
    handles = [plt.Rectangle((0, 0), 1, 1, color=dim_color_map[dim]) for dim in unique_dims]
    plt.legend(handles, unique_dims, title='财务维度', loc='lower right')
    # # 按重要性降序绘制
    # data = df_imp.sort_values('重要性', ascending=True)
    # plt.barh(data['特征'], data['重要性'], color='steelblue')
    plt.xlabel('特征重要性', fontsize=12)
    plt.title(title, fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(cfg.RESULT_PATH,
                             f"{cfg.PLOT_PREFIX['feature_importance']}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 特征重要性图已保存：{save_path}（基于所有特征排序）")


# ========================== 测试运行 ==========================
if __name__ == "__main__":
    from data_loader import load_all_data

    cfg.ensure_dirs()

    df_q, df_f, _, _ = load_all_data()

    # 获取数值特征列
    feature_cols = get_numeric_feature_columns(df_f)
    print(f"原始特征数量：{len(feature_cols)}")

    # 预处理流程（传入 feature_cols）
    df_f = fill_industry_median(df_f, feature_cols)
    df_f = winsorize_zscore(df_f, feature_cols)
    df_f = calc_next_quarter_return(df_q, df_f)

    best_feats = rf_feature_selection(df_f)
    print("\n选中的特征示例：")
    print(best_feats[:20])