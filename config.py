# config.py
# 沪深A股量化投资组合研究 | 本科毕业论文专用配置
# 字段100%匹配国泰安CSMAR数据库官方字段定义 + 中证指数有限公司官方编制规则
# 遵循：JF/JFE/JFQA顶刊规范 + 量化业界工业标准 + 可复现性要求
import torch
import numpy as np
import os
# from datetime import timedelta  # 用于日期加减（如“下一个交易日”“3个月滚动窗口”）

# ===================== 0. 全局基础配置（学术强制） =====================
# 固定随机种子，确保所有随机过程完全可复现
SEED = 2026  # 随机种子（可任意更改，保持固定即可）
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True  # 确保GPU计算可复现
    torch.backends.cudnn.benchmark = False

# 计算设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 并行读取配置：Windows系统若DataLoader报错，可改为0或4；Linux/macOS可保留16
NUM_WORKERS = 2               # CPU核心数 16
# 日期格式与A股交易日历标准（交易所官方规则）
DATE_FORMAT = "%Y-%m-%d"
TRADING_DAYS_PER_YEAR = 252    # A股年化计算标准交易日天数
TRADING_DAYS_PER_QUARTER = 63  # 单季度标准交易日天数
TRADING_DAYS_PER_WEEK = 5      # 单周标准交易日天数

# ===================== 1. 文件路径配置（修复Python转义错误） =====================
# 根路径与子路径，双反斜杠避免Windows系统转义异常
ROOT_PATH = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT_PATH, "data")
RESULT_PATH = os.path.join(ROOT_PATH, "results_path")
MODEL_PATH = os.path.join(ROOT_PATH, "models_path")
LOG_PATH = os.path.join(ROOT_PATH, "logs_path")

# 细分数据路径
QUOTE_DATA_PATH = os.path.join(DATA_PATH, "quote_data")          # 个股日度行情数据路径
FUNDAMENTAL_DATA_PATH = os.path.join(DATA_PATH, "fundamental_Data")  # 财务基本面数据路径

# 最优超参数保存路径
BEST_PARAMS_PATH = os.path.join(MODEL_PATH, "best_hyperparameters.json")
# 作用：保存贝叶斯优化后的最优参数，如：
# {"fnn": {"hidden_layers": 3, "hidden_units": 128, ...},
# "drl": {"risk_aversion_lambda": 1.0, "mha_heads": 6, ...}}

# 量价文件批量读取配置（TRD_Dalyr0.xlsx ~ TRD_Dalyr11.xlsx）
QUOTE_FILE_PREFIX = "TRD_Dalyr"
QUOTE_FILE_SUFFIX_RANGE = range(0, 12)  # 0,1,...,11
QUOTE_FILE_EXT = ".xlsx"

# 财务文件批量读取配置（FI_T1.xlsx ~ FI_T11.xlsx）
FUND_FILE_PREFIX = "FI_T"
FUND_FILE_SUFFIX_RANGE = range(1, 12)  # 1,2,...,11

# 中证800指数文件
CSI800_FILE = "000906perf.xlsx"
# 无风险利率文件
RISK_FREE_FILE = "TRD_Nrrate.xlsx"

# ===================== 2. 字段映射（100%匹配国泰安官方字段，无任何自定义捏造） =====================
# --------------------- 2.1 个股日度行情表（CSMAR TRD_Dalyr表，官方字段定义） ---------------------
# 字段来源：附件文档10 TRD_Dalyr[DES][xlsx].txt，严格一一对应，无任何虚构字段
QUOTE_FIELDS = {
    "stock_code": "Stkcd",          # 证券代码，上交所/深交所官方公布代码
    "date": "Trddt",                # 交易日期，YYYY-MM-DD格式，与全表日期对齐
    "open": "Opnprc",               # 日开盘价
    "high": "Hiprc",                # 日最高价
    "low": "Loprc",                 # 日最低价
    "close": "Clsprc",              # 日收盘价
    "return_with_div": "Dretwd",    # 考虑现金红利再投资的日个股回报率（避免分红除权偏差）
    "return_without_div": "Dretnd", # 不考虑现金红利的日个股回报率
    "trading_volume": "Dnshrtrd",   # 日个股交易股数
    "trading_amount": "Dnvaltrd",   # 日个股交易金额
    "circulation_mv": "Dsmvosd",    # 日个股流通市值，单位：千（官方定义）
    "total_mv": "Dsmvtll",          # 日个股总市值，单位：千（官方定义）
    "adj_close_with_div": "Adjprcwd",      # 考虑现金红利再投资的收盘价可比价格（前复权基准）
    "adj_close_without_div": "Adjprcnd",   # 不考虑现金红利的收盘价可比价格
    "market_type": "Markettype",    # 市场类型编码（官方定义：1=上证主板,4=深证主板,16=创业板,32=科创板,64=北证A股）
    "trading_status": "Trdsta",     # 交易状态（官方定义：1=正常,2=ST,3=*ST,4=S等，用于风险股剔除）
    "pre_close": "PreClosePrice",   # 交易所官方公布的昨收盘价格（除权后）
    "change_ratio": "ChangeRatio",  # 基于昨收盘计算的日涨跌幅
    "limit_up_price": "LimitUp",    # 官方涨停价
    "limit_down_price": "LimitDown",# 官方跌停价
    "limit_status": "LimitStatus"   # 涨跌停状态（官方定义：1=涨停,-1=跌停,0=未涨跌停）
}

# --------------------- 2.2 财务基本面表（CSMAR FI_T系列表，官方字段定义） ---------------------
# 字段来源：附件文档16-16 FI_T1~T11表官方定义，覆盖因子选股核心财务指标
FUND_FIELDS = {
    # 基础标识字段
    "stock_code": "Stkcd",          # 证券代码，与行情表主键匹配
    "short_name": "ShortName",      # 股票简称，仅作为标识，不参与建模
    "statement_date": "Accper",     # 会计报表截止日期（季度/年度）
    "report_type": "Typrep",        # 报表类型：A=合并报表（学术研究首选），B=母公司报表
    "source": "Source",             # 公告来源：0=定期报告，1=IPO公告
    "industry_code": "Indcd",       # 2012版证监会行业分类代码（2023.05后弃用，不使用）
    "industry_name": "Indnme",      # 2012版证监会行业分类名称（2023.05后弃用，不使用）
    "industry_code_new": "Indcd1",  # 中国上市公司协会行业分类代码（2023.05后启用，唯一参考）
    "industry_name_new": "Indnme1", # 中国上市公司协会行业分类名称（2023.05后启用，唯一参考）
}
# 财务字段代码前缀到维度名称的映射（回退用）
FUND_CODE_PREFIX_MAP = {
    "F01": "偿债能力",
    "F02": "披露财务指标",
    "F03": "比率结构",
    "F04": "经营能力",
    "F05": "盈利能力",
    "F06": "现金流分析",
    "F07": "风险水平",
    "F08": "发展能力",
    "F09": "每股指标",
    "F10": "相对价值指标",
    "F11": "股利分配"
}

# --------------------- 2.3 中证800基准指数表（中证指数官方定义+附件数据） ---------------------
CSI800_FIELDS = {
    "date": "Date",  # 交易日期，与个股行情表对齐
    "index_code": "Index Code",  # 指数代码
    "open": "Open",  # 开盘指数
    "high": "High",  # 最高指数
    "low": "Low",  # 最低指数
    "close": "Close",  # 收盘指数
    "change_point": "Change",  # 涨跌点数
    "change_ratio": "Change(%)",  # 涨跌幅（单位：%）
    "trading_volume": "Volume(M Shares)",  # 指数成分股成交量（单位：万手）
    "trading_amount": "Turnover",  # 指数成分股成交金额（单位：亿元）
    "sample_count": "ConsNumber"  # 指数成分股数量
}
CSI800_CODE = "000906"  # 中证800指数官方代码，中证指数有限公司公告确认

# --------------------- 2.4 无风险利率表（CSMAR NRIRate表，官方字段定义） ---------------------
RISK_FREE_FIELDS = {
    "date": "Clsdt",  # 日期，与全表日期对齐
    "annual_rf_rate": "Nrrdata",  # 一年期定期存款年利率（A股学术研究标准无风险利率）
    "daily_rf_rate": "Nrrdaydt",  # 日度无风险利率，由年化利率除以365交易日计算生成
    "weekly_rf_rate": "Nrrwkdt",  # 周度无风险利率，由年化利率除以52交易周计算生成
    "monthly_rf_rate": "Nrrmtdt" # 月度无风险利率，由年化利率除以12交易月计算生成
}

# ===================== 3. 选股池核心参数（严格匹配中证指数编制规则+学术标准） =====================
# 回测全样本区间
START_DATE = "2010-12-31"
END_DATE = "2025-12-31"

# 选股规则
SELECT_STOCK_NUM = 1000         # # 半年一次选股：全市场总市值前1000只
NEW_STOCK_DAYS = 252           # 剔除上市不满1年的新股（A股学术研究通用标准，避免新股炒作偏差）

# 半年定期调仓规则（100%匹配中证800指数官方样本调整规则）
# 官方规则：每年6月、12月的第二个星期五的下一交易日执行样本调整
SELECT_STOCK_MONTHS = [6, 12]  # 每年6月、12月执行选股调仓
SELECT_STOCK_WEEKDAY = 4       # 星期五（Python weekday编码：0=周一，4=周五）
SELECT_STOCK_OFFSET = 1        # 第二个周五的下%一交易日（周一）执行调仓，完全匹配指数规则

# ===================== 4. 财务因子预处理规则（金融顶刊通用标准） =====================
OUTLIER_QUANTILE = 0.01                # 异常值处理：1%和99%分位数缩尾（Winsorize），避免极值偏差
STANDARDIZE_BY_INDUSTRY = "z_score"    # 因子标准化：按行业Z-score标准化，剔除行业差异干扰
FILL_METHOD = "industry_median"        # 缺失值填充：用同行业同期中位数填充，避免样本损失

# ===================== 5. Random Forest/ElasticNet 特征选择参数（顶刊通用配置） =====================
# 预筛选：先剔除低方差或低相关性特征，加速后续选择
PRE_SCREENING = True               # 是否启用预筛选
PRE_SCREENING_CORR_THRESHOLD = 0.01   # 相关系数绝对值阈值，低于此值的特征剔除
PRE_SCREENING_VARIANCE_THRESHOLD = 0.001  # 保留，可将阈值设得更低，因为之前方差几乎没起作用

FEATURE_SELECTION_METHOD = 'importance'      # 可选 'RFECV' 或 'ENET' 或 'importance'
RF_PARAMS = {
    "n_estimators": 100,     # 决策树数量，100棵为金融实证研究标准配置（增加树的数量可以使重要性估计更稳定，但不能使分布更集中（只会减少方差）。）
    "max_depth": None,         # 不限制树深度，充分拟合特征与收益的非线性关系；限制树深度可以减少过拟合，但也可能使重要特征的分裂机会减少。
    "min_samples_split": 10,   # 节点分裂最小样本数，避免噪声分裂：原 2，增大到 5 或 10
    "min_samples_leaf": 5,     # 叶节点最小样本数，防止过拟合，默认 1
    # min_samples_split 和 min_samples_leaf：增加这些值会使树更“粗略”，只有真正重要的分裂点才会被保留，有助于突出强特征。
    "max_features": "sqrt",      # none：使用全部特征，公正评估重要性/sqrt：每次分裂考虑 sqrt(425)≈20 个特征（当 max_features 较小时，树会随机尝试不同特征，那些真正有预测能力的特征会在多棵树中被重复选中，从而凸显出来；但过小可能丢失信息。）
    "random_state": SEED,      # 固定随机种子，确保可复现
    "n_jobs": NUM_WORKERS      # 并行计算，提升训练速度
}

IMPORTANCE_CUM_THRESHOLD = 0.90           # 随机森林累积重要性阈值（保留累计重要性达到该比例的特征），剔除无效噪声特征
IMPORTANCE_SELECT_STRATEGY = 'elbow_log'  # 自动选择特征数策略：'elbow_log'（对数拐点法）或 'threshold'（累积阈值）
IMPORTANCE_ELBOW = True                   # 若为True，则用拐点法自动确定保留个数，忽略阈值
IMPORTANCE_MIN_FEATURES = 5               # 拐点法的最少保留特征数（安全底线，防止极端情况只保留2~3个）

RFECV_STEP = 10                          # 每次迭代剔除 10% 特征，减少迭代次数
RF_MIN_FEATURES = 5                      # RFECV 的最小特征数，设置为 None 则不限制
RF_CV = 3                                 # 3 折交叉验证（减少 40% 评估次数）
# RF_BATCH_SIZE = 10                      # 分批训练时每批增加的树的数量（不影响最终结果）
# RF_IMPORTANCE_THRESHOLD = 0.003         # 保留重要性大于该值的特征（设为 None 则使用累积重要性）
# RF_TOP_K_FEATURES = 50                  # 你想保留的特征数量

LABEL_COL = "next_quarter_return"       # 预测标签：下一季度复利收益率
RETURN_CALC_METHOD = "compound"         # 收益率计算方式：复利计算（学术研究标准）

# ===================== 6. 滚动窗口设置（严格避免未来函数，学术回测黄金标准） =====================
# FNN预测模型季度滚动窗口
FNN_TRAIN_QUARTERS = 24    # 训练集：24个季度（6年）历史数据
FNN_VAL_QUARTERS = 4       # 验证集：4个季度（1年）数据，用于早停和超参数优化
FNN_TEST_QUARTERS = 1      # 测试集：1个季度数据，滚动回测，完全避免未来函数

# DRL强化学习模型周度滚动窗口
DRL_TRAIN_YEARS = 3        # 训练集：3年历史数据
DRL_VAL_QUARTERS = 1       # 验证集：1个季度数据
DRL_TEST_QUARTERS = 1      # 测试集：1个季度数据
DRL_SIM_QUARTERS = 1       # 模拟集：1个季度数据

# ===================== 7. FNN前馈神经网络模型 + 贝叶斯优化参数范围 =====================
# 适配A股低信噪比数据，避免过拟合，参数范围参考金融顶刊相关研究
FNN_BAYES_PARAMS = {
    "hidden_layers": (2, 4),        # 隐藏层层数：2-4层，超过5层极易过拟合
    "hidden_units": (64, 256),      # 单层神经元数量：64-256，适配A股因子维度
    "dropout_rate": (0.1, 0.3),     # Dropout率：防止过拟合，金融数据不建议超过0.3
    "learning_rate": (1e-4, 1e-3, 'log-uniform'),  # 学习率：避免梯度爆炸/消失，适配Adam优化器
    "batch_size": (512, 1024),        # 批次大小：适配GPU显存，兼顾训练稳定性
    "activation": ["relu", "gelu", "sigmoid", "tanh"]  # 激活函数：relu简单防过拟合，gelu适配注意力机制
}
FNN_BAYES_N_CALLS = 50          # 贝叶斯优化迭代次数，可适当加大，如 30
FNN_BAYES_EARLY_STOP_PATIENCE = 5 # 连续 5 轮最优损失无改善则停止
FNN_BAYES_EARLY_STOP_TOL = 1e-4      # 改善阈值（绝对值）
FNN_EPOCHS = 500
FNN_EARLY_STOP = 10              # 早停机制：连续5个epoch验证集损失无下降则停止训练，防止过拟合
FNN_TOP_WEIGHT_RATIO = 0.02         # FNN模型筛选预期收益前2%的股票构建组合

# 行业虚拟变量设置（计量经济学标准规范）
INDUSTRY_ENCODING = "one_hot"  # 行业编码方式：one-hot独热编码
DROP_ONE_INDUSTRY = True       # 剔除一个基准行业，避免虚拟变量陷阱（多重共线性）

# ===================== 8. DRL强化学习模型（BiGRU-CTCN-MHA+PPO）参数 =====================
# MHA头数：4-8头（顶刊推荐，非简化双头），适配A股低维度高噪声数据
DRL_BAYES_PARAMS = {
    # BiGRU时序特征提取层
    "gru_layers": (1, 2),  # GRU层数：1-2层最优，层数过多易过拟合
    "gru_hidden_dim": (64, 128),  # GRU隐藏层维度

    # CTCN卷积特征提取层
    "ctcn_kernel_size": (3, 5),  # 卷积核大小：3-5适配A股日频数据
    "ctcn_channels": (32, 64),  # 卷积通道数

    # MHA多头注意力层（顶刊推荐4-8头，适配A股低维度高噪声数据）
    "mha_heads": (2, 8),  # 注意力头数：2-8头，不超过8头避免过拟合
    "mha_dropout": (0.1, 0.3),

    # 奖励函数风险厌恶系数
    "risk_aversion_lambda": (0.01, 2.00),  # λ=0.5激进型，λ=2.0保守型，学术研究基准值1.0
    # 如果需要更极端的风险偏好，可以扩大到 (0.1, 5.0)，但会增加贝叶斯优化的搜索空间，导致耗时更长。

    # PPO算法核心参数（OpenAI官方标准配置适配金融场景）
    "ppo_gamma": (0.95, 0.99),  # 收益折扣因子
    "ppo_lambda": (0.95, 0.98),  # GAE广义优势估计系数
    "ppo_clip_range": (0.1, 0.2),  # PPO裁剪范围，0.2为官方最优值
    "ppo_learning_rate": (5e-5, 5e-4, 'log-uniform'),
    "ppo_batch_size": (64, 128),
    "ppo_epochs": (20, 40)  # PPO单轮迭代次数
}

CASH_PENALTY = 0.01                   # 现金权重额外惩罚系数，惩罚高现金占比，可根据效果调整（如 0.02、0.05、0.1等）
COST_PENALTY = 0.001                  # 换手率额外惩罚系数，惩罚高频换手率，建议从0.001开始调试，建议 0.0001~0.001

DRL_BAYES_N_CALLS = 100               # 贝叶斯优化迭代次数，可适当加大，如 30
DRL_BAYES_EARLY_STOP_PATIENCE = 5     # 连续 5 轮最优损失无改善则停止
DRL_BAYES_EARLY_STOP_TOL = 1e-6       # 改善阈值（绝对值）
DRL_BAYES_MAX_STEPS = 200             # 贝叶斯优化中的 max_steps 配置

DRL_TRAIN_MAX_STEPS = 1000             # DRL训练中的 max_steps 配置，可修改为 400, 500, 600 等
DRL_NUM_UPDATES = 500                 # 设置为一个较大值（如200），利用早停机制基于验证集性能自动停止。
DRL_EARLY_STOP = 10                    # 早停机制：连续10周无提升则停止
DRL_REWARD_SCALER = 1.0               # 奖励缩放系数，避免梯度爆炸，固定1.0为行业标准

# 调仓执行规则（100%避免未来函数，学术回测强制要求）
REBALANCE_CALC_DAY = 4    # 权重计算日：周五（weekday=4），用当日收盘数据计算目标权重
REBALANCE_EXEC_DAY = 0    # 调仓执行日：周一（weekday=0），用当日开盘价执行交易，完全避免未来函数
DAILY_WEIGHT_CALIBRATE = True  # 每日开盘校准权重，应对涨跌停、停牌等无法交易情况

# A股涨跌幅限制规则（严格匹配交易所官方规则+CSMAR Markettype字段）
PRICE_LIMIT = {
    1: 0.1,    # 上证主板A股：±10%
    4: 0.1,    # 深证主板A股：±10%
    16: 0.2,   # 创业板：±20%
    32: 0.2,   # 科创板：±20%
}

# ===================== 9. 交易成本与权重约束（A股实盘标准+学术规范） =====================
# 交易成本设置（A股实盘标准，包含佣金、印花税、过户费等全成本）
TRANSACTION_COST_SINGLE = 0.001   # 单边交易成本：千分之一（买入/卖出均收取）
TRANSACTION_COST_BOTH = TRANSACTION_COST_SINGLE * 2  # 双边交易成本：千分之二
COST_CALC_METHOD = "weight_change"  # 仅计算权重变动部分的交易成本，符合实盘逻辑

# 个股权重约束（多头组合监管规则+风险分散要求）
WEIGHT_LOWER_BOUND = 0.0        # 个股权重下限：0，不允许做空
WEIGHT_UPPER_BOUND = 0.05       # 单个股票最大权重：5%，满足监管分散化要求，避免单一个股风险
WEIGHT_SUM_CONSTRAINT = 1.0     # 权重总和约束：1，全仓投资，无杠杆

# =============================== 10. 湍流指数风控模块 ===============================
TURBULENCE_WINDOW = 63                  # 湍流指数计算窗口：63个交易日（3个月），顶刊通用配置
RISK_THRESHOLDS = [0.9, 0.95, 0.99]     # 风险阈值分位数，多阈值回测对比,如 RISK_THRESHOLDS[1] = 0.95表示取历史湍流指数的95%分位数作为阈值
TURBULENCE_RECOVER_THRESHOLD = 0.9      # 风险恢复阈值：回落至阈值的80%恢复满仓交易
STOP_LOSS_EXECUTE_TIME = "open"         # 止损执行时间：次日开盘价执行，避免未来函数

# ===================== 11. 回测绩效评估指标（学术论文必备全覆盖） =====================
EVAL_METRICS = [
    "APV",                  # 累计净值曲线（策略核心可视化指标）
    "AR",                   # 年化收益率
    "annual_volatility",    # 年化波动率
    "SR",                   # 夏普比率（Sharpe Ratio）
    "StR",                  # 索提诺比率（Sortino Ratio）
    "MDD",                  # 最大回撤
    "CR",                   # 卡玛比率（Calmar Ratio）
    "IR",                   # 信息比率（Information Ratio，相对中证800基准）
    "annual_turnover",      # 年化换手率
    "win_rate",             # 日度胜率
    "alpha",                # CAPM模型Alpha（超额收益）
    "beta"                  # CAPM模型Beta（市场风险暴露）
]

# ===================== 12. 文件保存命名规则（学术论文图表规范） =====================
# 结果图表命名前缀
PLOT_PREFIX = {
    "stock_pool": "stock_pool_selection_",
    "feature_importance": "feature_importance_",
    "fnn_portfolio": "fnn_portfolio_",
    "drl_portfolio": "drl_portfolio_",
    "turbulence": "turbulence_risk_control_",
    "nav_comparison": "nav_curve_comparison_",
    "metrics_summary": "performance_metrics_summary_",
    "return_distribution": "return_distribution_"
}

# 模型文件命名前缀
MODEL_PREFIX = {
    "fnn": "fnn_best_model_",
    "drl": "drl_best_model_",
    "rf_feature_selector": "rf_feature_selector_",
    "bayes_fnn_params": "bayes_optim_fnn_params_",
    "bayes_drl_params": "bayes_optim_drl_params_"
}

# ===================== 13. 辅助函数：确保路径存在 =====================
def ensure_dirs():
    for p in [RESULT_PATH, MODEL_PATH, LOG_PATH, CACHE_DIR]:
        os.makedirs(p, exist_ok=True)

# ===================== 14. 缓存文件路径（集中管理） =====================
CACHE_DIR = os.path.join(DATA_PATH, "cache")
# 原始数据缓存
CACHE_QUOTE = os.path.join(CACHE_DIR, "df_quote.parquet")
CACHE_FUND_RAW = os.path.join(CACHE_DIR, "df_fund_raw.parquet")      # 未经预处理的财务数据
CACHE_CSI800 = os.path.join(CACHE_DIR, "df_csi800.parquet")
CACHE_RFR = os.path.join(CACHE_DIR, "df_rfr.parquet")
# 预处理中间结果缓存
CACHE_FUND_PREPROCESSED = os.path.join(CACHE_DIR, "df_fund_preprocessed.parquet")
CACHE_STOCK_POOL = os.path.join(CACHE_DIR, "df_stock_pool.parquet")
CACHE_REBAL_DATES = os.path.join(CACHE_DIR, "rebal_dates.parquet")
CACHE_RF_FEATURES = os.path.join(CACHE_DIR, "rf_selected_features.json")
# 模型与超参数训练结果缓存
CACHE_FNN_RESULTS = os.path.join(CACHE_DIR, "fnn_results.pkl")  # 新增：FNN 选股结果缓存
CACHE_DRL_RESULTS = os.path.join(CACHE_DIR, "drl_results.pkl")  # 新增：DRL 权重与净值缓存
CACHE_FNN_BAYES = os.path.join(CACHE_DIR, "fnn_best_params.json")  # 新增：FNN 最佳超参缓存
CACHE_DRL_BAYES = os.path.join(CACHE_DIR, "drl_best_params.json")  # 新增：DRL 最佳超参缓存
# 基准组合缓存
CACHE_EW_NAV = os.path.join(CACHE_DIR, "ew_nav.pkl")
CACHE_MV_NAV = os.path.join(CACHE_DIR, "mv_nav.pkl")