# FNN + DRL 沪深A股量化投资组合策略

> 项目配套代码：基于财务基本面因子的 **FNN 季度选股** + **BiGRU-CTCN-MHA / PPO 周度权重优化** + **湍流指数风控**，并给出与中证800指数、等权（EW）组合、最小方差（MV）组合的对比回测。

---

## 目录

- [项目简介](#项目简介)

- [整体流程](#整体流程)

- [目录结构](#目录结构)

- [环境与安装](#环境与安装)

- [数据准备](#数据准备)

- [快速开始](#快速开始)

- [关键配置](#关键配置)

- [输出产物](#输出产物)

- [缓存与复现](#缓存与复现)

- [方法学要点](#方法学要点)

- [数据可用性与许可](#数据可用性与许可)

---

## 项目简介

系统是一个**端到端的两阶段选股与配置框架**：

1. **第一阶段（FNN）**：以 CSMAR 财务基本面因子为输入，经按年滚动的行业中位数填充、1% 缩尾、行业 Z-score 标准化后，用随机森林/拐点法或 RFECV/ElasticNet 做特征选择；再用贝叶斯优化调参的前馈神经网络，按季度滚动预测下一目标季度收益，取预测收益前 **2%**（`FNN_TOP_WEIGHT_RATIO = 0.02`，在约 1000 只池子中约 20 只）作为 DRL 的组合成分股。
2. **第二阶段（DRL）**：在 FNN 选出的股票池上，用 BiGRU-CTCN-MHA 策略网络 + PPO（GAE、Clipped Surrogate Objective、Dirichlet 动作分布）做周度权重优化；周五收盘计算目标权重、下周一开盘执行，叠加涨跌停/停牌可交易性过滤与湍流指数风险控制。
3. **评估**：与中证800、EW、MV 基准对比，输出 12 项学术绩效指标及全套论文图表。

**回测区间**：`2010-12-31` ~ `2025-12-31`（`config.py` 中 `START_DATE` / `END_DATE`）。

---

## 整体流程

`main.py` 一键执行 8 个阶段（步骤 0 为数据格式转换，步骤 1~7 为建模与评估）：

```
步骤 0   Excel → Parquet 转换与合并（file_format_converter.py）
  ↓
步骤 1   数据加载与清洗（data_loader.py）
         · 行情 TRD_Dalyr*.xlsx、财务 FI_T*.xlsx、中证800 000906perf.xlsx、无风险利率 TRD_Nrrate.xlsx
         · 剔除北交所、ST 由后续模块实时判断；剔除成交量为 0/空的记录
  ↓
步骤 2   半年调仓股票池（stock_pool.py）
         · 每年 6/12 月第二个周五的下一交易日，按过去一年日均总市值取前 1000
         · 剔除上市不足期、成交额后 50%，含缓冲区与备选名单规则
  ↓
步骤 3   财务预处理 + 特征选择（fundamental_processor.py）
         · 按年滚动预处理（统计量仅取自当年之前的历史）
         · 标签：目标季度复利收益率 = ∏(1+日收益)-1，标签季度 = 财报季度 + 3
         · 特征选择：importance(elbow_log) / RFECV / ENET 三选一
  ↓
步骤 4   FNN 季度滚动选股（fnn_model.py）
         · 24 季度训练 + 4 季度验证 + 1 季度测试，贝叶斯优化 50 次调用
         · 输出每个目标季度的 pred_return 与 selected 标记
  ↓
步骤 5   DRL 周度权重优化 + 湍流风控（drl_model.py / risk_manager.py）
         · 3 年训练 + 1 季度验证/测试/模拟，PPO 更新、贝叶斯优化 100 次调用
         · 湍流指数 d_t = (y_t-μ)ᵀ Σ⁻¹ (y_t-μ)，滚动分位数触发清仓/恢复
  ↓
步骤 6   回测与绩效评估（backtest.py）
         · 策略收益、EW/MV 基准、12 项指标（APV/AR/Vol/SR/StR/MDD/CR/IR/换手/胜率/α/β）
  ↓
步骤 7   可视化（visualizer.py）
```

---

## 目录结构

```
FNN-DRL-Portfolio/
├── README.md                     # 本文件
├── requirements.txt              # Python 依赖
├── LICENSE                       # MIT（仅覆盖代码）
├── .gitignore                    # 数据/缓存/结果/日志忽略规则
├── .gitattributes                # 换行符与二进制文件规则
├── CONTRIBUTING.md               # 复现与问题反馈说明
├── docs/
│   └── DATA.md                   # 数据文件清单、目录摆放与许可声明
├── config.py                     # 全局配置（路径、字段映射、窗口、超参、成本、输出命名）
├── file_format_converter.py      # Excel → Parquet 转换、合并与完整性校验
├── data_loader.py                # 四类数据源加载与清洗
├── stock_pool.py                 # 半年调仓股票池构建与绘图
├── fundamental_processor.py      # 滚动预处理、标签计算、特征选择
├── fnn_model.py                  # FNN 模型、贝叶斯优化、季度滚动选股
├── drl_model.py                  # BiGRU-CTCN-MHA/PPO、状态与收益矩阵、回测引擎、周度滚动训练
├── risk_manager.py               # 湍流指数、风控信号、阈值对比与绘图
├── backtest.py                   # 组合收益、绩效指标、确定性基准回测引擎
├── visualizer.py                 # 全图表生成
├── main.py                       # 主入口
├── data/                         # 【不纳入版本库】原始数据与缓存
├── results_path/                 # 【不纳入版本库】图表、指标、净值 CSV
├── models_path/                  # 【不纳入版本库】模型权重与超参 JSON
└── logs_path/                    # 【不纳入版本库】运行日志
```

> `config.py` 以自身所在目录为 `ROOT_PATH`，故上述四个输出目录会自动创建在仓库根下；`cfg.ensure_dirs()` 在 `main()` 开头调用。

---

## 环境与安装

- Python **3.10+**（推荐 3.10 / 3.11）
- 建议 **NVIDIA GPU + CUDA**；无 GPU 时 `cfg.DEVICE` 自动回落到 CPU，但全量训练会非常慢
- 内存建议 ≥ 32 GB（合并后的行情与财务宽表较大）

```bash
git clone https://github.com/<your-username>/FNN-DRL-Portfolio.git
cd FNN-DRL-Portfolio
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows
# .venv\Scripts\activate
pip install -r requirements.txt
```

主要依赖：`torch`、`numpy`、`pandas`、`scipy`、`scikit-learn`、`scikit-optimize`、`statsmodels`、`matplotlib`、`joblib`、`tqdm`、`openpyxl`、`pyarrow`。版本下限见 [`requirements.txt`](requirements.txt)。

> `OneHotEncoder(sparse_output=False)` 需要 `scikit-learn >= 1.2`；`torch.amp.autocast / GradScaler` 建议 `torch >= 2.3`。

---

## 数据准备

**数据不随仓库分发**，简要步骤：

1. 从国泰安 **CSMAR** 下载并解压以下原始 Excel 文件；
2. 按 `docs/DATA.md` 的目录结构放入 `data/quote_data/` 与 `data/fundamental_Data/`；
3. 运行 `python main.py`，步骤 0 会自动转换为 Parquet 并合并（已存在则跳过），也可单独运行：

```bash
python file_format_converter.py
```

必需文件：

| 用途         | 文件                                     |
| ---------- | -------------------------------------- |
| 个股日度行情     | `TRD_Dalyr0.xlsx` ~ `TRD_Dalyr11.xlsx` |
| 财务基本面      | `FI_T1.xlsx` ~ `FI_T11.xlsx`           |
| 公司上市日期     | `TRD_Co.xlsx`                          |
| 中证800 指数行情 | `000906perf.xlsx`                      |
| 无风险利率      | `TRD_Nrrate.xlsx`                      |

`config.py` 中的 `QUOTE_FIELDS` / `FUND_FIELDS` / `CSI800_FIELDS` / `RISK_FREE_FIELDS` 是**官方英文字段名 → 项目内统一键名**的映射，不要随意改动。

---

## 快速开始

```bash
python main.py
```

程序会打印分节进度、启动后台计时器（`logs_path/runtime_timer.log`），并把日志写入 `logs_path/main_*.log` 及各模块日志。首次运行需完成全部转换与训练；命中缓存时会直接读取 `data/cache/` 下的中间结果。

**单模块自测**（各文件均带 `if __name__ == "__main__"` 冒烟测试）：

```bash
python data_loader.py
python stock_pool.py
python risk_manager.py
python visualizer.py
```

> 单模块测试同样需要 `data/` 下的原始数据；`visualizer.py` 的自测使用模拟数据，可独立运行。

---

## 关键配置

全部集中在 `config.py`，常用分组如下：

| 分组     | 代表参数                                                                                | 默认值                                  |
| ------ | ----------------------------------------------------------------------------------- | ------------------------------------ |
| 复现性    | `SEED`, `DEVICE`, `NUM_WORKERS`                                                     | `2026`, 自动选择 CUDA, `2`               |
| 区间     | `START_DATE`, `END_DATE`                                                            | `2010-12-31`, `2025-12-31`           |
| 股票池    | `SELECT_STOCK_NUM`, `SELECT_STOCK_MONTHS`, `NEW_STOCK_DAYS`                         | `1000`, `[6,12]`, `252`              |
| 因子预处理  | `OUTLIER_QUANTILE`, `STANDARDIZE_BY_INDUSTRY`, `FILL_METHOD`                        | `0.01`, `z_score`, `industry_median` |
| 特征选择   | `FEATURE_SELECTION_METHOD`, `IMPORTANCE_SELECT_STRATEGY`, `IMPORTANCE_MIN_FEATURES` | `importance`, `elbow_log`, `5`       |
| 标签     | `LABEL_COL`, `RETURN_CALC_METHOD`                                                   | `next_quarter_return`, `compound`    |
| FNN 窗口 | `FNN_TRAIN_QUARTERS`, `FNN_VAL_QUARTERS`, `FNN_TEST_QUARTERS`                       | `24`, `4`, `1`                       |
| FNN 训练 | `FNN_BAYES_N_CALLS`, `FNN_EPOCHS`, `FNN_EARLY_STOP`, `FNN_TOP_WEIGHT_RATIO`         | `50`, `500`, `10`, `0.02`            |
| DRL 窗口 | `DRL_TRAIN_YEARS`, `DRL_VAL_QUARTERS`, `DRL_TEST_QUARTERS`, `DRL_SIM_QUARTERS`      | `3`, `1`, `1`, `1`                   |
| DRL 训练 | `DRL_BAYES_N_CALLS`, `DRL_NUM_UPDATES`, `DRL_EARLY_STOP`                            | `100`, `500`, `10`                   |
| 奖励     | `CASH_PENALTY`, `COST_PENALTY`, `risk_aversion_lambda`                              | `0.01`, `0.001`, 搜索区间 `(0.01, 2.00)` |
| 调仓     | `REBALANCE_CALC_DAY`, `REBALANCE_EXEC_DAY`                                          | 周五 `4` 计算、周一 `0` 执行                  |
| 成本/约束  | `TRANSACTION_COST_SINGLE`, `WEIGHT_UPPER_BOUND`, `WEIGHT_SUM_CONSTRAINT`            | `0.001`, `0.05`, `1.0`               |
| 风控     | `TURBULENCE_WINDOW`, `RISK_THRESHOLDS`, `TURBULENCE_RECOVER_THRESHOLD`              | `63`, `[0.9,0.95,0.99]`, `0.9`       |

改配置后请注意[缓存与复现](#缓存与复现)一节：部分缓存键不包含全部配置项，需要手动删除对应缓存才会重新计算。

---

## 输出产物

全部写入 `results_path/`（不纳入版本库）：

**表格 / 序列**

| 文件                                                             | 内容                                   |
| -------------------------------------------------------------- | ------------------------------------ |
| `半年股票池筛选结果.csv`, `备选名单.csv`                                    | 各调仓日股票池与候补名单                         |
| `财务特征重要性.csv`, `fnn_quarterly_selection.csv`                   | 特征重要性、FNN 季度选股明细                     |
| `drl_daily_weights.csv`, `drl_nav.csv`                         | DRL 每日权重（含 CASH）与净值                  |
| `湍流指数.csv`                                                     | 湍流指数序列（由 `calc_turbulence_index` 写出） |
| `portfolio_nav.csv`, `绩效指标.csv`, `all_performance_metrics.csv` | 策略净值、策略指标、四组合指标汇总                    |

**图表（PNG，300 dpi）**

`stock_pool_selection_.png`、`feature_importance_*.png`、`fnn_portfolio_selection_count.png`、`turbulence_risk_control_index_*.png`、`nav_curve_comparison_curve.png`、`drawdown_curve.png`、`performance_metrics_summary_comparison.png`（或 `..._bar.png`）、`annual_returns.png`、`weight_distribution.png`、`turnover_curve.png`、`rolling_sharpe.png`。

**其他目录**：`models_path/` 存放模型权重与最优超参 JSON；`logs_path/` 存放主日志、各模块日志与计时器文件。

---

## 缓存与复现

`main.py` 的 `load_or_compute()` 按扩展名支持 `.parquet` / `.json` / `.pkl`；`config.py` 第 14 节集中定义了缓存路径（位于 `data/cache/`）。

| 缓存                                                                       | 内容                  |
| ------------------------------------------------------------------------ | ------------------- |
| `CACHE_QUOTE` / `CACHE_FUND_RAW` / `CACHE_CSI800` / `CACHE_RFR`          | 四类原始数据清洗结果          |
| `CACHE_STOCK_POOL` / `CACHE_REBAL_DATES`                                 | 股票池与调仓日             |
| `CACHE_FUND_PREPROCESSED` / `CACHE_RF_FEATURES`                          | 预处理后的财务数据与特征列表      |
| `fnn_selection_*.pkl`, `fnn_all_best_params.json`                        | FNN 选股结果与统一超参缓存     |
| `drl_results_*.pkl`, `drl_all_best_params.json`, `turb_signal_*.parquet` | DRL 权重/净值、超参、季度风控信号 |
| `ew_nav.pkl`, `mv_nav.pkl`（含 `.hash`）                                    | 基准净值及选股结果哈希校验       |

**强制重跑**：删除 `data/cache/` 下对应文件即可。注意 FNN/DRL/EW/MV 的缓存键由特征列表、窗口长度、种子、调仓日、股票池哈希等组合而成，**不包含** `OUTLIER_QUANTILE`、`WEIGHT_UPPER_BOUND`、`TRANSACTION_COST_SINGLE` 等全部配置项；修改这类参数后建议清空整个 `data/cache/` 再跑，否则会拿到旧结果。

`SEED = 2026` 固定了 numpy / torch / CUDA 随机性，并设置了 cuDNN 确定性模式；PPO 训练用 Dirichlet 采样，回测阶段用策略网络 softmax 的确定性输出，便于复现。

---

## 方法学要点

- **滚动预处理**：`preprocess_rolling` 按年切分，第 y 年的行业中位数/均值/标准差/缩尾分位数只取自 y 年之前的历史；首年无历史时退化为当年自身统计量（该年不进入测试期）。
- **滚动分位数风控**：`risk_control` 用截至前一日的历史湍流指数计算分位数阈值，超过阈值则下一状态空仓，回落至 `阈值 × 恢复系数` 以下恢复持仓。
- **周五算 / 周一执行**：`REBALANCE_CALC_DAY = 4`（周五收盘计算目标权重），`REBALANCE_EXEC_DAY = 0`（周一开盘价执行交易），避免用未来信息下单。
- **状态归一化**：`build_state_tensor` 用窗口最后一日（`i-1`）收盘价对 OHLC 归一；停牌日价格用中证800 指数比例估值后 ffill/bfill。
- **可交易性**：`filter_single_stock_tradable` 结合涨跌停状态、涨跌停价、成交量判定能否买卖；不能卖出的指令进入 `pending_sell` 顺延，ST/长期停牌强制清仓。
- **交易成本**：仅对权重变动部分收单边 `0.001`（买卖各收一次）；DRL 奖励里另有 `CASH_PENALTY` 与 `COST_PENALTY` 惩罚项。
- **绩效口径**：`calc_performance` 对齐策略/基准/无风险利率的共同交易日，年化按 `TRADING_DAYS_PER_YEAR = 252`，α/β 来自 `port_excess ~ const + bench_excess` 的 OLS。

---

## 数据可用性与许可

- 本项目**仅开源代码**。原始行情、财务、指数与无风险利率数据来自国泰安 CSMAR 数据库及中证指数有限公司公开行情文件，受相应许可协议约束，**不随仓库分发，也不得上传至公开仓库**。`.gitignore` 已排除 `data/`、`results_path/`、`models_path/`、`logs_path/` 及 `*.parquet`、`*.pkl`、`*.log`。
- 代码采用 [MIT License](LICENSE)。
- 若需要 CI/示例运行，请自行准备**脱敏的小样本**放入 `data/sample/`，并在 `.gitignore` 中为该目录添加例外规则。

---

## 引用

如本代码对您的研究有帮助，可在论文或报告中注明：

> 刘隆德. 基于FNN基本面分析与深度强化学习的量化投资策略研究. 2026.
