# 数据准备与许可说明

> 本仓库**只开源代码**。所有原始数据需自行从国泰安 CSMAR 数据库（及中证指数有限公司行情文件）获取，并遵守相应许可协议。**请勿把任何原始数据、Parquet 缓存或结果文件提交到公开仓库**。

## 1. 目录摆放

`config.py` 以自身所在目录为 `ROOT_PATH`，路径均为相对仓库根目录：

```
FNN-DRL-Portfolio/
├── data/
│   ├── quote_data/                  ← cfg.QUOTE_DATA_PATH
│   │   ├── TRD_Dalyr0.xlsx
│   │   ├── ...                      （TRD_Dalyr0.xlsx ~ TRD_Dalyr11.xlsx）
│   │   ├── TRD_Dalyr11.xlsx
│   │   ├── TRD_Co.xlsx
│   │   ├── TRD_Nrrate.xlsx
│   │   └── 000906perf.xlsx
│   ├── fundamental_Data/            ← cfg.FUNDAMENTAL_DATA_PATH
│   │   ├── FI_T1.xlsx
│   │   ├── ...                      （FI_T1.xlsx ~ FI_T11.xlsx）
│   │   └── FI_T11.xlsx
│   └── cache/                       ← cfg.CACHE_DIR，程序自动生成
├── results_path/                    ← 图表、指标、净值（自动生成）
├── models_path/                     ← 模型权重、超参 JSON（自动生成）
└── logs_path/                       ← 日志（自动生成）
```

> `convert_standalone_files()` 把 `TRD_Co.xlsx`、`TRD_Nrrate.xlsx`、`000906perf.xlsx` 转成同名 `.parquet` 放在 **`data/quote_data/` 根下**；合并后的大表 `TRD_Dalyr.parquet`、`FI_T.parquet` 同样分别放在 `data/quote_data/` 与 `data/fundamental_Data/` 根下。
>
> ⚠️ **路径口径提示**：`data_loader.load_csi800_data()` 与 `load_risk_free_data()` 会优先查找 `data/quote_data/parquet/` **子目录**下的同名 parquet，未命中才回退读取 `data/quote_data/` 根下的 `.xlsx`，而转换脚本并不会写入该子目录。因此**保留原始 `.xlsx` 在根目录下**是最稳妥的用法；若只保留 parquet，请手动放入 `data/quote_data/parquet/`，或统一两处路径。`TRD_Co.parquet`（公司文件）由 `stock_pool.py` 直接从根目录读取，不受此影响。

## 2. 文件清单

| 文件 | 内容 | 配置项 |
|---|---|---|
| `TRD_Dalyr0.xlsx` ~ `TRD_Dalyr11.xlsx` | 个股日度行情（OHLC、考虑红利再投资日收益率、成交量/额、市值、涨跌停价与状态、交易状态等） | `QUOTE_FILE_PREFIX`, `QUOTE_FILE_SUFFIX_RANGE` |
| `FI_T1.xlsx` ~ `FI_T11.xlsx` | 财务基本面 11 个维度（偿债、比率、经营、盈利、现金流、每股指标、相对价值等） | `FUND_FILE_PREFIX`, `FUND_FILE_SUFFIX_RANGE` |
| `TRD_Co.xlsx` | 公司上市日期 `Listdt`（股票池新股过滤用） | `stock_pool.py` 直接读取 `TRD_Co.parquet` |
| `000906perf.xlsx` | 中证800（000906）指数日行情 | `CSI800_FILE`, `CSI800_FIELDS` |
| `TRD_Nrrate.xlsx` | 无风险利率（日度/周度/月度/年化） | `RISK_FREE_FILE`, `RISK_FREE_FIELDS` |

## 3. 字段映射

`data_loader.py` 会用 `{官方英文名: 项目内键名}` 的反转字典统一重命名，映射定义在 `config.py`：

- `QUOTE_FIELDS`：如 `Stkcd→stock_code`、`Trddt→date`、`Dretwd→return_with_div`、`Dsmvtll→total_mv`、`Markettype→market_type`、`Trdsta→trading_status`、`LimitUp/LimitDown/LimitStatus→limit_*`。
- `FUND_FIELDS`：基础标识列，如 `Accper→statement_date`、`Typrep→report_type`、`Indcd1→industry_code_new`；其余数值列保持 CSMAR 原始字段代码（如 `F01xxxx`），由 `get_numeric_feature_columns()` 自动识别。
- `CSI800_FIELDS`：`Date→date`、`Close→close` 等；`Index Code` 按字符串读取。
- `RISK_FREE_FIELDS`：`Clsdt→date`、`Nrrdaydt→daily_rf_rate` 等。

**注意**：不要改动映射的键名（`stock_code`、`date`、`return_with_div` 等），下游所有模块都依赖这些统一键名。

## 4. 格式转换与校验

`python main.py` 的步骤 0 会调用 `run_all_conversions()`，也可单独执行：

```bash
python file_format_converter.py
```

它会：

1. 单独转换三个特殊文件为 Parquet，并校验必需列与股票代码字符串类型；
2. 合并 `TRD_Dalyr*.xlsx` 为 `TRD_Dalyr.parquet`，按 `(Stkcd, Trddt)` 排序；
3. 按文件名数字序合并 `FI_T*.xlsx` 为 `FI_T.parquet`，以第一个文件前 9 列为基准、后续文件只追加新列，按 `(Stkcd, Accper)` 排序；
4. 对每个产物跑 `verify_*` 完整性校验（行数/列数、类型、排序、重复列名）。

转换结果已存在时自动跳过；需要重新转换请删除对应 `.parquet` 文件。**原始 Excel 不会被删除**。

## 5. 加载阶段的清洗口径

`data_loader.load_quote_data()`：

- 限定 `START_DATE` ~ `END_DATE`；
- 仅保留 `market_type ∈ {1, 4, 16, 32}`（上证/深证主板、创业板、科创板），即剔除北交所；
- 剔除 `trading_volume` / `trading_amount` 为空或 ≤ 0 的记录（**停牌日行会被删除**）；
- 按 `(stock_code, date)` 排序。

`load_fundamental_data()`：仅保留合并报表 `report_type == 'A'`，转换 `statement_date` 为 datetime，删除全空列。

`load_csi800_data()`：日期按 `%Y%m%d` 解析（原表为 `YYYYMMDD` 整数格式），只保留 `date`/`close`。

`load_risk_free_data()`：若 `daily_rf_rate` 最大值 > 1 则视为百分数并除以 100。

## 6. 许可与数据可用性声明

- 数据版权归国泰安 CSMAR 及中证指数有限公司等相关方所有，本仓库不包含、也不授权分发任何原始数据行；
- `.gitignore` 已排除 `data/`、`*.xlsx`、`*.parquet`、`*.pkl`、`*.csv`、`*.png`、`*.log`；
- 论文中建议写明："数据来源于国泰安 CSMAR 数据库与中证指数有限公司公开行情文件，因许可协议限制不随代码公开；代码与完整配置已开源以保证计算过程可复现。"
- 如需 CI 或演示，请自行生成**脱敏合成小样本**放入 `data/sample/`，并在 `.gitignore` 中为该目录添加例外。
