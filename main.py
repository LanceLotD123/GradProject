# -*- coding: utf-8 -*-
"""
main.py
主程序：一键运行全流程量化投资策略
严格基于 config.py，不做任何修改
流程：数据加载 → 股票池构建 → 财务预处理+特征选择 → FNN季度选股 → DRL周度权重优化 → 湍流风控 → 回测评估 → 可视化图表
日期：2026-04-17
"""

import sys
import threading
import time
import os
import logging
import pandas as pd
import numpy as np
import json
import pickle
import hashlib
from datetime import datetime
from typing import Callable, Any

# 导入配置模块
import config as cfg

# 导入各功能模块（后续将逐一实现）
from file_format_converter import run_all_conversions   # 文件顶部导入
from data_loader import load_quote_data, load_fundamental_data, load_csi800_data, load_risk_free_data
from stock_pool import build_stock_pool
from fundamental_processor import (
    get_numeric_feature_columns,
    # fill_industry_median,  # 不再调用，避免前视偏差未来函数
    # winsorize_zscore,  # 不再调用，避免前视偏差未来函数
    preprocess_rolling, 
    calc_next_quarter_return,
    rf_feature_selection
)
from fnn_model import fnn_rolling_train
from drl_model import drl_rolling_train, compute_return_matrix, get_week_rebalance_dates
from backtest import full_backtest, compute_ew_benchmark, compute_mv_benchmark, calc_performance
from visualizer import generate_all_plots

def setup_logging():
    """配置全局日志：控制台输出 + 文件记录"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # 创建根日志器
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logger.addHandler(console_handler)

    # 文件处理器（保存到 logs_path/main.log）
    log_file = os.path.join(cfg.LOG_PATH, f"main_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logger.addHandler(file_handler)

    rel_log_file = os.path.relpath(log_file, start=os.getcwd())
    logging.info("日志系统初始化完成，日志文件：%s", rel_log_file)


def print_section_header(title):
    """打印分节标题，便于阅读日志"""
    logging.info("=" * 80)
    logging.info(title.center(80))
    logging.info("=" * 80)


def start_running_timer(start_time):
    """在后台线程中持续更新运行时间，显示在控制台最后一行"""
    timer_log_path = os.path.join(cfg.LOG_PATH, "runtime_timer.log")
    # 第一次写入内容（启动时间、固定标题、初始运行时间）
    with open(timer_log_path, 'w', encoding='utf-8') as f:
        f.write("开始计时...\n")
        f.write(f"程序启动时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("正在运行...\n")
        # 记录第四行的起始位置（此时指针在第四行开头）
        time_line_offset = f.tell()
        f.write("[Timer] 已运行时间：00:00:00.00\n")
        # 计算固定行的字节长度（用于填充）
        fixed_line = "[Timer] 已运行时间：00:00:00.00\n"
        line_len = len(fixed_line.encode('utf-8'))
    while not timer_stop.is_set():
        elapsed = time.time() - start_time
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        timer_str = f"[Timer] 已运行时间：{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"
        # 确保写入的字符串长度与初始行相同（用空格补齐）
        cur_len = len(timer_str.encode('utf-8'))
        if cur_len < line_len:
            timer_str = timer_str.rstrip('\n') + ' ' * (line_len - cur_len) + '\n'
        elif cur_len > line_len:
            timer_str = timer_str[:line_len - 1] + '\n'  # 截断
        # 覆盖写入（每次写一行，文件始终只有一行）
        with open(timer_log_path, 'r+', encoding='utf-8') as f:
            f.seek(time_line_offset)
            f.write(timer_str)
        time.sleep(1.00)

timer_stop = threading.Event()
timer_thread = None


# ===================== 缓存辅助函数 =====================
def load_or_compute(cache_path: str, compute_func: Callable, *args, **kwargs) -> Any:
    """
    通用缓存加载/保存。
    支持 .parquet, .json, .pkl 格式。
    若文件存在则加载返回，否则调用 compute_func(*args, **kwargs) 计算结果并保存。
    """
    # print("进入 load_or_compute")
    # print(f"[DEBUG] cache_path = {cache_path}")
    if os.path.exists(cache_path):
        print(f"📂 从缓存加载：{cache_path}")
        if cache_path.endswith('.parquet'):
            return pd.read_parquet(cache_path)
        elif cache_path.endswith('.json'):
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif cache_path.endswith('.pkl'):
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        else:
            raise ValueError(f"不支持的缓存格式：{cache_path}")
    else:
        print(f"🔄 缓存不存在，计算中：{cache_path}")
        result = compute_func(*args, **kwargs)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        if cache_path.endswith('.parquet'):
            if isinstance(result, pd.DataFrame):
                result.to_parquet(cache_path, index=False)
            else:
                # 如果是 tuple 等，可以整体 pickle 保存，但这里约定 parquet 只存 DataFrame
                raise TypeError("parquet 缓存只支持 DataFrame")
        elif cache_path.endswith('.json'):
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        elif cache_path.endswith('.pkl'):
            with open(cache_path, 'wb') as f:
                pickle.dump(result, f)  # type: ignore
        return result


def main():
    """主函数：按顺序执行全流程策略"""
    global timer_thread, timer_stop

    # 0. 创建必要的文件夹
    cfg.ensure_dirs()
    setup_logging()

    # 清空计时器信息
    timer_log_path = os.path.join(cfg.LOG_PATH, "runtime_timer.log")
    # 启动计时器
    timer_stop.clear()
    timer_start_time = time.time()
    timer_thread = threading.Thread(target=start_running_timer, args=(timer_start_time,), daemon=True)
    timer_thread.start()
    try:
        print_section_header("🚀 全流程量化投资策略启动")
        logging.info("配置信息：")
        logging.info("  - 回测区间：%s 至 %s", cfg.START_DATE, cfg.END_DATE)
        logging.info("  - 计算设备：%s", cfg.DEVICE)
        logging.info("  - 随机种子：%d", cfg.SEED)

        # 0 执行文件格式统一转换（如已存在则自动跳过）
        print_section_header("步骤 0/8：统一数据格式 (Excel ➔ Parquet)")
        try:
            run_all_conversions()
            logging.info("✅ 数据格式转换完成（若已存在则跳过）")
        except Exception as exc:
            logging.error("❌ 数据格式转换失败：%s", str(exc))
            raise

        # ======================== 1. 数据加载 ========================
        print_section_header("步骤 1/7：加载并清洗原始数据")
        try:
            # 分别缓存四个数据源
            df_quote = load_or_compute(cfg.CACHE_QUOTE, load_quote_data)
            df_fund = load_or_compute(cfg.CACHE_FUND_RAW, load_fundamental_data)
            df_csi800 = load_or_compute(cfg.CACHE_CSI800, load_csi800_data)
            df_rf = load_or_compute(cfg.CACHE_RFR, load_risk_free_data)
            logging.info("✅ 数据加载成功")
            logging.info("  - 量价数据样本数：%d 条", len(df_quote))
            logging.info("  - 财务数据样本数：%d 条", len(df_fund))
            logging.info("  - 中证800指数数据：%d 个交易日", len(df_csi800))
            logging.info("  - 无风险利率数据：%d 个交易日", len(df_rf))
        except Exception as exc:
            logging.error("❌ 数据加载失败：%s", str(exc))
            raise

        # ======================== 2. 构建股票池（半年调仓） ========================
        print_section_header("步骤 2/7：构建半年调仓股票池（总市值前1000）")
        try:
            # build_stock_pool 返回 tuple (df_pool, rebal_dates)，使用 pickle 缓存整个 tuple
            def build_pool():
                return build_stock_pool(df_quote)

            df_pool = load_or_compute(cfg.CACHE_STOCK_POOL, build_pool)
            # 从 df_pool 中提取调仓日期列表（去重排序）
            rebal_dates = sorted(df_pool['rebalance_date'].unique())
            # 单独保存 rebal_dates 为 parquet（便于其他模块）
            df_rebal = pd.DataFrame({'rebalance_date': rebal_dates})
            cache_file = cfg.CACHE_REBAL_DATES
            if os.path.exists(cache_file):
                try:
                    existing = pd.read_parquet(cache_file)
                    if not existing.equals(df_rebal):
                        df_rebal.to_parquet(cache_file, index=False)
                    else:
                        print(f"📂 从缓存加载：{cache_file}")
                except (pd.errors.ParserError, FileNotFoundError, ValueError, TypeError):
                    # 缓存文件损坏或读取失败时，直接覆盖写入
                    df_rebal.to_parquet(cache_file, index=False)
            else:
                df_rebal.to_parquet(cache_file, index=False)

            logging.info("✅ 股票池构建完成")
            logging.info("  - 调仓日期数量：%d 个", len(rebal_dates))
            logging.info("  - 股票池记录数：%d 条", len(df_pool))
        except Exception as exc:
            logging.error("❌ 股票池构建失败：%s", str(exc))
            raise

        # ======================== 3. 财务数据处理 + 特征选择 ========================
        print_section_header("步骤 3/7：财务数据预处理与特征选择")
        try:
            # 3.1 财务数据预处理（三步）
            def preprocess_fund():
                # 获取数值特征列（基于原始 df_fund）
                feature_cols = get_numeric_feature_columns(df_fund)
                # # 3.1.1 行业中位数填充缺失值
                # df_temp = fill_industry_median(df_fund, feature_cols)
                # # 3.2 1%分位数缩尾 + Z-score 标准化（按行业）
                # df_temp = winsorize_zscore(df_temp, feature_cols)
                df_temp = preprocess_rolling(df_fund, feature_cols)
                # 3.3 计算下一季度复利收益率（标签）
                df_temp = calc_next_quarter_return(df_quote, df_temp)
                return df_temp

            df_fund = load_or_compute(cfg.CACHE_FUND_PREPROCESSED, preprocess_fund)
            logging.info("  ✓ 财务数据预处理完成（含缓存），开始特征选择")

            # 3.4 特征选择（仅使用训练窗口内的样本，避免未来函数）
            _stmt = pd.to_datetime(df_fund['statement_date'])
            _q = _stmt.dt.to_period('Q')
            _qs = sorted(_q.unique())
            _train_end = _qs[min(cfg.FNN_TRAIN_QUARTERS - 1, len(_qs) - 1)]
            _mask = (_q <= _train_end).to_numpy()
            df_sel = df_fund[_mask]
            logging.info(
                "  ✓ 特征选择窗口：%s ~ %s，%d 个季度 / %d 条样本（全样本 %d 条）",
                _qs[0], _train_end, _q[_mask].nunique(), len(df_sel), len(df_fund)
            )
            best_feats = rf_feature_selection(df_sel, cache_path=cfg.CACHE_RF_FEATURES)
            # best_feats = rf_feature_selection(df_fund, cache_path=cfg.CACHE_RF_FEATURES)
            logging.info("  ✓ 特征选择完成，保留 %d 个有效特征", len(best_feats))
            # 强制刷新控制台缓冲区，确保上一条日志完全输出
            sys.stdout.flush()
        except Exception as exc:
            logging.error("❌ 财务处理或特征选择失败：%s", str(exc))
            raise

        # ======================== 4. FNN 季度选股 ========================
        print_section_header("步骤 4/7：FNN 季度滚动训练与选股（前10%）")
        try:
            # fnn_rolling_train 返回每个季度的选股结果（DataFrame 或 dict）
            # 在步骤 4 之前，将 df_pool 和 rebal_dates 传递给 fnn_rolling_train
            fnn_selection = fnn_rolling_train(df_quote, df_fund, best_feats, df_pool, rebal_dates)
            if fnn_selection.empty or 'selected' not in fnn_selection.columns:
                raise ValueError("FNN 选股结果为空，无法继续")
            logging.info("✅ FNN 季度选股完成")
            # 后续模块可使用 fnn_selection 作为 DRL 的输入股票池
        except Exception as exc:
            logging.error("❌ FNN 训练或选股失败：%s", str(exc))
            raise

        # ======================== 5. DRL 周度权重优化 + 湍流指数风控 ========================
        print_section_header("步骤 5/7：DRL（BiGRU-CTCN-MHA + PPO）周度滚动训练与权重优化 + 湍流指数计算与风险控制")
        try:
            # drl_rolling_train 基于 FNN 选出的股票池进行周度权重优化
            # 返回每日的投资组合权重（DataFrame）及最终净值曲线
            drl_weights, drl_nav = drl_rolling_train(df_quote, fnn_selection, df_rf, df_csi800)
            logging.info("✅ DRL 周度权重优化完成")
            logging.info("  - 策略净值终值：%.4f", drl_nav.iloc[-1] if len(drl_nav) > 0 else np.nan)
        except Exception as exc:
            logging.error("❌ DRL 训练或优化失败：%s", str(exc))
            raise

        # ======================== 6. 回测与绩效评估 ========================
        print_section_header("步骤 6/7：回测并计算绩效指标")
        try:
            # 构建全时段资产收益率矩阵（用于精确计算组合收益）
            all_selected_stocks = fnn_selection[fnn_selection['selected']]['stock_code'].unique().tolist()
            all_trading_days = sorted(df_quote['date'].unique())
            rf_daily = df_rf.set_index('date')['daily_rf_rate']
            rf_daily = rf_daily.reindex(all_trading_days).fillna(method='ffill')
            returns_matrix = compute_return_matrix(df_quote, all_selected_stocks, all_trading_days, rf_daily)

            # 获取策略首个交易日 —— 所有组合均从这一天开始比较
            first_strat_date = drl_nav.index[0]  # 假设 drl_nav 的 index 已经是日期

            # 计算中证800基准净值
            bench_close = df_csi800.set_index('date')['close']
            # 直接用价格比，确保首日净值为 1，后续为相对比例
            bench_nav = bench_close.loc[first_strat_date:] / bench_close.loc[first_strat_date]
            # 绩效计算需要的日收益率，仍用 pct_change
            bench_ret = bench_nav.pct_change().dropna()
            print(f"[DEBUG] bench_nav.iloc[-1]: {bench_nav.iloc[-1]:.4f}")
            print(f"[DEBUG] (1+bench_ret).cumprod().iloc[-1]: {(1 + bench_ret).cumprod().iloc[-1]:.4f}")

            # # 计算每日湍流指数
            # turb_df = calc_turbulence_index(df_quote)
            # # 应用风险控制（测试不同阈值，选择最优或使用默认）
            # # 此处采用配置中的阈值分位数列表，可选择效果最佳的阈值
            # turb_with_signal = risk_control(turb_df, cfg.RISK_THRESHOLDS[1])  # 默认用95%分位数
            # logging.info("  ✓ 风险控制信号生成完成，阈值分位数：%.2f", cfg.RISK_THRESHOLDS[1])

            # 应用风控并计算绩效
            metrics, port_ret, port_nav = full_backtest(
                drl_weights=drl_weights,
                drl_nav=drl_nav,
                returns_matrix=returns_matrix,
                bench_ret=bench_ret,
                rf_daily=rf_daily,
                turb_df=None   # 风控已融入DRL结果，此处无需再传入
            )

            # 裁剪 已有序列 到 >= first_strat_date
            rf_daily = rf_daily.loc[first_strat_date:]

            # A新计算 EW、MV 基准（它们内部会从裁剪后的矩阵首日开始计算）
            # # 获取收益率矩阵中的股票列（不含CASH）
            # stock_cols = [c for c in returns_matrix.columns if c != 'CASH']

            # A1 生成与DRL策略一致的周度调仓日（同样只保留 start 之后的）
            all_trading_days = sorted(df_quote['date'].unique())
            trading_days_for_bench = [d for d in all_trading_days if d >= first_strat_date]
            _, weekly_rebal_dates = get_week_rebalance_dates(all_trading_days)

            # A2 按季度分组，得到每个季度对应的股票列表
            quarterly_stocks = (
                fnn_selection[fnn_selection['selected']]
                .groupby('quarter')['stock_code']
                .apply(list)
                .to_dict()
            )

            # A3 计算公平基准 (替换掉原来的 compute_ew_benchmark 和 compute_mv_benchmark)
            print("开始计算公平的EW和MV基准...")
            # ---- 生成选股结果的哈希，用于缓存验证 ----
            sel_df = fnn_selection[fnn_selection['selected']][['quarter', 'stock_code']]
            sel_hash = hashlib.md5(
                pd.util.hash_pandas_object(sel_df).values.tobytes()
            ).hexdigest()

            # ---- EW 组合 ----
            cache_ew = cfg.CACHE_EW_NAV
            cache_ew_hash = cache_ew + ".hash"
            need_compute_ew = True
            if os.path.exists(cache_ew) and os.path.exists(cache_ew_hash):
                with open(cache_ew_hash, 'r') as f:
                    stored_hash = f.read().strip()
                if stored_hash == sel_hash:
                    print("⚡ 从缓存加载 EW 基准净值...")
                    ew_nav = pd.read_pickle(cache_ew)
                    need_compute_ew = False

            if need_compute_ew:
                ew_nav = compute_ew_benchmark(
                    df_quote,
                    quarterly_stocks,
                    weekly_rebal_dates,  # 使用与策略相同的调仓频率
                    trading_days_for_bench  # 只包含 >= first_strat_date 的交易日
                )
                ew_nav.to_pickle(cache_ew)
                with open(cache_ew_hash, 'w') as f:
                    f.write(sel_hash)
                print("✅ EW 基准净值已计算并缓存")

            # ---- MV 组合 ----
            cache_mv = cfg.CACHE_MV_NAV
            cache_mv_hash = cache_mv + ".hash"
            need_compute_mv = True
            if os.path.exists(cache_mv) and os.path.exists(cache_mv_hash):
                with open(cache_mv_hash, 'r') as f:
                    stored_hash = f.read().strip()
                if stored_hash == sel_hash:
                    print("⚡ 从缓存加载 MV 基准净值...")
                    mv_nav = pd.read_pickle(cache_mv)
                    need_compute_mv = False

            if need_compute_mv:
                mv_nav = compute_mv_benchmark(
                    df_quote,
                    quarterly_stocks,
                    weekly_rebal_dates,  # 使用与策略相同的调仓频率
                    trading_days_for_bench
                )
                mv_nav.to_pickle(cache_mv)
                with open(cache_mv_hash, 'w') as f:
                    f.write(sel_hash)
                print("✅ MV 基准净值已计算并缓存")

            # 计算各基准的日收益率（用于绩效）
            ew_ret = ew_nav.pct_change().dropna()
            mv_ret = mv_nav.pct_change().dropna()

            # 对齐日期
            common_idx = port_ret.index.intersection(ew_ret.index).intersection(mv_ret.index).intersection(
                bench_ret.index).intersection(rf_daily.index)
            # 基于共同日期计算绩效
            ew_metrics = calc_performance(ew_ret.loc[common_idx], bench_ret.loc[common_idx], rf_daily.loc[common_idx])
            mv_metrics = calc_performance(mv_ret.loc[common_idx], bench_ret.loc[common_idx], rf_daily.loc[common_idx])
            # 基准指数也需要绩效（如果之前没存）
            # 基准指标独立计算，使用完整序列，避免因交集裁剪导致起点偏移
            bench_idx = bench_ret.index.intersection(rf_daily.index)
            bench_metrics = calc_performance(bench_ret.loc[bench_idx], bench_ret.loc[bench_idx],
                                             rf_daily.loc[bench_idx])  # 基准对自身的回归无意义，但可以展示APV等

            # ---- 将所有组合的绩效指标汇总并保存 ----
            all_metrics = {
                "策略": metrics,
                "等权(EW)": ew_metrics,
                "最小方差(MV)": mv_metrics,
                "中证800(期初=1)": bench_metrics
            }

            # 构建 DataFrame，行索引为指标名，列名为组合名
            df_all_metrics = pd.DataFrame(all_metrics)
            df_all_metrics.index.name = "指标"
            # 转置一下更直观：每行是一个组合，每列是指标
            df_all_metrics = df_all_metrics.T

            # 保存
            all_metrics_path = os.path.join(cfg.RESULT_PATH, "all_performance_metrics.csv")
            df_all_metrics.to_csv(all_metrics_path, encoding='utf-8-sig')
            logging.info("📊 全部绩效指标计算完成，已保存至 %s", all_metrics_path)
            for k, v in metrics.items():
                logging.info("  - %s: %.4f", k, v)
        except Exception as exc:
            logging.error("❌ 回测或绩效计算失败：%s", str(exc))
            raise

        # ======================== 7. 可视化图表生成 ========================
        print_section_header("步骤 7/7：生成结果图表")
        try:
            generate_all_plots(
                port_nav=port_nav,
                bench_nav=bench_nav,
                port_ret=port_ret,
                metric_dict=metrics,
                weights_df=drl_weights,
                rf_daily=rf_daily,
                ew_nav=ew_nav,
                mv_nav=mv_nav,
                ew_metrics=ew_metrics,
                mv_metrics=mv_metrics,
                bench_metrics=bench_metrics,
                bench_ret = bench_ret
            )
            logging.info("✅ 所有图表已生成，保存至 %s", cfg.RESULT_PATH)
        except Exception as exc:
            logging.error("❌ 可视化生成失败：%s", str(exc))
            raise

        # ======================== 完成 ========================
        print_section_header("✅ 全流程策略运行完成！")
        logging.info("📊 结果图表：%s", cfg.RESULT_PATH)
        logging.info("🤖 训练模型：%s", cfg.MODEL_PATH)
        logging.info("📝 日志文件：%s", cfg.LOG_PATH)
        logging.info("⏱️ 策略结束时间：%s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        # 正常结束，写入结束时间
        elapsed = time.time() - timer_start_time if timer_start_time is not None else 0.0
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        with open(timer_log_path, 'a', encoding='utf-8') as f:
            f.write("...计时结束\n")
            f.write(f"程序正常结束时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总运行时间：{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}\n")
    except KeyboardInterrupt:
        logging.warning("用户手动中断程序")
        print("进入 KeyboardInterrupt 处理")  # 控制台输出
        # 先停止计时器线程，避免并发写入
        timer_stop.set()
        if timer_thread is not None and timer_thread.is_alive():
            timer_thread.join(timeout=2)
        # 写入中断信息
        timer_log_path = os.path.join(cfg.LOG_PATH, "runtime_timer.log")
        print(f"写入文件路径: {timer_log_path}")  # 确认路径
        elapsed = time.time() - timer_start_time if timer_start_time is not None else 0.0
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        with open(timer_log_path, 'a', encoding='utf-8') as f:
            f.write("...计时中断\n")
            f.write(f"程序被用户中断时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"中断前运行时间：{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}\n")
            f.flush()  # 强制刷新到磁盘
        print("中断信息已写入")  # 确认写入完成
        raise
    except Exception as e:
        logging.critical("程序因未捕获异常而中断：%s", str(e), exc_info=True)
        print("进入 Exception 处理")  # 控制台输出
        # 先停止计时器线程，避免并发写入
        timer_stop.set()
        if timer_thread is not None and timer_thread.is_alive():
            timer_thread.join(timeout=2)
        # 写入异常信息
        timer_log_path = os.path.join(cfg.LOG_PATH, "runtime_timer.log")
        elapsed = time.time() - timer_start_time if timer_start_time is not None else 0.0
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        with open(timer_log_path, 'a', encoding='utf-8') as f:
            f.write("...计时中断\n")
            f.write(f"程序异常中断时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"错误类型：{type(e).__name__}\n")
            f.write(f"错误信息：{str(e)}\n")
            f.write(f"中断前运行时间：{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}\n")
            f.flush()  # 强制刷新到磁盘
        raise
    finally:
        timer_stop.set()
        if timer_thread is not None and timer_thread.is_alive():
            timer_thread.join(timeout=1)
        sys.stdout.write("\n")
        sys.stdout.flush()

if __name__ == "__main__":
        main()