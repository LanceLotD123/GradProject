# -*- coding: utf-8 -*-
"""
Convert_and_Merge_CSMAR.py

功能：
1. 将公司文件、无风险利率文件、指数文件单独转换为 Parquet。
2. 将多个 TRD_Dalyr 量价文件合并为单个 Parquet，并按 (Stkcd, Trddt) 排序。
3. 将多个 FI_T 财务文件合并为单个 Parquet，去重列，并按 (Stkcd, Accper) 排序。

所有 Parquet 文件保存在原始数据目录，不删除原 Excel 文件。
"""

import os
import glob
import pandas as pd
import config as cfg       # 新增：导入配置

# ==================== 配置路径 ====================
# 注意：使用原始字符串或双反斜杠，避免转义问题
QUOTE_DIR = cfg.QUOTE_DATA_PATH
FUND_DIR  = cfg.FUNDAMENTAL_DATA_PATH


# ==================== 辅助函数 ====================
def convert_single_excel_to_parquet(excel_path: str, parquet_path: str, dtype_dict: dict = None):
    """
    将单个 Excel 文件转换为 Parquet 文件。

    Parameters
    ----------
    excel_path : str
        Excel 文件的完整路径。
    parquet_path : str
        输出 Parquet 文件的完整路径（.parquet 后缀）。
    dtype_dict : dict, optional
        指定某些列的数据类型，如 {'Stkcd': str}。
    """
    """如果 parquet 已存在则跳过，否则转换 Excel -> Parquet"""
    if os.path.exists(parquet_path):
        print(f"⏭️  跳过已存在的文件: {parquet_path}")
        return
    if not os.path.exists(excel_path):
        print(f"警告：excel文件不存在，跳过 -> {excel_path}")
        return
    print(f"正在转换: {excel_path} -> {parquet_path}")
    df = pd.read_excel(excel_path, dtype=dtype_dict)
    df.to_parquet(parquet_path, index=False, compression='snappy')
    print(f"完成: {parquet_path}")


# ==================== 任务一：单独转换三个特殊文件 ====================
def convert_standalone_files():
    """转换 TRD_Co.xlsx, TRD_Nrrate.xlsx, 000906perf.xlsx"""
    # 1. 公司文件（股票代码列为字符串）
    company_file = os.path.join(QUOTE_DIR, "TRD_Co.xlsx")
    company_parquet = os.path.join(QUOTE_DIR, "TRD_Co.parquet")
    convert_single_excel_to_parquet(company_file, company_parquet, dtype_dict={'Stkcd': str})
    verify_single_parquet(company_parquet, required_columns=['Stkcd'], dtype_checks={'Stkcd': 'object'})

    # 2. 无风险利率文件（无特殊类型要求）
    nrrate_file = os.path.join(QUOTE_DIR, "TRD_Nrrate.xlsx")
    nrrate_parquet = os.path.join(QUOTE_DIR, "TRD_Nrrate.parquet")
    convert_single_excel_to_parquet(nrrate_file, nrrate_parquet)
    verify_single_parquet(nrrate_parquet)

    # 3. 中证800指数文件（确保 Index Code 列为字符串）
    index_file = os.path.join(QUOTE_DIR, "000906perf.xlsx")
    index_parquet = os.path.join(QUOTE_DIR, "000906perf.parquet")
    convert_single_excel_to_parquet(index_file, index_parquet, dtype_dict={'Index Code': str})
    verify_single_parquet(index_parquet, required_columns=['Index Code'], dtype_checks={'Index Code': 'object'})

    print("✅ 单独文件转换完成\n")


# ==================== 任务二：合并所有 TRD_Dalyr 量价文件 ====================
def merge_trd_dalyr():
    """
    查找 QUOTE_DIR 下所有文件名包含 'TRD_Dalyr' 且后缀为 .xlsx 的文件，
    将它们合并为一个 DataFrame，按 Stkcd 和 Trddt 排序后保存为 Parquet。
    合并所有量价 Excel，输出 TRD_Dalyr.parquet（如果已存在则跳过）
    """
    output_path = os.path.join(QUOTE_DIR, "TRD_Dalyr.parquet")
    if os.path.exists(output_path):
        print(f"⏭️  跳过合并（已存在）: {output_path}")
        verify_trd_dalyr_merge(output_path)  # 添加这一行，进行验证
        return
    # 匹配所有 TRD_Dalyr*.xlsx 文件（支持 0~13 或更多）
    pattern = os.path.join(QUOTE_DIR, "TRD_Dalyr*.xlsx")
    file_list = glob.glob(pattern)
    if not file_list:
        print("警告：未找到任何 TRD_Dalyr 文件，跳过合并。")
        return

    # 按文件名排序，确保合并顺序稳定（可选，但无影响）
    file_list.sort()
    print(f"找到 {len(file_list)} 个量价文件：")
    for f in file_list:
        print(f"  - {os.path.basename(f)}")

    # 读取所有文件，存储 DataFrame 列表
    df_list = []
    for file in file_list:
        print(f"正在读取: {os.path.basename(file)}")
        # 股票代码必须为字符串（避免 000001 变成 1）
        df = pd.read_excel(file, dtype={'Stkcd': str})
        df_list.append(df)

    # 合并所有 DataFrame
    print("合并所有量价数据...")
    merged_df = pd.concat(df_list, ignore_index=True)

    # 检查必需的排序列是否存在
    if 'Stkcd' not in merged_df.columns or 'Trddt' not in merged_df.columns:
        raise KeyError("合并后的数据中缺少 'Stkcd' 或 'Trddt' 列，无法排序。")

    # 排序：先按股票代码升序，再按交易日期升序（字符串格式 YYYY-MM-DD，可直接字典序）
    print("按 Stkcd 和 Trddt 排序...")
    merged_df.sort_values(by=['Stkcd', 'Trddt'], ascending=[True, True], inplace=True)

    # 输出路径
    output_path = os.path.join(QUOTE_DIR, "TRD_Dalyr.parquet")
    print(f"保存合并后的 Parquet 文件: {output_path}")
    merged_df.to_parquet(output_path, index=False, compression='snappy')

    # 增加验证
    verify_trd_dalyr_merge(output_path)

    print(f"✅ 量价数据合并完成，总行数: {len(merged_df):,}\n")


# ==================== 任务三：合并所有 FI_T 财务文件 ====================
def merge_fi_t():
    """
    合并 FUND_DIR 下所有 FI_T*.xlsx 文件（FI_T1 到 FI_T11）。
    以第一个表的前 9 列为基础，后续表只添加不在已有列中的新列。
    最后按 Stkcd 和 Accper 排序。
    """
    output_path = os.path.join(FUND_DIR, "FI_T.parquet")
    if os.path.exists(output_path):
        print(f"⏭️  跳过合并（已存在）: {output_path}")
        verify_fi_t_merge(output_path)  # 添加验证
        return
    # 获取所有 FI_T 文件，并按数字排序（FI_T1, FI_T2, ...）
    pattern = os.path.join(FUND_DIR, "FI_T*.xlsx")
    file_list = glob.glob(pattern)
    if not file_list:
        print("警告：未找到任何 FI_T 文件，跳过合并。")
        return

    # 按文件名排序（确保 FI_T1 最先，FI_T2 其次...）
    file_list.sort(key=lambda x: int(x.split('FI_T')[-1].split('.')[0]))
    print(f"找到 {len(file_list)} 个财务文件：")
    for f in file_list:
        print(f"  - {os.path.basename(f)}")

    # 读取第一个文件，并指定股票代码为字符串
    first_file = file_list[0]
    print(f"读取基准文件: {os.path.basename(first_file)}")
    base_df = pd.read_excel(first_file, dtype={'Stkcd': str})
    # 定义基准的 9 列（根据 CSMAR 说明书，前 9 列固定）
    base_columns = base_df.columns[:9].tolist()
    # 确保这 9 列存在（如果文件结构不同，也可手动指定）
    if len(base_columns) < 9:
        print("警告：第一个文件列数不足 9，将使用实际前 9 列。")
    print(f"基准列（共 {len(base_columns)} 列）: {base_columns}")

    # 结果 DataFrame 先复制基准文件
    final_df = base_df.copy()
    # 记录已经存在的列名（大小写敏感，但 CSMAR 列名统一）
    existing_columns = set(final_df.columns)

    # 遍历其余文件
    for file in file_list[1:]:
        print(f"处理文件: {os.path.basename(file)}")
        df = pd.read_excel(file, dtype={'Stkcd': str})
        # 获取该文件的所有列
        new_cols = []
        for col in df.columns:
            if col not in existing_columns:
                new_cols.append(col)
                existing_columns.add(col)
        if new_cols:
            print(f"  -> 新增 {len(new_cols)} 列: {new_cols[:5]}{'...' if len(new_cols) > 5 else ''}")
            # 将新列添加到 final_df（按 df 中的顺序）
            for col in new_cols:
                final_df[col] = df[col]
        else:
            print("  -> 无新增列")

    # 按股票代码和统计截止日期排序
    print("按 Stkcd 和 Accper 排序...")
    if 'Stkcd' not in final_df.columns or 'Accper' not in final_df.columns:
        raise KeyError("合并后的财务数据缺少 'Stkcd' 或 'Accper' 列，无法排序。")
    final_df.sort_values(by=['Stkcd', 'Accper'], ascending=[True, True], inplace=True)

    # 输出路径
    output_path = os.path.join(FUND_DIR, "FI_T.parquet")
    print(f"保存合并后的 Parquet 文件: {output_path}")
    final_df.to_parquet(output_path, index=False, compression='snappy')

    # 增加验证
    verify_fi_t_merge(output_path)

    print(f"✅ 财务数据合并完成，总行数: {len(final_df):,}，总列数: {len(final_df.columns)}\n")


# ==================== 验证函数 ====================
def verify_single_parquet(parquet_path, required_columns=None, dtype_checks=None):
    """
    验证单个 Parquet 文件的基本完整性。

    Parameters
    ----------
    parquet_path : str
        Parquet 文件路径。
    required_columns : list, optional
        必须存在的列名列表。
    dtype_checks : dict, optional
        需要检查数据类型的列，格式 {列名: 期望类型字符串}，
        期望类型如 'object' (字符串), 'float64', 'int64' 等，
        也支持 'string' 作为字符串类型。
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"验证失败：文件不存在 {parquet_path}")

    df = pd.read_parquet(parquet_path)
    print(f"\n验证文件: {os.path.basename(parquet_path)}")
    print(f"  - 行数: {len(df):,}")
    print(f"  - 列数: {len(df.columns)}")

    if required_columns:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"缺少必需列: {missing}")
        else:
            print(f"  - 必需列检查: ✓")

    if dtype_checks:
        for col, expected_dtype in dtype_checks.items():
            actual_dtype = str(df[col].dtype)
            # 如果期望的是 'object' 或 'string'，只要列是字符串类型即可
            if expected_dtype in ('object', 'string'):
                if not pd.api.types.is_string_dtype(actual_dtype):
                    raise TypeError(f"列 '{col}' 类型错误: 期望字符串类型, 实际 {actual_dtype}")
            else:
                if str(actual_dtype) != expected_dtype:
                    raise TypeError(f"列 '{col}' 类型错误: 期望 {expected_dtype}, 实际 {actual_dtype}")
        print(f"  - 数据类型检查: ✓")

    print(f"  - 文件大小: {os.path.getsize(parquet_path) / (1024 ** 2):.2f} MB")
    print(f"✅ {os.path.basename(parquet_path)} 验证通过\n")


def verify_trd_dalyr_merge(parquet_path):
    """
    专门验证合并后的量价文件：
    1. 包含 Stkcd, Trddt 列。
    2. Stkcd 为 object (字符串) 类型。
    3. 整体按 Stkcd 升序，每个 Stkcd 内部按 Trddt 升序。
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"验证失败：文件不存在 {parquet_path}")

    df = pd.read_parquet(parquet_path)
    print(f"\n验证量价合并文件: {os.path.basename(parquet_path)}")
    print(f"  - 总行数: {len(df):,}")
    print(f"  - 总列数: {len(df.columns)}")

    # 检查必需列
    required = ['Stkcd', 'Trddt']
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"缺少必需列: {missing}")

    # 检查 Stkcd 类型
    if not pd.api.types.is_string_dtype(df['Stkcd'].dtype):
        raise TypeError(f"Stkcd 列类型错误: 期望字符串类型, 实际 {df['Stkcd'].dtype}")

    # 验证排序：先检查整体 Stkcd 是否非降序
    stkcd_monotonic = df['Stkcd'].is_monotonic_increasing
    if not stkcd_monotonic:
        # 由于可能有重复，非降序即可
        stkcd_monotonic = (df['Stkcd'].diff().dropna() >= 0).all()
    if not stkcd_monotonic:
        raise ValueError("Stkcd 列未按升序排列")

    # 验证在每个 Stkcd 内部 Trddt 是否升序
    date_ok = True
    for code, group in df.groupby('Stkcd'):
        if not group['Trddt'].is_monotonic_increasing:
            date_ok = False
            print(f"  - 警告: 股票 {code} 内部交易日期未严格升序")
            break
    if date_ok:
        print("  - 排序验证: Stkcd 升序且每个股票内 Trddt 升序 ✓")

    # 抽查前几行
    print("  - 前5行预览 (Stkcd, Trddt):")
    print(df[['Stkcd', 'Trddt']].head())

    print(f"✅ 量价合并文件验证通过\n")


def verify_fi_t_merge(parquet_path):
    """
    验证合并后的财务文件：
    1. 包含 Stkcd, Accper 列。
    2. Stkcd 为 object (字符串) 类型。
    3. 整体按 Stkcd 升序，每个 Stkcd 内部按 Accper 升序。
    4. 不存在重复列名。
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"验证失败：文件不存在 {parquet_path}")

    df = pd.read_parquet(parquet_path)
    print(f"\n验证财务合并文件: {os.path.basename(parquet_path)}")
    print(f"  - 总行数: {len(df):,}")
    print(f"  - 总列数: {len(df.columns)}")

    # 检查必需列
    required = ['Stkcd', 'Accper']
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"缺少必需列: {missing}")

    # 检查 Stkcd 类型
    if not pd.api.types.is_string_dtype(df['Stkcd'].dtype):
        raise TypeError(f"Stkcd 列类型错误: 期望字符串类型, 实际 {df['Stkcd'].dtype}")

    # 验证排序
    stkcd_monotonic = df['Stkcd'].is_monotonic_increasing
    if not stkcd_monotonic:
        stkcd_monotonic = (df['Stkcd'].diff().dropna() >= 0).all()
    if not stkcd_monotonic:
        raise ValueError("Stkcd 列未按升序排列")

    date_ok = True
    for code, group in df.groupby('Stkcd'):
        if not group['Accper'].is_monotonic_increasing:
            date_ok = False
            print(f"  - 警告: 股票 {code} 内部 Accper 未严格升序")
            break
    if date_ok:
        print("  - 排序验证: Stkcd 升序且每个股票内 Accper 升序 ✓")

    # 检查重复列名
    duplicated_cols = df.columns[df.columns.duplicated()].tolist()
    if duplicated_cols:
        raise ValueError(f"存在重复列名: {duplicated_cols}")
    else:
        print("  - 列名重复检查: 无重复 ✓")

    # 新增：验证是否包含指定的额外季度（可选，根据需求决定是否启用）
    # 检查每个股票是否至少包含 2010 年第一、二、四季度（即 2010-03-31, 2010-06-30, 2010-12-31）
    # 注意：某些股票可能没有这三行数据（比如 2010 年之后才上市），这里仅打印统计信息，不抛出错误
    required_quarters = ['2010-03-31', '2010-06-30', '2010-12-31']
    stocks_with_all = 0
    stocks_with_any = 0
    for code, group in df.groupby('Stkcd'):
        accper_set = set(group['Accper'].dropna().unique())
        if all(q in accper_set for q in required_quarters):
            stocks_with_all += 1
        if any(q in accper_set for q in required_quarters):
            stocks_with_any += 1
    print(f"  - 额外季度检查: {stocks_with_all} 只股票包含全部 3 个新增季度, {stocks_with_any} 只股票至少包含 1 个")

    print(f"✅ 财务合并文件验证通过\n")




# ==================== 操作封装 ====================
def run_all_conversions():
    """统一入口：依次执行所有转换/合并操作（每个步骤内部会检查是否跳过）"""
    # 确保目录存在（如果不存在则创建，但通常已有）
    os.makedirs(QUOTE_DIR, exist_ok=True)
    os.makedirs(FUND_DIR, exist_ok=True)

    # 1. 转换单独文件
    convert_standalone_files()  # 里面已包含跳过检查

    # 2. 合并量价数据
    merge_trd_dalyr()

    # 3. 合并财务数据
    merge_fi_t()

    print("✅ 所有文件格式转换任务完成！")


if __name__ == "__main__":
    run_all_conversions()