"""
实测雨量计数据读取与处理工具
功能：从文件夹/子文件夹读取Excel降雨数据，自动补齐后保存到stgcn_rainfall.npy
"""

import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path

# 配置参数
TIME_STEP_MIN = 5          # 时间步长（分钟）
SEQ_LENGTH = 288           # 序列长度（24小时 * 12个5分钟）
RAINFALL_DIR = r"rainfall_data"  # 降雨数据根目录（可修改）
OUTPUT_PATH = r"stgcn/stgcn_rainfall.npy"  # 输出路径


def find_excel_files(root_dir):
  """递归查找所有子目录下的Excel文件"""
  patterns = ['*.xlsx', '*.xls']
  files = []
  for pattern in patterns:
    # 使用 ** 递归查找所有子目录
    search_pattern = os.path.join(root_dir, '**', pattern)
    found = glob.glob(search_pattern, recursive=True)
    files.extend(found)
    print(f"  查找模式: {search_pattern} -> 找到 {len(found)} 个文件")
  
  # 去重并排序
  files = sorted(list(set(files)))
  return files


def read_rainfall_excel(filepath, time_col=None, rain_col=None):
  """
  读取单个Excel文件的降雨数据

  参数:
      filepath: Excel文件路径
      time_col: 时间列名（None则自动检测）
      rain_col: 降雨量列名（None则自动检测）

  返回:
      pd.DataFrame: 包含时间和降雨量的数据
  """
  df = pd.read_excel(filepath)

  # 自动检测列名
  if time_col is None:
    # 尝试常见的时间列名
    for col in df.columns:
      if 'time' in col.lower() or 'date' in col.lower() or '时间' in col:
        time_col = col
        break
    if time_col is None:
      time_col = df.columns[0]  # 默认第一列

  if rain_col is None:
    # 尝试常见的降雨列名
    for col in df.columns:
      if 'rain' in col.lower() or 'precip' in col.lower() or '降雨' in col or '雨量' in col:
        rain_col = col
        break
    if rain_col is None:
      rain_col = df.columns[1]  # 默认第二列

  print(f"  读取文件: {os.path.basename(filepath)}")
  print(f"    时间列: {time_col}, 降雨列: {rain_col}")
  print(f"    原始数据行数: {len(df)}")

  # 提取数据
  result = pd.DataFrame()
  result['time'] = pd.to_datetime(df[time_col])
  result['rainfall'] = pd.to_numeric(df[rain_col], errors='coerce')

  return result


def resample_and_fill(df, target_length=SEQ_LENGTH, time_step_min=TIME_STEP_MIN):
  """
  重采样到固定时间步长并根据实际降雨时间补齐24小时

  参数:
      df: 包含time和rainfall列的DataFrame
      target_length: 目标序列长度
      time_step_min: 目标时间步长（分钟）

  返回:
      np.ndarray: 补齐后的降雨序列
  """
  if len(df) == 0:
    return np.zeros(target_length)

  df = df.set_index('time')
  df.index = df.index.floor(f'{time_step_min}min')

  # 获取实际降雨的开始和结束时间
  rain_start = df.index.min()
  rain_end = df.index.max()

  # 重采样到目标时间步长
  freq = f'{time_step_min}min'
  df_resampled = df.resample(freq).mean()
  df_resampled['rainfall'] = df_resampled['rainfall'].fillna(0.0)
  df_resampled['rainfall'] = df_resampled['rainfall'].clip(lower=0)

  # 创建完整的24小时时间序列（从当天00:00开始）
  day_start = rain_start.normalize()  # 当天00:00
  full_time_range = pd.date_range(start=day_start, periods=target_length, freq=freq)

  # 创建完整序列并填充
  full_series = pd.Series(0.0, index=full_time_range)

  # 将实际降雨数据放到正确位置
  for timestamp, value in df_resampled['rainfall'].items():
    if timestamp in full_series.index:
      full_series[timestamp] = value

  return full_series.values


def process_all_rainfall_files(root_dir, output_path):
  """
  处理所有降雨Excel文件并保存

  参数:
      root_dir: 降雨数据根目录
      output_path: 输出npy文件路径
  """
  print(f"=" * 60)
  print(f"实测雨量计数据处理工具")
  print(f"=" * 60)

  # 查找所有Excel文件
  excel_files = find_excel_files(root_dir)

  if len(excel_files) == 0:
    print(f"\n错误: 在 {root_dir} 目录下未找到任何Excel文件!")
    return

  print(f"\n找到 {len(excel_files)} 个Excel文件\n")

  # 处理每个文件
  rainfall_events = []
  failed_files = []

  for i, filepath in enumerate(excel_files, 1):
    print(f"[{i}/{len(excel_files)}]")
    try:
      # 读取Excel
      df = read_rainfall_excel(filepath)

      # 重采样并补齐
      rainfall_array = resample_and_fill(df)

      rainfall_events.append(rainfall_array)
      print(f"  ✓ 处理成功，序列长度: {len(rainfall_array)}")
      print(f"  最大降雨强度: {rainfall_array.max():.2f} mm/h")
      print(f"  总降雨量: {rainfall_array.sum() * TIME_STEP_MIN / 60:.2f} mm\n")

    except Exception as e:
      print(f"  ✗ 处理失败: {str(e)}\n")
      failed_files.append(filepath)

  # 转换为numpy数组
  if len(rainfall_events) > 0:
    rainfall_array = np.array(rainfall_events, dtype=np.float32)

    # 保存
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, rainfall_array)

    print(f"\n{'=' * 60}")
    print(f"处理完成!")
    print(f"  成功: {len(rainfall_events)} 个文件")
    print(f"  失败: {len(failed_files)} 个文件")
    print(f"  输出形状: {rainfall_array.shape}")
    print(f"  保存路径: {output_path}")
    print(f"{'=' * 60}")

    if failed_files:
      print(f"\n失败的文件:")
      for f in failed_files:
        print(f"  - {f}")
  else:
    print("\n错误: 没有成功处理任何文件!")


if __name__ == "__main__":
  # 使用示例
  # 修改这里的路径为你的实际降雨数据目录
  RAINFALL_DATA_DIR = r"d:\Code\Python\ai-swmm-model\2025"
  OUTPUT_FILE = r"d:\Code\Python\ai-swmm-model\stgcn\stgcn_rainfall.npy"

  process_all_rainfall_files(RAINFALL_DATA_DIR, OUTPUT_FILE)