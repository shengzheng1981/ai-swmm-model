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
  以降雨开始时刻为基准，往前预留半小时，截取固定长度的降雨序列

  参数:
      df: 包含time和rainfall列的DataFrame
      target_length: 目标序列长度
      time_step_min: 目标时间步长（分钟）

  返回:
      dict: {
        'rainfall': np.ndarray - 补齐后的降雨序列,
        'start_time': pd.Timestamp - 序列开始时间,
        'end_time': pd.Timestamp - 序列结束时间,
        'rain_start_time': pd.Timestamp - 实际降雨开始时间,
        'rain_end_time': pd.Timestamp - 实际降雨结束时间
      }
  """
  if len(df) == 0:
    return {
      'rainfall': np.zeros(target_length),
      'start_time': None,
      'end_time': None
    }

  df = df.set_index('time')
  df.index = df.index.floor(f'{time_step_min}min')

  # 重采样到目标时间步长
  freq = f'{time_step_min}min'
  df_resampled = df.resample(freq).mean()
  df_resampled['rainfall'] = df_resampled['rainfall'].fillna(0.0)
  df_resampled['rainfall'] = df_resampled['rainfall'].clip(lower=0)

  # 找到降雨开始时间
  rain_start = df_resampled['rainfall'][df_resampled['rainfall'] > 0].index.min()
  
  # 降雨开始时间往前预留半小时（6个5分钟）
  pre_buffer = 30 // time_step_min  # 30分钟 / 5分钟 = 6个时间步
  window_start = rain_start - pd.Timedelta(minutes=pre_buffer * time_step_min)
  window_end = window_start + pd.Timedelta(minutes=target_length * time_step_min)

  # 创建时间窗口
  full_time_range = pd.date_range(start=window_start, periods=target_length, freq=freq)
  full_series = pd.Series(0.0, index=full_time_range)

  # 填充实际降雨数据
  for timestamp, value in df_resampled['rainfall'].items():
    if timestamp in full_series.index:
      full_series[timestamp] = value

  return {
    'rainfall': full_series.values,
    'start_time': window_start,
    'end_time': window_end
  }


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
  time_info_list = []
  failed_files = []

  for i, filepath in enumerate(excel_files, 1):
    print(f"[{i}/{len(excel_files)}]")
    try:
      # 读取Excel
      df = read_rainfall_excel(filepath)

      # 重采样并补齐
      result_dict = resample_and_fill(df)
      rainfall_array = result_dict['rainfall']

      rainfall_events.append(rainfall_array)
      
      # 保存时间信息
      time_info_list.append({
        'start_time': str(result_dict['start_time']),
        'end_time': str(result_dict['end_time'])
      })
      
      print(f"  ✓ 处理成功，序列长度: {len(rainfall_array)}")
      print(f"  起止时间: {result_dict['start_time']} ~ {result_dict['end_time']}")
      print(f"  最大降雨强度: {rainfall_array.max():.2f} mm/h")
      print(f"  总降雨量: {rainfall_array.sum() * TIME_STEP_MIN / 60:.2f} mm\n")

    except Exception as e:
      print(f"  ✗ 处理失败: {str(e)}\n")
      failed_files.append(filepath)

  # 转换为numpy数组
  if len(rainfall_events) > 0:
    rainfall_array = np.array(rainfall_events, dtype=np.float32)

    # 将降雨数据和时间信息一起保存
    save_data = {
      'rainfall': rainfall_array,
      'time_info': time_info_list,
      'time_step_min': TIME_STEP_MIN,
      'sequence_length': SEQ_LENGTH
    }
    
    # 保存
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, save_data)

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
  # 获取当前脚本所在目录
  BASE_DIR = os.path.dirname(os.path.abspath(__file__))
  PROJECT_DIR = os.path.dirname(BASE_DIR)
  
  RAINFALL_DATA_DIR = os.path.join(PROJECT_DIR, "2025")
  OUTPUT_FILE = os.path.join(BASE_DIR, "stgcn_rainfall.npy")

  process_all_rainfall_files(RAINFALL_DATA_DIR, OUTPUT_FILE)