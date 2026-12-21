"""
实测雨量计单场降雨数据读取工具
功能：读取单个Excel降雨数据，处理后保存到stgcn_test_rainfall.npy
"""

import os
import numpy as np
import pandas as pd

# 配置参数
TIME_STEP_MIN = 5          # 时间步长（分钟）
SEQ_LENGTH = 288           # 序列长度（24小时 * 12个5分钟）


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
    for col in df.columns:
      if 'time' in col.lower() or 'date' in col.lower() or '时间' in col:
        time_col = col
        break
    if time_col is None:
      time_col = df.columns[0]

  if rain_col is None:
    for col in df.columns:
      if 'rain' in col.lower() or 'precip' in col.lower() or '降雨' in col or '雨量' in col:
        rain_col = col
        break
    if rain_col is None:
      rain_col = df.columns[1]

  print(f"读取文件: {os.path.basename(filepath)}")
  print(f"  时间列: {time_col}, 降雨列: {rain_col}")
  print(f"  原始数据行数: {len(df)}")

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

  # 创建完整的24小时时间序列（以降雨开始时刻为基准，往前预留30分钟）
  window_start = rain_start - pd.Timedelta(minutes=30)
  full_time_range = pd.date_range(start=window_start, periods=target_length, freq=freq)

  # 创建完整序列并填充
  full_series = pd.Series(0.0, index=full_time_range)

  # 将实际降雨数据放到正确位置
  for timestamp, value in df_resampled['rainfall'].items():
    if timestamp in full_series.index:
      full_series[timestamp] = value

  print(f"  实际降雨范围: {rain_start} ~ {rain_end}")
  print(f"  24小时范围: {window_start} ~ {window_start + pd.Timedelta(hours=24)}")

  return {
    'rainfall': full_series.values,
    'start_time': window_start,
    'end_time': window_start + pd.Timedelta(hours=24)
  }


def process_single_rainfall_file(filepath, output_path):
  """
  处理单个降雨Excel文件并保存为测试数据

  参数:
      filepath: Excel文件路径
      output_path: 输出npy文件路径
  """
  print("=" * 60)
  print("实测雨量计单场降雨数据处理工具")
  print("=" * 60)

  if not os.path.exists(filepath):
    print(f"\n错误: 文件不存在 - {filepath}")
    return

  try:
    df = read_rainfall_excel(filepath)
    result_dict = resample_and_fill(df)
    rainfall_array = result_dict['rainfall']

    print(f"\n✓ 处理成功")
    print(f"  序列长度: {len(rainfall_array)}")
    print(f"  开始时间: {result_dict['start_time']}")
    print(f"  结束时间: {result_dict['end_time']}")
    print(f"  最大降雨强度: {rainfall_array.max():.2f} mm/h")
    print(f"  总降雨量: {rainfall_array.sum() * TIME_STEP_MIN / 60:.2f} mm")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 将降雨序列和时间信息一起保存到同一个文件
    save_data = {
      'rainfall': rainfall_array.astype(np.float32),
      'time_info': { 
        'start_time': str(result_dict['start_time']),
        'end_time': str(result_dict['end_time']),
      },
      'time_step_min': TIME_STEP_MIN,
      'sequence_length': len(rainfall_array)
    }
    np.save(output_path, save_data)

    print(f"\n  保存路径: {output_path}")
    print(f"  保存形状: {rainfall_array.shape}")
    print("=" * 60)

  except Exception as e:
    print(f"\n✗ 处理失败: {str(e)}")


if __name__ == "__main__":
  # 获取当前脚本所在目录
  BASE_DIR = os.path.dirname(os.path.abspath(__file__))
  PROJECT_DIR = os.path.dirname(BASE_DIR)
  
  EXCEL_FILE = os.path.join(PROJECT_DIR, "tests", "Y144_event_010_20240809_1221_to_20240809_2321.xlsx")
  OUTPUT_FILE = os.path.join(BASE_DIR, "stgcn_test_rainfall.npy")

  process_single_rainfall_file(EXCEL_FILE, OUTPUT_FILE)