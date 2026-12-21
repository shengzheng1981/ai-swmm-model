import os
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from swmm import SWMMSimulator, RainfallGenerator
from stgcn import STGCNDataset, get_stgcn_dir
from datetime import datetime
from typing import List, Dict
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]

def get_output_dir():
    """获取 output 目录（兼容开发和打包环境）"""
    if getattr(sys, "frozen", False):
        # 打包后：返回 exe 所在目录下的 output 子目录
        return os.path.join(os.path.dirname(sys.executable), "output")
    # 开发环境：返回当前文件所在目录
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")

def save_data_to_csv(input: str, output: str):
    stgcn_dir = get_stgcn_dir()
    data = np.load(os.path.join(stgcn_dir, input))
    print(f"数据形状: {data.shape}")
    
    """将数据保存为 CSV 文件"""
    output_dir = get_output_dir()
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, output) 
    np.savetxt(filepath, data, fmt="%.6f", delimiter=",", comments="")
    print(f"已保存数据到 {filepath}")

def save_graph_to_csv(input: str, output: str):
    stgcn_dir = get_stgcn_dir()
    graph_data = np.load(os.path.join(stgcn_dir, input))
    
    # 查看包含哪些数组
    print("npz 文件包含的数组:")
    for key in graph_data.keys():
        print(f"  {key}: {graph_data[key].shape}")

    # 保存邻接矩阵为 CSV
    adj = graph_data['adjacency']
    output_dir = get_output_dir()
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, output)
    np.savetxt(filepath, adj, fmt="%.6f", delimiter=",", comments="")
    print(f"已保存邻接矩阵到 {filepath}")

if __name__ == "__main__":
    try:
        # print("\n=== 创建数据集 ===")
        # simulator = SWMMSimulator(template_inp_path='template.inp')
        # dataset = STGCNDataset(
        #     n_events=100,
        #     seq_length=288,
        #     time_step_min=5,
        #     swmm_simulator=simulator,
        #     dwf_enabled=True  # 启用DWF数据
        # )

        # save_data_to_csv("stgcn_rainfall.npy", "stgcn_rainfall.csv")
        # save_data_to_csv("stgcn_water_level.npy", "stgcn_water_level.csv")
        # save_data_to_csv("stgcn_dwf.npy", "stgcn_dwf.csv")
        # save_graph_to_csv("stgcn_graph.npz", "stgcn_graph_adjacency.csv")
        save_data_to_csv("stgcn_test_rainfall.npy", "stgcn_test_rainfall.csv")
        save_data_to_csv("stgcn_test_water_level.npy", "stgcn_test_water_level.csv")

    except Exception as e:
        print(f"\n=== 训练出错: {e} ===")
        import traceback
        traceback.print_exc()