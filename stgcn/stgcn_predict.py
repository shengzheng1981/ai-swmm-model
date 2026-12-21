from datetime import datetime

import torch
import numpy as np
import matplotlib.pyplot as plt
import math
import os
import sys

# 只在当前文件作为主程序运行时添加根路径
if __name__ == "__main__":
    # 项目根目录 project
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 插入到sys.path最前面，优先从根目录查找包，屏蔽sys.path[0]干扰
    sys.path.insert(0, BASE_DIR)

from stgcn.stgcn_model import STGCNModel
from stgcn.stgcn_dataset import STGCNDataset, STGCNDataLoader

from swmm import SWMMSimulator, RainfallGenerator

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
OUTPUT_TYPE = 'node'
# OUTPUT_VARIABLE = 'flooding'
# OUTPUT_VARIABLE_LABEL = '溢流'
# OUTPUT_VARIABLE_UNIT = 'm3/s'
OUTPUT_VARIABLE = 'depth'
OUTPUT_VARIABLE_LABEL = '水深'
OUTPUT_VARIABLE_UNIT = 'm'

DWF_ENABLED = False

MONITOR_NODES = ['SN_013', 'SN_035']
# MONITOR_NODES = []
# MONITOR_NODES = ['J207', 'J124', 'J16', 'J15', 'J2']
MONITOR_USE_SIMULATED = True

# 关键节点列表（子图训练：只保存和训练这些节点）
# KEY_NODES = ['SN_001', 'SN_032', 'SN_031', 'SN_030',
#              'SN_029', 'SN_028', 'SN_027', 'SN_026',
#              'SN_017', 'SN_016', 'SN_015', 'SN_014',
#              'SN_013', 'SN_012', 'SN_033', 'SN_035']
KEY_NODES = ['SN_001', 'SN_032', 'SN_031', 'SN_030',
             'SN_029', 'SN_028', 'SN_027', 'SN_026',
             'SN_017', 'SN_016', 'SN_013', 'SN_035',
             'SN_022', 'SN_045', 'SN_040', 'SN_020']
# 关键节点包含: 主干管枢纽节点 + 监测节点 + 溢流点区域节点
# KEY_NODES = ['J207', 'J124', 'J16', 'J15', 'J2',
#               'J111', 'J333', 'J340', 'J155', 'J36', 'J71', 
#               'J58', 'J69', 'J110', 'J161', 'J256'
#              ]
# 添加NSE计算函数
def calculate_nse(true_values, pred_values):
    """计算纳什效率系数 (NSE)"""
    true_mean = np.mean(true_values)
    numerator = np.sum((true_values - pred_values) ** 2)
    denominator = np.sum((true_values - true_mean) ** 2)
    
    if denominator == 0:
        return 1.0 if numerator == 0 else -np.inf
    
    return 1 - (numerator / denominator)

def get_test_rainfall(dataset, save_path="stgcn_test_rainfall.npy"):
    """
    获取测试降雨数据（优先从磁盘加载）
    
    Args:
        dataset: STGCNDataset实例
        save_path: 测试数据保存路径
    
    Returns:
        tuple: (test_rainfall, time_info)
            - test_rainfall: 测试降雨序列
            - time_info: 时间信息字典
    """
    stgcn_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(stgcn_dir, save_path)
    
    if os.path.exists(full_path):
        print(f"加载已保存的测试降雨数据: {full_path}")
        data = np.load(full_path, allow_pickle=True).item()
        test_rainfall = data['rainfall']
        time_info = data.get('time_info', {})
        if isinstance(time_info, list) and len(time_info) > 0:
            time_info = time_info[0]
    else:
        print("生成新的测试降雨数据...")
        rg = RainfallGenerator(time_step_min=dataset.time_step_min)
        test_rainfall = rg.generate_random_rainfall_event(
            seq_length=dataset.seq_length,
            min_duration=2,
            max_duration=4,
            rain_type='chicago'
        )
        # 默认时间信息
        time_info = {
            'start_time': '01/01/2026 00:00:00',
            'end_time': '01/02/2026 00:00:00'
        }
        # 保存测试数据
        save_data = {
            'rainfall': test_rainfall,
            'time_info': time_info,
            'time_step_min': dataset.time_step_min,
            'sequence_length': dataset.seq_length
        }
        np.save(full_path, save_data)
        print(f"测试降雨数据已保存: {full_path}")
    
    return test_rainfall, time_info

def get_test_output(dataset, test_rainfall, save_path="stgcn_test_output.npy"):
    """
    获取测试降雨的SWMM模拟结果（优先从磁盘加载）
    
    Args:
        dataset: STGCNDataset实例
        test_rainfall: 测试降雨序列
        save_path: 输出结果保存路径
    
    Returns:
        dict: SWMM模拟结果
    """
    stgcn_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(stgcn_dir, save_path)
    
    if os.path.exists(full_path):
        print(f"加载已保存的测试模拟结果: {full_path}")
        data = np.load(full_path, allow_pickle=True).item()
        return data
    
    return None

def save_test_output(result, test_rainfall, rainfall_time_info, save_path="stgcn_test_output.npy"):
    """
    保存测试降雨的SWMM模拟结果
    
    Args:
        result: SWMM模拟结果
        test_rainfall: 测试降雨序列
        rainfall_time_info: 降雨时间信息
        save_path: 输出结果保存路径
    """
    stgcn_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(stgcn_dir, save_path)
    
    save_data = {
        'values': result['values'],
        'node_names': result.get('node_names', []),
        'timestamps': result.get('timestamps', []),
        'rainfall': test_rainfall,
        'rainfall_time_info': rainfall_time_info,
        'variable': result.get('variable', 'flooding')
    }
    
    np.save(full_path, save_data)
    print(f"测试模拟结果已保存: {full_path}")

def get_test_dwf(dataset, save_path="stgcn_dwf.npy"):
    """
    获取测试DWF数据（优先从磁盘加载）
    
    Args:
        dataset: STGCNDataset实例
        save_path: DWF数据保存路径
    
    Returns:
        test_dwf: 测试DWF序列 (num_nodes, seq_length)
    """
    stgcn_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(stgcn_dir, save_path)
    
    if os.path.exists(full_path):
        print(f"加载已保存的测试DWF数据: {full_path}")
        test_dwf = np.load(full_path)
    else:
        test_dwf = None
    
    return test_dwf

def predict_stgcn(target_node_names=None):
    """
    预测指定节点的OUTPUT_VARIABLE并与SWMM模拟结果对比
    
    Args:
        target_node_names: 要预测的节点名称列表，默认为前5个节点
    """
    seq_length = 288
    time_step_min = 5
    
    hidden_dim = 64
    num_layers = 3
    K = 3
    kernel_size = 3
    dropout = 0.3
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据集
    dataset = STGCNDataset(
        n_events=1,
        seq_length=seq_length,
        time_step_min=time_step_min,
        output_type=OUTPUT_TYPE,
        output_variable=OUTPUT_VARIABLE,
        dwf_enabled=DWF_ENABLED,
        monitor_nodes=MONITOR_NODES,
        key_nodes=KEY_NODES,  # 关键节点（必须与训练时一致）
    )
    num_nodes = dataset.num_nodes
    adj = dataset.adj_tensor.to(device)
    edge_features = dataset.edge_features.to(device)
    node_features = dataset.node_features.to(device)
    
    # 设置目标节点（默认前5个），最多展示16个节点
    if target_node_names is None:
        target_node_names = dataset.node_names[:16]
    else:
        target_node_names = target_node_names[:16]
    
    # 获取目标节点索引
    target_node_indices = [dataset.node_names.index(name) for name in target_node_names]
    
    print(f"预测节点: {target_node_names}")
    
    # 创建模型
    model = STGCNModel(
        num_nodes=num_nodes,
        input_dim=dataset.input_dim,
        output_dim=1,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        K=K,
        kernel_size=kernel_size,
        node_feat_dim=dataset.node_feat_dim,
        dropout=dropout
    ).to(device)
    
    stgcn_dir = os.path.dirname(os.path.abspath(__file__))
    model.load_state_dict(torch.load(os.path.join(stgcn_dir, "stgcn_model.pth"), map_location="cpu"))
    model.eval()
    
    # 生成测试降雨
    print("生成测试降雨...")
    test_rainfall, rainfall_time_info = get_test_rainfall(dataset)
    print("生成测试DWF...")
    test_dwf = get_test_dwf(dataset)
    # 尝试加载已保存的模拟结果
    swmm_results = get_test_output(dataset, test_rainfall)
    
    if swmm_results is None:
        # 没有缓存，运行SWMM模拟
        print("运行SWMM模拟...")
        simulator = SWMMSimulator(output_type=OUTPUT_TYPE, output_variable=OUTPUT_VARIABLE)
        
        # 解析降雨开始时间
        start_datetime = None
        if rainfall_time_info.get('start_time'):
            for fmt in ['%Y-%m-%d %H:%M:%S', '%m/%d/%Y %H:%M:%S']:
                try:
                    start_datetime = datetime.strptime(rainfall_time_info['start_time'], fmt)
                    break
                except ValueError:
                    continue
        
        swmm_results = simulator.run_swmm_simulation_all_nodes(
            rainfall_mm_h=test_rainfall,
            start_datetime=start_datetime
        )
        
        # 保存模拟结果
        save_test_output(swmm_results, test_rainfall, rainfall_time_info)
    else:
        print("使用已缓存的模拟结果")
    all_node_values = swmm_results['values']  # (全图节点数, seq_length)
    sim_node_names = swmm_results.get('node_names', dataset.full_node_names)
    
    # 子图模式：提取关键节点的真实OUTPUT_VARIABLE
    if dataset.key_nodes:
        true_values = []
        for name in dataset.node_names:
            if name in sim_node_names:
                idx = sim_node_names.index(name)
                true_values.append(all_node_values[idx])
        true_values = np.array(true_values)  # (num_key_nodes, seq_length)
    else:
        true_values = all_node_values
    
    # 准备输入
    rainfall_scaled = dataset.rain_scaler.transform(test_rainfall.reshape(-1, 1)).reshape(-1)
    rain_tensor = torch.FloatTensor(rainfall_scaled).unsqueeze(0).unsqueeze(-1).to(device)
    # 准备DWF输入
    if dataset.dwf_enabled:
        dwf_scaled = dataset.dwf_scaler.transform(test_dwf.reshape(-1, 1)).reshape(test_dwf.shape)
        dwf_tensor = torch.FloatTensor(dwf_scaled).unsqueeze(0).unsqueeze(-1).to(device)  # (1, N, T, 1)
    
    # 准备监测节点水位输入
    monitor_tensor = None
    if dataset.monitor_enabled:
        # 子图模式：提取关键节点中的监测节点水位
        if dataset.key_nodes:
            monitor_values = true_values[dataset.monitor_indices]  # 已经是子图索引
        else:
            monitor_values = true_values[dataset.monitor_indices]
        
        monitor_scaled = dataset.output_scaler.transform(monitor_values.reshape(-1, 1)).reshape(monitor_values.shape)
        monitor_tensor = torch.FloatTensor(monitor_scaled).unsqueeze(0).unsqueeze(-1).to(device)  # (1, monitor_dim, T, 1)

    # 预测所有节点
    print("进行预测...")
    with torch.no_grad():
        output = model(rain_tensor, adj, node_features, dwf_tensor if DWF_ENABLED else None, monitor=monitor_tensor, edge_features=edge_features)  # (1, N, T, 1)
    
    # 计算时间轴
    time_hours = np.arange(len(test_rainfall)) * time_step_min / 60
    
    # 绘制对比图，最多4行4列
    num_plots = len(target_node_names)
    ncols = 4
    nrows = math.ceil(num_plots / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    
    # 计算误差指标
    mse_scores = []
    mae_scores = []
    nse_scores = []
    for i, (node_name, node_idx) in enumerate(zip(target_node_names, target_node_indices)):
        # 提取真实值和预测值
        true_value = true_values[node_idx]
        pred_scaled = output[0, node_idx, :, 0].cpu().numpy()
        pred_value = dataset.output_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        pred_value = np.maximum(pred_value, 0)  # 限制最小值为0
        # 计算误差
        mse = np.mean((true_value - pred_value) ** 2)
        mae = np.mean(np.abs(true_value - pred_value))
        nse = calculate_nse(true_value, pred_value)
        mse_scores.append(mse)
        mae_scores.append(mae)
        nse_scores.append(nse)
        
        # 绘制
        row = i // ncols
        col = i % ncols
        ax = axes[row][col]
        ax.plot(time_hours, true_value, label=f'SWMM模拟', color='green', linewidth=2)
        ax.plot(time_hours, pred_value, label=f'STGCN预测', color='red', linewidth=2, linestyle='--')
        ax.set_ylabel(f'{OUTPUT_VARIABLE_LABEL} ({OUTPUT_VARIABLE_UNIT})')
        ax.set_title(f'节点 {node_name} 输出对比 (MSE={mse:.4f}, NSE={nse:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 关闭多余子图
    for j in range(num_plots, nrows * ncols):
        row = j // ncols
        col = j % ncols
        axes[row][col].axis('off')
    
    # 仅给最后一行子图设置 x 轴标签
    for col in range(ncols):
        axes[nrows - 1][col].set_xlabel('时间 (小时)')
    
    plt.suptitle(f'STGCN节点{OUTPUT_VARIABLE_LABEL}预测与SWMM对比')
    plt.tight_layout()
    plt.savefig(os.path.join(stgcn_dir, "stgcn_comparison.png"))
    plt.show()
    
    # 打印误差汇总
    print("\n=== 预测误差汇总 ===")
    for i, node_name in enumerate(target_node_names):
        print(f"节点 {node_name}: MSE={mse_scores[i]:.6f}, MAE={mae_scores[i]:.6f}, NSE={nse_scores[i]:.6f}")
    
    print(f"\n平均 MSE: {np.mean(mse_scores):.6f}")
    print(f"平均 MAE: {np.mean(mae_scores):.6f}")
    print(f"平均 NSE: {np.mean(nse_scores):.6f}")

    return target_node_names, true_values, output.cpu().numpy()


if __name__ == "__main__":
    try:

        # 多节点预测
        predict_stgcn(KEY_NODES)

        # predict_stgcn(['J207', 'J124', 'J16', 'J15', 'J2',
        #       'J111', 'J333', 'J340', 'J155', 'J36', 'J71', 
        #       'J58', 'J69', 'J110', 'J161', 'J256'
        #      ])
        print("\n=== 预测完成 ===")
    except Exception as e:
        print(f"\n=== 预测出错: {e} ===")
        import traceback
        traceback.print_exc()