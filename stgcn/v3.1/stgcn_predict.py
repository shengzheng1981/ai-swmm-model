import torch
import numpy as np
import matplotlib.pyplot as plt
import math

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stgcn import STGCNModel
from stgcn_dataset import STGCNDataset
from swmm.rainfall.generator import RainfallGenerator
from swmm.simulator import SWMMSimulator

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

DWF_ENABLED = True

MONITOR_NODES = ['SN_013', 'SN_035']
MONITOR_USE_SIMULATED = True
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
        test_rainfall: 测试降雨序列
    """
    stgcn_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(stgcn_dir, save_path)
    
    if os.path.exists(full_path):
        print(f"加载已保存的测试降雨数据: {full_path}")
        test_rainfall = np.load(full_path)
    else:
        print("生成新的测试降雨数据...")
        rg = RainfallGenerator(time_step_min=dataset.time_step_min)
        test_rainfall = rg.generate_random_rainfall_event(
            seq_length=dataset.seq_length,
            min_duration=2,
            max_duration=4,
            rain_type='chicago'
        )
        # 保存测试数据
        np.save(full_path, test_rainfall)
        print(f"测试降雨数据已保存: {full_path}")
    
    return test_rainfall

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

def predict_stgcn():
    # 超参数设置（需与训练时一致）
    seq_length = 288
    time_step_min = 5
    
    hidden_dim = 64
    num_layers = 3
    K = 3
    kernel_size = 3
    dropout = 0.3
    
    target_node_name = 'SN_001'
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据集以获取图结构和标准化器
    print("加载数据集...")
    dataset = STGCNDataset(
        n_events=1,  # 只需要图结构信息，不需要完整数据集
        seq_length=seq_length,
        time_step_min=time_step_min,
        swmm_simulator=None,
        dwf_enabled=DWF_ENABLED,  # 启用DWF数据
        monitor_nodes=MONITOR_NODES  # 监测节点
    )
    
    target_node_idx = dataset.node_names.index(target_node_name)
    num_nodes = dataset.num_nodes
    adj = dataset.adj_tensor.to(device)
    edge_features = dataset.edge_features.to(device)
    node_features = dataset.node_features.to(device)
    
    # 创建模型并加载权重
    print("加载模型...")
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
    model.load_state_dict(torch.load(os.path.join(stgcn_dir, "stgcn_model.pth")))
    model.eval()
    
    # 生成测试降雨序列
    print("生成测试降雨...")
    test_rainfall = get_test_rainfall(dataset)

    print("生成测试DWF...")
    test_dwf = get_test_dwf(dataset)
    # rg = RainfallGenerator(time_step_min=time_step_min)
    # test_rainfall = rg.generate_random_rainfall_event(
    #     seq_length=seq_length,
    #     min_duration=2,
    #     max_duration=4,
    #     rain_type='chicago'
    # )
    
    # 使用SWMM模拟真实水位
    print("运行SWMM模拟...")
    simulator = SWMMSimulator(
        template_inp_path='template.inp',
        output_element=target_node_name,
        output_type='node',
        output_variable='depth'
    )
    swmm_results = simulator.run_swmm_simulation(rainfall_mm_h=test_rainfall)
    true_water_level = swmm_results['values']
    
    # 准备输入数据
    rainfall_scaled = dataset.rain_scaler.transform(test_rainfall.reshape(-1, 1)).reshape(-1)
    rain_tensor = torch.FloatTensor(rainfall_scaled).unsqueeze(0).unsqueeze(-1).to(device)  # (1, T, 1)
    
    # 准备DWF输入
    dwf_scaled = dataset.dwf_scaler.transform(test_dwf.reshape(-1, 1)).reshape(test_dwf.shape)
    dwf_tensor = torch.FloatTensor(dwf_scaled).unsqueeze(0).unsqueeze(-1).to(device)  # (1, N, T, 1)

    monitor_tensor = None
    if dataset.monitor_enabled:
        monitor_sim = SWMMSimulator(template_inp_path='template.inp')
        monitor_result = monitor_sim.run_swmm_simulation_all_nodes(rainfall_mm_h=test_rainfall)
        monitor_levels = monitor_result['values'][dataset.monitor_indices]
        monitor_scaled = dataset.water_scaler.transform(monitor_levels.reshape(-1, 1)).reshape(monitor_levels.shape)
        monitor_tensor = torch.FloatTensor(monitor_scaled).unsqueeze(0).unsqueeze(-1).to(device)  # (1, monitor_dim, T, 1)

    # 进行预测
    print("进行预测...")
    with torch.no_grad():
        output = model(
            rain_tensor,
            adj,
            node_features,
            dwf_tensor if DWF_ENABLED else None,
            monitor=monitor_tensor,
            edge_features=edge_features,
        )  # (1, N, T, 1)
    
    # 提取目标节点的预测并反标准化
    pred_scaled = output[0, target_node_idx, :, 0].cpu().numpy()  # (T,)
    pred_water_level = dataset.water_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    pred_water_level = np.maximum(pred_water_level, 0)  # 限制最小值为0
    # 绘制结果
    plt.figure(figsize=(12, 6))
    
    # 绘制降雨
    plt.subplot(2, 1, 1)
    time_hours = np.arange(len(test_rainfall)) * time_step_min / 60
    plt.bar(time_hours, test_rainfall, width=time_step_min/60/1.5, 
            alpha=0.7, color='blue', edgecolor='darkblue')
    plt.xlabel('时间 (小时)')
    plt.ylabel('降雨强度 (mm/h)')
    plt.title('测试降雨过程')
    plt.grid(True, alpha=0.3)
    
    # 绘制水位对比
    plt.subplot(2, 1, 2)
    plt.plot(time_hours, true_water_level, label='SWMM模拟', color='green', linewidth=2)
    plt.plot(time_hours, pred_water_level, label='STGCN预测', color='red', linewidth=2, linestyle='--')
    plt.xlabel('时间 (小时)')
    plt.ylabel('水位 (m)')
    plt.title(f'节点 {target_node_name} 水位预测对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(stgcn_dir, "stgcn_prediction.png"))
    plt.show()
    
    # 计算误差指标
    mse = np.mean((true_water_level - pred_water_level) ** 2)
    mae = np.mean(np.abs(true_water_level - pred_water_level))
    rmse = np.sqrt(mse)
    nse = calculate_nse(true_water_level, pred_water_level)
    
    print("\n=== 预测结果 ===")
    print(f"节点: {target_node_name}")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"NSE: {nse:.6f}")
    return true_water_level, pred_water_level


def predict_multiple_nodes(target_node_names=None):
    """
    预测指定节点的水位并与SWMM模拟结果对比
    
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
        dwf_enabled=DWF_ENABLED,
        monitor_nodes=MONITOR_NODES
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
    test_rainfall = get_test_rainfall(dataset)
    print("生成测试DWF...")
    test_dwf = get_test_dwf(dataset)
    # # rg = RainfallGenerator(time_step_min=time_step_min)
    # # test_rainfall = rg.generate_random_rainfall_event(
    #     seq_length=seq_length,
    #     min_duration=2,
    #     max_duration=4,
    #     rain_type='chicago'
    # )
    
    # 运行SWMM模拟获取真实水位
    print("运行SWMM模拟...")
    simulator = SWMMSimulator(template_inp_path="template.inp")
    swmm_results = simulator.run_swmm_simulation_all_nodes(rainfall_mm_h=test_rainfall)
    true_water_levels = swmm_results['values']  # (num_nodes, seq_length)
    
    # 准备输入
    rainfall_scaled = dataset.rain_scaler.transform(test_rainfall.reshape(-1, 1)).reshape(-1)
    rain_tensor = torch.FloatTensor(rainfall_scaled).unsqueeze(0).unsqueeze(-1).to(device)
    # 准备DWF输入
    dwf_scaled = dataset.dwf_scaler.transform(test_dwf.reshape(-1, 1)).reshape(test_dwf.shape)
    dwf_tensor = torch.FloatTensor(dwf_scaled).unsqueeze(0).unsqueeze(-1).to(device)  # (1, N, T, 1)
    
    # 准备监测节点水位输入
    monitor_tensor = None
    if dataset.monitor_enabled:
        # print("生成监测节点水位序列...")
        # 从已模拟的SWMM结果中提取监测节点水位
        monitor_levels = true_water_levels[dataset.monitor_indices]  # (monitor_dim, seq_length)
        monitor_scaled = dataset.water_scaler.transform(monitor_levels.reshape(-1, 1)).reshape(monitor_levels.shape)
        monitor_tensor = torch.FloatTensor(monitor_scaled).unsqueeze(0).unsqueeze(-1).to(device)  # (1, monitor_dim, T, 1)
        # print(f"监测节点: {dataset.monitor_nodes}")
        # print(f"监测点位水位序列形状: {monitor_tensor.shape}")
    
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
        true_water = true_water_levels[node_idx]
        pred_scaled = output[0, node_idx, :, 0].cpu().numpy()
        pred_water = dataset.water_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        pred_water = np.maximum(pred_water, 0)  # 限制最小值为0
        # 计算误差
        mse = np.mean((true_water - pred_water) ** 2)
        mae = np.mean(np.abs(true_water - pred_water))
        nse = calculate_nse(true_water, pred_water)
        mse_scores.append(mse)
        mae_scores.append(mae)
        nse_scores.append(nse)
        
        # 绘制
        row = i // ncols
        col = i % ncols
        ax = axes[row][col]
        ax.plot(time_hours, true_water, label=f'SWMM模拟', color='green', linewidth=2)
        ax.plot(time_hours, pred_water, label=f'STGCN预测', color='red', linewidth=2, linestyle='--')
        ax.set_ylabel('水位 (m)')
        ax.set_title(f'节点 {node_name} 水位对比 (MSE={mse:.4f}, NSE={nse:.4f})')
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
    
    plt.suptitle('STGCN多节点水位预测与SWMM对比')
    plt.tight_layout()
    plt.savefig(os.path.join(stgcn_dir, "stgcn_multinode_comparison.png"))
    plt.show()
    
    # 打印误差汇总
    print("\n=== 预测误差汇总 ===")
    for i, node_name in enumerate(target_node_names):
        print(f"节点 {node_name}: MSE={mse_scores[i]:.6f}, MAE={mae_scores[i]:.6f}, NSE={nse_scores[i]:.6f}")
    
    print(f"\n平均 MSE: {np.mean(mse_scores):.6f}")
    print(f"平均 MAE: {np.mean(mae_scores):.6f}")
    print(f"平均 NSE: {np.mean(nse_scores):.6f}")

    return target_node_names, true_water_levels, output.cpu().numpy()


if __name__ == "__main__":
    try:
        # 单节点预测
        # true, pred = predict_stgcn()
        
        # 多节点预测
        predict_multiple_nodes(['SN_001', 'SN_032', 'SN_031', 'SN_030', 
                                'SN_029', 'SN_028', 'SN_027', 'SN_026', 
                                'SN_017', 'SN_016', 'SN_015', 'SN_014', 
                                'SN_013', 'SN_012', 'SN_033', 'SN_034'])
        
        print("\n=== 预测完成 ===")
    except Exception as e:
        print(f"\n=== 预测出错: {e} ===")
        import traceback
        traceback.print_exc()