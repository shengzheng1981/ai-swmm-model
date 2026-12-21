import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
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
from swmm import SWMMSimulator

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_TYPE = 'node'
# OUTPUT_VARIABLE = 'flooding'
OUTPUT_VARIABLE = 'depth'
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

def train_stgcn():
  # 超参数设置
  n_events = 200
  seq_length = 288
  time_step_min = 5

  hidden_dim = 64
  num_layers = 3
  K = 3
  kernel_size = 3
  dropout = 0.3

  batch_size = 16
  learning_rate = 0.001
  epochs = 100
  patience = 20

  # target_node_name = 'SN_001'
  # target_node_name = 'J2'

  # 设备配置
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f"使用设备: {device}")

  # 创建数据集
  print("\n=== 创建数据集 ===")
  simulator = SWMMSimulator(output_type=OUTPUT_TYPE, output_variable=OUTPUT_VARIABLE)
  dataset = STGCNDataset(
      n_events=n_events,
      seq_length=seq_length,
      time_step_min=time_step_min,
      swmm_simulator=simulator,
      output_type=OUTPUT_TYPE,
      output_variable=OUTPUT_VARIABLE,
      dwf_enabled=DWF_ENABLED,  # 启用DWF数据
      monitor_nodes=MONITOR_NODES,  # 监测节点
      monitor_use_simulated=MONITOR_USE_SIMULATED,  # 是否使用模拟监测数据
      key_nodes=KEY_NODES,  # 关键节点（子图训练）
  )

  # 获取目标节点索引
  # target_node_idx = dataset.node_names.index(target_node_name)
  num_nodes = dataset.num_nodes

  print(f"训练节点数: {num_nodes} (关键节点)")
  print(f"序列长度: {seq_length}")

  # 划分数据集
  total_size = len(dataset)
  train_size = int(0.8 * total_size)
  val_size = int(0.1 * total_size)
  test_size = total_size - train_size - val_size

  print(f"\n数据集划分:")
  print(f"  训练集: {train_size}")
  print(f"  验证集: {val_size}")
  print(f"  测试集: {test_size}")

  # 创建自定义数据加载器
  train_loader = STGCNDataLoader(dataset, batch_size=batch_size, shuffle=True)

  # 创建验证和测试索引
  val_indices = np.arange(train_size, train_size + val_size)
  test_indices = np.arange(train_size + val_size, total_size)

  stgcn_dir = os.path.dirname(os.path.abspath(__file__))
  # 创建模型
  print("\n=== 创建STGCN模型 ===")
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

  # 优化器和损失函数
  optimizer = optim.Adam(model.parameters(), lr=learning_rate)
  criterion = nn.MSELoss()

  # 获取图结构数据
  adj = dataset.adj_tensor.to(device)
  edge_features = dataset.edge_features.to(device)
  node_features = dataset.node_features.to(device)

  print(f"\n图结构信息:")
  print(f"  邻接矩阵形状: {adj.shape}")
  print(f"  是否为稀疏张量: {adj.is_sparse}")
  if adj.is_sparse:
    print(f"  非零元素数量: {adj._nnz()}")
    print(
        f"  稀疏度: {adj._nnz() / (adj.shape[0] * adj.shape[1] * adj.shape[2]) * 100:.4f}%")
  print(f"  边特征形状: {edge_features.shape}")
  print(f"  节点静态特征形状: {node_features.shape}")

  # 早停设置
  best_val_loss = float('inf')
  patience_counter = 0

  # 训练日志
  train_losses = []
  val_losses = []

  print("\n=== 开始训练 ===")
  import time
  for epoch in range(epochs):
    epoch_start = time.time()
    model.train()
    train_loss = 0.0
    train_count = 0

    batch_start = time.time()
    for batch_idx, (batch_rain, batch_target, batch_dwf, batch_monitor, _, _) in enumerate(train_loader):
      batch_rain = batch_rain.to(device)  # (B, T, 1)
      batch_target = batch_target.to(device)  # (B, N, T, 1)
      batch_dwf = batch_dwf.to(device) if batch_dwf is not None else None
      batch_monitor = batch_monitor.to(device) if batch_monitor is not None else None

      # 调试信息
      if batch_idx == 0 and epoch == 0:
        print(f"\n数据维度信息 (第1个batch):")
        print(f"  batch_rain: {batch_rain.shape}")
        print(f"  batch_target: {batch_target.shape}")
        print(f"  batch_dwf: {batch_dwf.shape if batch_dwf is not None else None}")

      optimizer.zero_grad()

      # 前向传播
      output = model(batch_rain, adj, node_features, batch_dwf, monitor=batch_monitor, edge_features=edge_features)

      # 调试信息
      if batch_idx == 0 and epoch == 0:
        print(f"  model output: {output.shape}")

      loss = criterion(output, batch_target)

      loss.backward()
      optimizer.step()

      train_loss += loss.item() * batch_rain.size(0)
      train_count += batch_rain.size(0)

      if batch_idx == 0 and epoch == 0:
        batch_time = time.time() - batch_start
        print(f"  单个batch耗时: {batch_time:.2f}s")

    train_time = time.time() - epoch_start
    train_loss /= train_count
    train_losses.append(train_loss)

    # 验证
    val_start = time.time()
    model.eval()
    val_loss = 0.0
    val_count = 0

    with torch.no_grad():
      for i in val_indices:
        rain, target, dwf, monitor = dataset[i]
        rain = rain.unsqueeze(0).to(device)  # (1, T, 1)
        target = target.unsqueeze(0).unsqueeze(-1).to(device)  # (1, N, T, 1)
        dwf = dwf.unsqueeze(
            0).unsqueeze(-1).to(device) if dwf is not None else None
        monitor = monitor.unsqueeze(
            0).unsqueeze(-1).to(device) if monitor is not None else None

        output = model(rain, adj, node_features, dwf, monitor=monitor, edge_features=edge_features)  # (1, N, T, 1)

        loss = criterion(output, target)
        val_loss += loss.item()
        val_count += 1

    val_time = time.time() - val_start
    val_loss /= val_count
    val_losses.append(val_loss)

    epoch_time = time.time() - epoch_start

    # 打印训练进度
    print(f"Epoch [{epoch+1:3d}/{epochs}] | "
          f"Train Loss: {train_loss:.6f} | "
          f"Val Loss: {val_loss:.6f} | "
          f"Time: {epoch_time:.2f}s (train: {train_time:.2f}s, val: {val_time:.2f}s) | "
          f"Patience: {patience_counter}/{patience}")
    # 早停检查
    if val_loss < best_val_loss:
      best_val_loss = val_loss
      patience_counter = 0
      torch.save(model.state_dict(), os.path.join(
          stgcn_dir, "stgcn_model.pth"))
    else:
      patience_counter += 1
      if patience_counter >= patience:
        print(f"\n早停触发，最佳验证损失: {best_val_loss:.6f}")
        break

  # 加载最佳模型
  model.load_state_dict(torch.load(os.path.join(stgcn_dir, "stgcn_model.pth")))

  # 测试
  print("\n=== 测试 ===")
  model.eval()
  test_loss = 0.0
  test_count = 0

  with torch.no_grad():
    for i in test_indices:
      rain, target, dwf, monitor = dataset[i]
      rain = rain.unsqueeze(0).to(device)
      target = target.unsqueeze(0).unsqueeze(-1).to(device)
      dwf = dwf.unsqueeze(
          0).unsqueeze(-1).to(device) if dwf is not None else None
      monitor = monitor.unsqueeze(
          0).unsqueeze(-1).to(device) if monitor is not None else None

      output = model(rain, adj, node_features, dwf, monitor=monitor, edge_features=edge_features)  # (1, N, T, 1)
      # pred_target = output[:, target_node_idx, :, :]
      # true_target = target[:, target_node_idx, :, :]

      # loss = criterion(pred_target, true_target)
      loss = criterion(output, target)

      test_loss += loss.item()
      test_count += 1

  test_loss /= test_count
  print(f"测试损失: {test_loss:.6f}")

  # 绘制损失曲线
  plt.figure(figsize=(10, 4))
  plt.plot(train_losses, label='训练损失')
  plt.plot(val_losses, label='验证损失')
  plt.xlabel('Epoch')
  plt.ylabel('MSE Loss')
  plt.title('STGCN训练损失曲线')
  plt.legend()
  plt.grid(True)
  plt.savefig(os.path.join(stgcn_dir, "stgcn_loss_curve.png"))
  plt.show()

  return model, dataset


if __name__ == "__main__":
  try:
    model, dataset = train_stgcn()
    print("\n=== STGCN训练完成 ===")
  except Exception as e:
    print(f"\n=== 训练出错: {e} ===")
    import traceback
    traceback.print_exc()