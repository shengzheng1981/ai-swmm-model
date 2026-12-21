"""
稀疏张量验证工具
功能：检查数据集是否正确生成稀疏张量
"""
import sys
import os
import torch
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stgcn_dataset import STGCNDataset


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def verify_sparse_tensor():
  """验证稀疏张量是否正确生成"""
  print("=" * 60)
  print("稀疏张量验证工具")
  print("=" * 60)

  # 1. 检查稀疏文件是否存在
  stgcn_dir = os.path.dirname(os.path.abspath(__file__))
  sparse_file = os.path.join(stgcn_dir, "stgcn_graph_sparse.npz")

  if not os.path.exists(sparse_file):
    print(f"\n❌ 错误: 稀疏图文件不存在 - {sparse_file}")
    print("请先运行数据集生成代码")
    return False

  print(f"\n✓ 找到稀疏图文件: {sparse_file}")

  # 2. 加载稀疏数据
  sparse_data = np.load(sparse_file)
  print(f"\n文件内容:")
  for key in sparse_data.files:
    print(
        f"  {key}: {sparse_data[key].shape if hasattr(sparse_data[key], 'shape') else sparse_data[key]}")

  # 3. 创建数据集实例
  print(f"\n创建数据集实例...")
  dataset = STGCNDataset(
      n_events=1,
      seq_length=288,
      time_step_min=5,
      load_from_disk=True,
      dwf_enabled=False,
      monitor_nodes=[],
  )

  # 4. 验证邻接矩阵
  print(f"\n{'=' * 60}")
  print("邻接矩阵验证")
  print(f"{'=' * 60}")

  adj = dataset.adj_tensor
  print(f"  类型: {type(adj)}")
  print(f"  是否为稀疏张量: {adj.is_sparse}")
  print(f"  形状: {adj.shape}")

  if adj.is_sparse:
    print(f"  非零元素数量: {adj._nnz()}")
    print(
        f"  稀疏度: {adj._nnz() / (adj.shape[0] * adj.shape[1] * adj.shape[2]) * 100:.4f}%")

    # 检查每个delay层
    D, N, _ = adj.shape
    print(f"\n  Delay层分布:")
    for d in range(D):
      # 提取第d层
      indices = adj.indices()
      values = adj.values()
      mask = indices[0] == d
      nnz_d = mask.sum().item()
      print(f"    delay={d}: {nnz_d} 条边")
  else:
    print(f"  ❌ 不是稀疏张量！")
    return False

  # 5. 验证边特征
  print(f"\n{'=' * 60}")
  print("边特征验证")
  print(f"{'=' * 60}")

  edge_feat = dataset.edge_features
  print(f"  类型: {type(edge_feat)}")
  print(f"  是否为稀疏张量: {edge_feat.is_sparse}")
  print(f"  形状: {edge_feat.shape}")

  if edge_feat.is_sparse:
    print(f"  非零元素数量: {edge_feat._nnz()}")
    print(f"  特征维度: {edge_feat.shape[-1]}")
  else:
    print(f"  ❌ 不是稀疏张量！")
    return False

  # 6. 验证节点特征
  print(f"\n{'=' * 60}")
  print("节点特征验证")
  print(f"{'=' * 60}")

  node_feat = dataset.node_features
  print(f"  类型: {type(node_feat)}")
  print(f"  形状: {node_feat.shape}")
  print(f"  数据类型: {node_feat.dtype}")
  print(f"  数值范围: [{node_feat.min():.4f}, {node_feat.max():.4f}]")

  # 7. 验证数据样本
  print(f"\n{'=' * 60}")
  print("数据样本验证")
  print(f"{'=' * 60}")

  rain, target, dwf, monitor = dataset[0]
  print(f"  降雨数据: {rain.shape}")
  print(f"  水位数据: {target.shape}")
  print(f"  DWF数据: {dwf.shape if dwf is not None else None}")
  print(f"  监测数据: {monitor.shape if monitor is not None else None}")

  # 8. 内存估算
  print(f"\n{'=' * 60}")
  print("内存估算")
  print(f"{'=' * 60}")

  N = dataset.num_nodes
  D = dataset.max_delay_steps + 1

  # 稀疏格式
  sparse_mem = adj._nnz() * 4 / 1024 / 1024  # MB
  print(f"\n  稀疏格式:")
  print(f"    邻接矩阵: {sparse_mem:.2f} MB")

  # 稠密格式（对比）
  dense_mem = D * N * N * 4 / 1024 / 1024  # MB
  print(f"\n  稠密格式（对比）:")
  print(f"    邻接矩阵: {dense_mem:.2f} MB")

  print(f"\n  内存节省: {(1 - sparse_mem / dense_mem) * 100:.2f}%")

  # 9. 50,000节点预估
  print(f"\n{'=' * 60}")
  print("50,000节点预估")
  print(f"{'=' * 60}")

  N_large = 50000
  E_large = N_large  # 假设边数≈节点数（排水管网特性）

  sparse_mem_large = E_large * D * 4 / 1024 / 1024  # MB
  dense_mem_large = D * N_large * N_large * 4 / 1024 / 1024  # MB

  print(f"\n  稀疏格式:")
  print(
      f"    邻接矩阵: {sparse_mem_large:.2f} MB ({sparse_mem_large/1024:.2f} GB)")
  print(f"\n  稠密格式:")
  print(f"    邻接矩阵: {dense_mem_large:.2f} MB ({dense_mem_large/1024:.2f} GB)")
  print(f"\n  内存节省: {(1 - sparse_mem_large / dense_mem_large) * 100:.4f}%")

  print(f"\n{'=' * 60}")
  print("验证完成！")
  print(f"{'=' * 60}")

  return True


if __name__ == "__main__":
  verify_sparse_tensor()