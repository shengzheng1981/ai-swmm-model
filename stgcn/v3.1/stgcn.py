
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SpatialConv(nn.Module):
    # 改名，抛弃误导性ChebConv名称
    def __init__(self, in_channels, out_channels, K=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = max(1, K)
        self.lin = nn.Linear(in_channels * (self.K + 1), out_channels)
        self.delay_weight = nn.Parameter(torch.ones(10))

    def forward(self, x, adj, edge_features=None):
        """
        Directed multi-delay multi-hop aggregation（排水管网专用）
        x: (B, N, T, C)
        adj: 稀疏张量 (D, N, N) 或稠密张量 adj[u,v]上游u→下游v
        return: (B, N, T, out_channels)
        """
        device = x.device
        
        # 支持稀疏和稠密两种格式
        is_sparse = isinstance(adj, torch.sparse.Tensor) or adj.is_sparse
        
        if is_sparse:
            D = adj.shape[0]
        else:
            if adj.dim() == 2:
                adj = adj.unsqueeze(0)
            D = adj.shape[0]
        
        B, N, T, C = x.shape
        out = torch.zeros(B, N, T, C * (self.K + 1), device=device)

        # 转换时序维度 (B,T,N,C)
        x_perm = x.permute(0, 2, 1, 3)
        x_flat_full = x_perm.reshape(B * T, N, C)

        for d in range(D):
            # d=0无时间延迟，直接取原特征
            if d == 0:
                x_flat = x_flat_full
            else:
                x_shift = torch.zeros_like(x_perm)
                if d < T:
                    x_shift[:, d:, :, :] = x_perm[:, :-d, :, :]
                x_flat = x_shift.reshape(B * T, N, C)

            # 获取当前delay的邻接矩阵
            if is_sparse:
                # 从稀疏张量中提取第d层
                adj_d = self._extract_sparse_slice(adj, d, D, N)
                
                hop_supports = []
                hop_supports.append(x_flat)
                
                curr_hop = self._sparse_matmul(adj_d, x_flat, B * T)
                hop_supports.append(curr_hop)
                
                for k in range(2, self.K + 1):
                    curr_hop = self._sparse_matmul(adj_d, curr_hop, B * T)
                    hop_supports.append(curr_hop)
            else:
                # 原始稠密矩阵计算
                adj_mat = adj[d].to(device)
                adj_exp = adj_mat.unsqueeze(0).expand(B * T, -1, -1)

                hop_supports = []
                hop_supports.append(x_flat)
                curr_hop = torch.bmm(adj_exp, x_flat)
                hop_supports.append(curr_hop)
                
                for k in range(2, self.K + 1):
                    curr_hop = torch.bmm(adj_exp, curr_hop)
                    hop_supports.append(curr_hop)

            # 拼接0~K跳全部特征
            support_cat = torch.cat(hop_supports, dim=-1)
            support = support_cat.reshape(B, T, N, C * (self.K + 1)).permute(0, 2, 1, 3)
            # 新增可学习延迟权重，控制不同时延信号强度
            out = out + self.delay_weight[d] * support

        out = self.lin(out)
        return out
    
    def _extract_sparse_slice(self, sparse_adj, d, D, N):
        """从稀疏张量 (D, N, N) 中提取第d层 (N, N)"""
        indices = sparse_adj.indices()  # (3, nnz)
        values = sparse_adj.values()    # (nnz,)
        
        # 筛选出第d层的索引
        mask = indices[0] == d
        filtered_indices = indices[:, mask]
        filtered_values = values[mask]
        
        # 去掉第一维（delay维度）
        if filtered_indices.shape[1] > 0:
            new_indices = filtered_indices[1:]  # (2, nnz_d)
            return torch.sparse_coo_tensor(new_indices, filtered_values, size=(N, N)).coalesce()
        else:
            return torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.long),
                torch.empty(0, dtype=torch.float32),
                size=(N, N)
            )
    
    def _sparse_matmul(self, sparse_adj, dense_mat, batch_size):
        """
        真正的稀疏矩阵乘法: sparse_adj (N, N) @ dense_mat (BT, N, C)
        使用torch.sparse.mm，避免大中间张量
        """
        N = sparse_adj.shape[0]
        C = dense_mat.shape[2]
        
        if sparse_adj._nnz() == 0:
            return torch.zeros_like(dense_mat)
        
        # 方法：将batch维度合并，用torch.sparse.mm一次性计算
        # dense_mat: (BT, N, C) -> (BT*N, C) 不行，需要保持结构
        
        # 正确方法：逐batch用sparse.mm
        # 但这样要循环BT次，太慢
        
        # 最优方法：reshape后用einsum
        # sparse_adj: (N, N) sparse
        # dense_mat: (BT, N, C)
        # 目标: out[bt, tgt, c] = sum_{src} sparse_adj[src, tgt] * dense_mat[bt, src, c]
        
        # 使用torch.sparse.mm的正确方式：
        # 将(BT, N, C)reshape为(N, BT*C)，然后sparse_mm
        dense_reshaped = dense_mat.permute(1, 0, 2).reshape(N, batch_size * C)  # (N, BT*C)
        
        # sparse_mm: (N, N) @ (N, BT*C) -> (N, BT*C)
        result = torch.sparse.mm(sparse_adj, dense_reshaped)  # (N, BT*C)
        
        # reshape回原形状: (N, BT*C) -> (N, BT, C) -> (BT, N, C)
        result = result.reshape(N, batch_size, C).permute(1, 0, 2)  # (BT, N, C)
        
        return result
    
class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # 改用Conv2d，只在时间维度卷积
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(1, kernel_size),  # 空间维度=1，时间维度=K
            stride=(1, stride),
            padding=(0, padding)
        )
        # 改用GroupNorm（兼容大N，且保持多通道统计）
        self.bn = nn.GroupNorm(min(8, out_channels), out_channels)
    
    def forward(self, x):
        """
        x: (B, N, T, C)
        """
        B, N, T, C = x.shape
        
        # (B, N, T, C) -> (B, C, N, T)
        x = x.permute(0, 3, 1, 2)
        
        # Conv2d只在T维度操作，N保持不变
        out = self.conv(x)  # (B, out_C, N, T)
        
        # 归一化 + 激活
        out = out.permute(0, 2, 3, 1)  # (B, N, T, out_C) → (B, T, out_C, N) 不对
        # GroupNorm需要通道在第2维: (B, C, T, N)
        out = out.permute(0, 3, 1, 2)  # (B, N, T, out_C) → (B, out_C, N, T)
        out = self.bn(out)
        out = F.relu(out)
        out = out.permute(0, 2, 3, 1)  # (B, out_C, N, T) → (B, N, T, out_C)
        
        return out


class STConvBlock(nn.Module):
    """
    时空卷积块
    """
    def __init__(self, in_channels, spatial_channels, out_channels, K, kernel_size=3):
        super().__init__()
        
        self.temporal_conv1 = TemporalConv(in_channels, spatial_channels, kernel_size)
        self.spatial_conv = SpatialConv(spatial_channels, spatial_channels, K)
        self.temporal_conv2 = TemporalConv(spatial_channels, out_channels, kernel_size)
        
        if in_channels != out_channels:
            self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = None
        
        self.bn = nn.GroupNorm(min(8, out_channels), out_channels)
    
    def forward(self, x, adj, edge_features=None):
        """
        Args:
            x: (batch, num_nodes, seq_len, in_channels)
        """
        residual = x
        
        # 时间卷积1
        out = self.temporal_conv1(x)
        
        # 图卷积（支持时延传播）
        out = self.spatial_conv(out, adj, edge_features=edge_features)
        
        # 时间卷积2
        out = self.temporal_conv2(out)
        
        # 残差连接
        if self.residual is not None:
            residual = residual.permute(0, 3, 2, 1)
            residual = self.residual(residual)
            residual = residual.permute(0, 3, 2, 1)
        
        out = out + residual
        # GroupNorm需要通道在第2维
        out = out.permute(0, 3, 1, 2)  # (B, N, T, C) → (B, C, N, T)
        out = self.bn(out)
        out = F.relu(out)
        out = out.permute(0, 2, 3, 1)  # (B, C, N, T) → (B, N, T, C)
        
        return out



class STGCNModel(nn.Module):
    """
    STGCN模型类
    """
    
    def __init__(self, num_nodes, input_dim=1, output_dim=1, 
                 hidden_dim=64, num_layers=2, K=3, kernel_size=3, 
                 node_feat_dim=2, dropout=0.3):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.node_feat_dim = node_feat_dim
        
        # 节点静态特征投影
        self.node_embedding = nn.Linear(node_feat_dim, hidden_dim)
        
        # 输入投影层
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # STConv块
        self.st_blocks = nn.ModuleList()
        for i in range(num_layers):
            in_channels = hidden_dim * 2 if i == 0 else hidden_dim
            self.st_blocks.append(
                STConvBlock(in_channels, hidden_dim, hidden_dim, K, kernel_size)
            )
        
        # 输出层
        self.output_layer = nn.Conv2d(hidden_dim, output_dim, kernel_size=1)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, rain, adj, node_features, dwf=None, monitor=None, edge_features=None):
        """
        Args:
            rain: (batch, seq_len, 1) 降雨序列
            adj: (num_nodes, num_nodes) or (D, num_nodes, num_nodes) 邻接矩阵
            node_features: (num_nodes, node_static_dim) 节点静态特征
            dwf: optional (batch, num_nodes, seq_len, 1) DWF 输入
            monitor: optional (batch, monitor_nodes, seq_len, 1) 监测节点水位序列
            edge_features: optional (D, num_nodes, num_nodes, F) 边特征
        Returns:
            output: (batch, num_nodes, seq_len, output_dim)
        """
        B, T, _ = rain.shape
        N = self.num_nodes
        device = rain.device

        # 将降雨广播到所有节点
        rain_feat = rain.unsqueeze(1).expand(-1, N, -1, -1)  # (B, N, T, 1)
        inputs = [rain_feat]

        if dwf is not None:
            inputs.append(dwf)

        if monitor is not None:
            # monitor: (B, monitor_dim, T, 1)
            monitor_feat = monitor.permute(0, 2, 1, 3)  # (B, T, monitor_dim, 1)
            monitor_feat = monitor_feat.unsqueeze(1).expand(-1, N, -1, -1, -1).squeeze(-1)  # (B, N, T, monitor_dim)
            inputs.append(monitor_feat)

        x_combined = torch.cat(inputs, dim=-1)  # (B, N, T, input_dim)
        x_combined = self.input_proj(x_combined)  # (B, N, T, hidden_dim)

        # 处理节点静态特征
        node_features = node_features.to(device)
        static_feat = self.node_embedding(node_features)  # (N, hidden_dim)
        static_feat = static_feat.unsqueeze(0).unsqueeze(2).expand(B, -1, T, -1)  # (B, N, T, hidden_dim)
        
        # 拼接动态特征和静态特征
        x = torch.cat([x_combined, static_feat], dim=-1)  # (B, N, T, hidden_dim*2)
        x = self.dropout(x)
        
        # STConv块
        for block in self.st_blocks:
            x = block(x, adj, edge_features)
        
        # 输出层
        x = x.permute(0, 3, 2, 1)  # (B, C, T, N)
        output = self.output_layer(x)  # (B, output_dim, T, N)
        output = output.permute(0, 3, 2, 1)  # (B, N, T, output_dim)
        
        return output