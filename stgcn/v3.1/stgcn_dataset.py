from typing import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swmm.rainfall.generator import RainfallGenerator
from swmm.simulator import SWMMSimulator
from sklearn.preprocessing import MinMaxScaler


class STGCNDataset(Dataset):
    """
    STGCN数据集类
    """

    def __init__(
        self,
        n_events: int = 100,    # 事件数量
        seq_length: int = 288,  # 序列长度
        time_step_min: int = 5,  # 时间步长（分钟）
        swmm_simulator: SWMMSimulator = None,  # SWMM模拟器实例
        load_from_disk: bool = True,  # 新增：是否优先从磁盘加载
        dwf_enabled: bool = True,  # 新增：是否启用DWF
        monitor_nodes: list | None = None,  # 新增：监测节点列表
        monitor_use_simulated: bool = True,  # 新增：是否使用模拟的水位（stgcn_water_level.npy）作为监测数据
    ):
        """
        Args:
            n_events: 降雨事件数量
            seq_length: 序列长度
            time_step_min: 时间步长（分钟）
            swmm_simulator: SWMMSimulator实例
            load_from_disk: 是否优先从磁盘加载数据
            dwf_enabled: 是否启用DWF
            monitor_nodes: 监测节点ID列表或索引列表
        """
        self.n_events = n_events
        self.seq_length = seq_length
        self.time_step_min = time_step_min
        self.dwf_enabled = dwf_enabled
        self.monitor_nodes = monitor_nodes or []
        # 如果 True 则从已保存的水位数据（stgcn_water_level.npy / water_level_events）中提取监测点位序列
        # 如果 False 则期望从/保存到独立的 stgcn_monitor.npy（真实监测数据）
        self.monitor_use_simulated = monitor_use_simulated

        self.stgcn_dir = os.path.dirname(os.path.abspath(__file__))
        # 创建降雨生成器
        self.rainfall_generator = RainfallGenerator(time_step_min=time_step_min)

        # 创建SWMM模拟器（如果未提供）
        if swmm_simulator is None:
            self.simulator = SWMMSimulator(template_inp_path="template.inp")
        else:
            self.simulator = swmm_simulator

        # 读取管网拓扑信息
        self.graph_data = self._read_swmm_inp("template.inp")
        self.num_nodes = self.graph_data["num_nodes"]            # 节点数量，49，此处未包含出口
        self.num_edges = self.graph_data["num_edges"]            # 边数量，49
        self.node_names = self.graph_data["node_names"]            # 节点ID列表

        # 监测节点索引
        self.monitor_indices = []
        for monitor in self.monitor_nodes:
            if isinstance(monitor, int) and 0 <= monitor < self.num_nodes:
                self.monitor_indices.append(monitor)
            elif isinstance(monitor, str) and monitor in self.node_names:
                self.monitor_indices.append(self.node_names.index(monitor))
        self.monitor_indices = list(dict.fromkeys(self.monitor_indices)) # 监测节点在管网中的索引列表
        self.monitor_enabled = len(self.monitor_indices) > 0
        self.monitor_dim = len(self.monitor_indices)

        # 新增：DWF模式字典
        self.dwf_patterns = {}  # pattern_name -> (24, ) 小时模式
        self.dwf_node_info = {}  # node_idx -> pattern_name
        if self.dwf_enabled:
            self._read_dwf_from_inp("template.inp")

        # 动态输入通道数: 雨 + 可选 DWF + 可选监测节点
        self.input_dim = 1 + (1 if self.dwf_enabled else 0) + self.monitor_dim

        # 尝试从磁盘加载数据
        if load_from_disk and self._check_saved_data():
            print("从磁盘加载已保存的数据...")
            self._load_dataset()
            self._preprocess_data()
        else:
            print("生成新的数据集...")
            self._generate_dataset()
            if self.dwf_enabled:
                self.dwf_events = self._generate_dwf_events()
            self._preprocess_data()
            self._save_dataset()  # 保存生成的数据

    def _read_swmm_inp(self, filepath):
        """
        从 SWMM .inp 文件中提取管网拓扑和静态属性。

        参数:
            filepath: .inp 文件路径

        返回:
            dict: 包含以下键值:
                - node_names: 列表，节点ID字符串
                - node_invert: numpy数组，每个节点的井底高程 (m)
                - node_depth: numpy数组，每个节点的井深 (m)
                - edge_from: 列表，每条边的上游节点索引 (0-based)
                - edge_to: 列表，每条边的下游节点索引 (0-based)
                - edge_length: numpy数组，每条边的长度 (m)
                - edge_roughness: numpy数组，每条边的曼宁系数
                - edge_diameter: numpy数组，每条边的管径 (m)
                - num_nodes: 节点数量
                - num_edges: 管道数量
        """
        # 初始化存储
        junctions = OrderedDict()  # 节点名称 -> (invert, depth)
        conduits = []  # 列表，每个元素为 (from, to, length, roughness)
        xsections = {}  # 管道名称 -> 直径 (圆形管道)

        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 状态变量
        current_section = None
        in_junctions = False
        in_conduits = False
        in_xsections = False

        for line in lines:
            line = line.strip()
            if not line or line.startswith(";"):  # 空行或注释
                continue

            # 检测节开始
            if line.startswith("[") and line.endswith("]"):
                current_section = line[1:-1].upper()
                in_junctions = current_section == "JUNCTIONS"
                in_conduits = current_section == "CONDUITS"
                in_xsections = current_section == "XSECTIONS"
                continue

            # 根据当前节解析数据
            if in_junctions:
                # 格式: Name        Elevation   MaxDepth   InitDepth  SurchargeDepth  PondedArea
                # 有些列可能缺失，但前三个通常存在。我们取 Elevation 作为井底高程，MaxDepth 作为井深。
                parts = line.split()
                if len(parts) >= 3:
                    name = parts[0]
                    try:
                        invert = float(parts[1])  # 井底高程
                        depth = float(parts[2])  # 井深
                        junctions[name] = (invert, depth)
                    except ValueError:
                        continue

            elif in_conduits:
                # 格式: Name   FromNode   ToNode   Length   Roughness   ... (后面还有 InOffset, OutOffset 等，但我们只需前5个)
                parts = line.split()
                if len(parts) >= 5:
                    name = parts[0]
                    from_node = parts[1]
                    to_node = parts[2]
                    try:
                        length = float(parts[3])
                        roughness = float(parts[4])
                        in_offset = float(parts[5])  # 上游偏移量
                        out_offset = float(parts[6])  # 下游偏移量
                        conduits.append((name, from_node, to_node, length, roughness, in_offset, out_offset))
                    except ValueError:
                        continue

            elif in_xsections:
                # 格式: Link        Shape      Geom1     Geom2     Geom3     Geom4
                # 对于圆形管道，Shape='CIRCULAR', Geom1 为直径
                parts = line.split()
                if len(parts) >= 3 and parts[1].upper() == "CIRCULAR":
                    link_name = parts[0]
                    try:
                        diameter = float(parts[2])  # 直径
                        xsections[link_name] = diameter
                    except ValueError:
                        continue

        # 构建节点索引映射
        node_names = list(junctions.keys())
        node_to_idx = {name: i for i, name in enumerate(node_names)}
        num_nodes = len(node_names)

        # 提取节点属性
        node_invert = np.zeros(num_nodes, dtype=np.float32)
        node_depth = np.zeros(num_nodes, dtype=np.float32)
        for i, name in enumerate(node_names):
            invert, depth = junctions[name]
            node_invert[i] = invert
            node_depth[i] = depth

        # 提取边信息
        edge_from = []
        edge_to = []
        edge_length = []
        edge_roughness = []
        edge_diameter = []
        edge_in_offset = []    # 新增：上游偏移量
        edge_out_offset = []   # 新增：下游偏移量

        for conduit in conduits:
            name, from_node, to_node, length, roughness, in_offset, out_offset = conduit
            # 确保节点存在
            if from_node not in node_to_idx or to_node not in node_to_idx:
                continue
            # 确保有管径信息
            if name not in xsections:
                continue
            edge_from.append(node_to_idx[from_node])
            edge_to.append(node_to_idx[to_node])
            edge_length.append(length)
            edge_roughness.append(roughness)
            edge_in_offset.append(in_offset)
            edge_out_offset.append(out_offset)
            edge_diameter.append(xsections[name])

        num_edges = len(edge_from)

        # 转换为numpy数组
        edge_length = np.array(edge_length, dtype=np.float32)
        edge_roughness = np.array(edge_roughness, dtype=np.float32)
        edge_diameter = np.array(edge_diameter, dtype=np.float32)
        edge_in_offset = np.array(edge_in_offset, dtype=np.float32)
        edge_out_offset = np.array(edge_out_offset, dtype=np.float32)

        # 返回结果字典
        return {
            "node_names": node_names,
            "node_invert": node_invert,
            "node_depth": node_depth,
            "edge_from": edge_from,
            "edge_to": edge_to,
            "edge_length": edge_length,
            "edge_roughness": edge_roughness,
            "edge_diameter": edge_diameter,
            "edge_in_offset": edge_in_offset,
            "edge_out_offset": edge_out_offset,
            "num_nodes": num_nodes,
            "num_edges": num_edges,
        }

    def _read_dwf_from_inp(self, inp_path):
        """从INP文件读取DWF配置"""
        print("读取DWF配置...")
        
        # 读取PATTERNS段
        self._read_patterns(inp_path)
        
        # 读取DWF段
        with open(inp_path, 'r') as f:
            lines = f.readlines()
            
            in_dwf_section = False
            for line in lines:
                if '[DWF]' in line:
                    in_dwf_section = True
                    continue
                
                if in_dwf_section:
                    if line.strip() == '' or line.startswith('['):
                        break
                    
                    # 跳过注释
                    if line.startswith(';'):
                        continue
                    
                    parts = line.split()
                    if len(parts) >= 4:
                        node_name = parts[0]
                        # inflow_type = parts[1]
                        scaling_factor = float(parts[2])
                        pattern_name = parts[3].strip('"')  # 去除引号
                        
                        if node_name in self.node_names and pattern_name in self.dwf_patterns:
                            node_idx = self.node_names.index(node_name)
                            self.dwf_node_info[node_idx] = {
                                'pattern': pattern_name,
                                'scaling_factor': scaling_factor
                            }
                            print(f"  节点 {node_name} -> DWF模式: {pattern_name}, 缩放因子: {scaling_factor}")
        
        print(f"共读取 {len(self.dwf_node_info)} 个DWF节点")
    def _read_patterns(self, inp_path):
        """读取PATTERNS段（支持多行格式）"""
        print("读取PATTERNS段...")
        
        with open(inp_path, 'r') as f:
            lines = f.readlines()
            
            in_patterns_section = False
            current_pattern = None
            current_values = []
            
            for line in lines:
                if '[PATTERNS]' in line:
                    in_patterns_section = True
                    continue
                
                if in_patterns_section:
                    if line.strip() == '' or line.startswith('['):
                        # 保存当前模式（如果有）
                        if current_pattern and len(current_values) >= 24:
                            self.dwf_patterns[current_pattern] = np.array(current_values[:24])
                            print(f"  读取模式: {current_pattern}")
                        break
                    
                    if line.startswith(';'):
                        continue
                    
                    parts = line.split()
                    if len(parts) >= 2:
                        pattern_name = parts[0]
                        
                        # 提取数值（跳过类型字段如HOURLY）
                        values = []
                        for p in parts[1:]:
                            try:
                                values.append(float(p))
                            except ValueError:
                                # 跳过非数字（如HOURLY）
                                continue
                        
                        if pattern_name == current_pattern:
                            # 继续当前模式的值
                            current_values.extend(values)
                        else:
                            # 保存前一个模式
                            if current_pattern and len(current_values) >= 24:
                                self.dwf_patterns[current_pattern] = np.array(current_values[:24])
                                print(f"  读取模式: {current_pattern}")
                            
                            # 开始新模式
                            current_pattern = pattern_name
                            current_values = values
            
            # 处理最后一个模式
            if current_pattern and len(current_values) >= 24:
                self.dwf_patterns[current_pattern] = np.array(current_values[:24])
                print(f"  读取模式: {current_pattern}")

    def _generate_dwf_events(self):
        """生成DWF时间序列"""
        print("生成DWF时间序列...")
        
        time_steps_per_hour = 60 // self.time_step_min
    
        # DWF不是事件，只生成一次
        dwf = np.zeros((self.num_nodes, self.seq_length))
        
        # 只为配置了DWF的节点填充数据
        for node_idx, info in self.dwf_node_info.items():
            pattern_name = info['pattern']
            scaling_factor = info['scaling_factor']
            pattern_24h = self.dwf_patterns[pattern_name]
            
            # 生成时间索引
            hours = np.arange(self.seq_length) // time_steps_per_hour
            dwf[node_idx] = scaling_factor * pattern_24h[hours % 24]
        
        # 返回2D数组
        return dwf  # (num_nodes, seq_length)
                        
    def _check_saved_data(self):
        """检查是否存在已保存的数据文件"""
        required_files = [
            os.path.join(self.stgcn_dir, "stgcn_rainfall.npy"),
            os.path.join(self.stgcn_dir, "stgcn_water_level.npy"),
        ]
        if self.dwf_enabled:
            required_files.append(os.path.join(self.stgcn_dir, "stgcn_dwf.npy"))
        # 只有在启用监测节点且不使用模拟水位作为监测数据时，才要求存在 stgcn_monitor.npy
        if self.monitor_enabled and not self.monitor_use_simulated:
            required_files.append(os.path.join(self.stgcn_dir, "stgcn_monitor.npy"))
        return all(os.path.exists(path) for path in required_files)

    def _load_dataset(self):
        """从当前目录加载数据集"""
        # # 加载图结构数据
        # graph_data = np.load(os.path.join(self.stgcn_dir, "stgcn_graph.npz"))
        # self.adj = graph_data["adjacency"]
        # self.node_names = list(graph_data["node_names"])
        # self.node_features = torch.FloatTensor(graph_data["node_features"])
        # self.num_nodes = int(graph_data["num_nodes"])
        # self.num_edges = int(graph_data["num_edges"])
        # self.node_feat_dim = self.node_features.shape[1]
        
        # 加载降雨数据
        self.rainfall_events = np.load(os.path.join(self.stgcn_dir, "stgcn_rainfall.npy"))
        
        # 加载水位数据
        self.water_level_events = np.load(os.path.join(self.stgcn_dir, "stgcn_water_level.npy"))
        
        # 加载DWF数据
        if self.dwf_enabled:
            self.dwf_events = np.load(os.path.join(self.stgcn_dir, "stgcn_dwf.npy"))

        # 加载监测节点数据
        if self.monitor_enabled:
            if self.monitor_use_simulated:
                # 直接从已保存的多节点水位中提取监测点位（shape: (n_events, monitor_dim, seq_length)）
                self.monitor_events = self.water_level_events[:, self.monitor_indices]
            else:
                # 使用独立保存的真实监测数据文件
                self.monitor_events = np.load(os.path.join(self.stgcn_dir, "stgcn_monitor.npy"))
        
        print(f"数据加载完成！")
        print(f"  降雨数据: {self.rainfall_events.shape}")
        print(f"  水位数据: {self.water_level_events.shape}")

    def _generate_dataset(self):
        """生成降雨事件和对应的多节点水位序列"""
        # 检查是否存在已保存的降雨数据
        rainfall_npy_path = os.path.join(self.stgcn_dir, "stgcn_rainfall.npy")
        
        if os.path.exists(rainfall_npy_path):
            print(f"检测到已保存的降雨数据: {rainfall_npy_path}")
            self.rainfall_events = np.load(rainfall_npy_path)
            print(f"  加载降雨数据形状: {self.rainfall_events.shape}")
            
            # 如果加载的事件数少于n_events，补充生成
            if len(self.rainfall_events) < self.n_events:
                print(f"  已有 {len(self.rainfall_events)} 个事件，需补充 {self.n_events - len(self.rainfall_events)} 个")
                additional_events = self.rainfall_generator.generate_multiple_events(
                    n_events=self.n_events - len(self.rainfall_events),
                    seq_length=self.seq_length,
                    rain_type="chicago",
                    min_duration=1,
                    max_duration=6,
                )
                self.rainfall_events = np.concatenate([self.rainfall_events, np.array(additional_events)])
                print(f"  补充后降雨数据形状: {self.rainfall_events.shape}")
            else:
                # 如果事件数足够，截取前n_events个
                self.rainfall_events = self.rainfall_events[:self.n_events]
                print(f"  使用降雨数据形状: {self.rainfall_events.shape}")
        else:
            print(f"生成 {self.n_events} 个降雨事件...")
            # 生成降雨事件
            self.rainfall_events = self.rainfall_generator.generate_multiple_events(
                n_events=self.n_events,
                seq_length=self.seq_length,
                rain_type="chicago",
                min_duration=1,
                max_duration=6,
            )

        # 批量模拟
        print(f"开始批量模拟 {len(self.rainfall_events)} 场降雨...")
        self.water_level_events = []
        self.monitor_events = []
        for i, rainfall in enumerate(self.rainfall_events):
            if (i + 1) % 10 == 0:
                print(f"  已模拟 {i+1}/{len(self.rainfall_events)} 个事件")

            try:
                result = self.simulator.run_swmm_simulation_all_nodes(
                    rainfall_mm_h=rainfall
                )
                event_water_levels = result["values"]
                if self.monitor_enabled:
                    monitor_levels = event_water_levels[self.monitor_indices]

                self.water_level_events.append(event_water_levels)
                if self.monitor_enabled:
                    self.monitor_events.append(monitor_levels)

            except Exception as e:
                print(f"事件 {i+1} 模拟失败: {e}")
                continue

        # 转换为numpy数组
        self.rainfall_events = np.array(self.rainfall_events)  # (n_events, seq_length) (100, 288)
       
        self.water_level_events = np.array(self.water_level_events)  # (n_events, num_nodes, seq_length) (100, 49, 288)
        if self.monitor_enabled:
            self.monitor_events = np.array(self.monitor_events)  # (n_events, monitor_nodes, seq_length) (100, 2, 288)

        print(f"\n数据集创建完成:")
        print(f"  降雨数据形状: {self.rainfall_events.shape}")
        print(f"  水位数据形状: {self.water_level_events.shape}")


    def _preprocess_data(self):
        """数据预处理"""
        # 标准化降雨数据
        self.rain_scaler = MinMaxScaler()
        rainfall_2d = self.rainfall_events.reshape(-1, 1)
        self.rainfall_scaled = self.rain_scaler.fit_transform(rainfall_2d).reshape(
            self.rainfall_events.shape
        )

        # 标准化水位数据
        self.water_scaler = MinMaxScaler()
        water_2d = self.water_level_events.reshape(-1, 1)
        self.water_level_scaled = self.water_scaler.fit_transform(water_2d).reshape(
            self.water_level_events.shape
        )

        # 标准化监测节点水位
        if self.monitor_enabled:
            monitor_2d = self.monitor_events.reshape(-1, 1)
            self.monitor_scaled = self.water_scaler.transform(monitor_2d).reshape(
                self.monitor_events.shape
            )

        # 处理NaN值
        if np.any(np.isnan(self.water_level_scaled)):
            self.water_level_scaled = np.nan_to_num(self.water_level_scaled)

        # 标准化DWF数据
        if self.dwf_enabled:
            self.dwf_scaler = MinMaxScaler()
            dwf_2d = self.dwf_events.reshape(-1, 1)
            self.dwf_scaled = self.dwf_scaler.fit_transform(dwf_2d).reshape(self.dwf_events.shape)

        # 构建邻接矩阵
        self._build_directed_weighted_adjacency()

        # 构建节点静态特征
        self._build_node_features()

    def _save_dataset(self):
        """保存数据集到当前目录"""
        print("保存数据集...")

        # # 保存图结构数据
        # np.savez(
        #     os.path.join(self.stgcn_dir, "stgcn_graph.npz"),
        #     adjacency=self.adj,
        #     node_names=self.node_names,
        #     node_features=self.node_features.numpy(),
        #     num_nodes=self.num_nodes,
        #     num_edges=self.num_edges,
        # )

        # 保存降雨数据
        np.save(os.path.join(self.stgcn_dir, "stgcn_rainfall.npy"), self.rainfall_events)

        # 保存水位数据
        np.save(os.path.join(self.stgcn_dir, "stgcn_water_level.npy"), self.water_level_events)

        if self.dwf_enabled:
            np.save(os.path.join(self.stgcn_dir, "stgcn_dwf.npy"), self.dwf_events)
        # 仅当监测数据为独立真实监测数据时，才保存 stgcn_monitor.npy
        # if self.monitor_enabled and not self.monitor_use_simulated:
        #     np.save(os.path.join(self.stgcn_dir, "stgcn_monitor.npy"), self.monitor_events)
        # 保存归一化参数
        # np.savez(
        #     os.path.join(self.stgcn_dir, "stgcn_scalers.npz"),
        #     rain_min=self.rain_scaler.data_min_,
        #     rain_max=self.rain_scaler.data_max_,
        #     water_min=self.water_scaler.data_min_,
        #     water_max=self.water_scaler.data_max_,
        # )

        print("数据集保存完成！")

    # def _build_adjacency_matrix(self):
    #     """构建邻接矩阵"""
    #     num_nodes = self.num_nodes
    #     edge_from = self.graph_data["edge_from"]
    #     edge_to = self.graph_data["edge_to"]

    #     adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    #     for u, v in zip(edge_from, edge_to):
    #         adj[u, v] = 1.0

    #     np.fill_diagonal(adj, 1.0)

    #     # 归一化
    #     D = np.diag(np.sum(adj, axis=1))
    #     D_inv_sqrt = np.linalg.inv(np.sqrt(D))
    #     self.adj = D_inv_sqrt @ adj @ D_inv_sqrt
    #     self.adj_tensor = torch.FloatTensor(self.adj)

    def _build_directed_weighted_adjacency(self):
        """构建有向加权邻接矩阵（符合排水管网物理特性）"""
        edge_from = np.array(self.graph_data["edge_from"])
        edge_to = np.array(self.graph_data["edge_to"])
        edge_length = np.array(self.graph_data["edge_length"])
        edge_diameter = np.array(self.graph_data["edge_diameter"])
        edge_roughness = np.array(self.graph_data["edge_roughness"])
        # 获取管道偏移量
        edge_in_offset = np.array(self.graph_data["edge_in_offset"])
        edge_out_offset = np.array(self.graph_data["edge_out_offset"])
        
        # 获取节点井底高程
        node_invert = self.graph_data["node_invert"]

        num_nodes = self.num_nodes
        edge_delay_steps = np.zeros(len(edge_from), dtype=np.int32)
        adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)

        edge_capacity = np.zeros(len(edge_from), dtype=np.float32)
        edge_slope_vals = np.zeros(len(edge_from), dtype=np.float32)
        edge_diameter_vals = np.zeros(len(edge_from), dtype=np.float32)
        edge_roughness_vals = np.zeros(len(edge_from), dtype=np.float32)
        edge_length_vals = np.zeros(len(edge_from), dtype=np.float32)

        for i in range(len(edge_from)):
            u = edge_from[i]
            v = edge_to[i]

            # 正确计算管道上下游高程
            upstream_elev = node_invert[u] + edge_in_offset[i]   # 上游井底 + InOffset
            downstream_elev = node_invert[v] + edge_out_offset[i] # 下游井底 + OutOffset

            # 计算坡度
            slope = (upstream_elev - downstream_elev) / edge_length[i]

            # 检查坡度是否合理
            if slope <= 0:
                print(f"警告: 管道 {i} ({u}→{v}) 坡度非正 ({slope:.4f})，使用最小坡度 0.001")
                slope = 0.001  # 使用最小坡度

            if slope > 1:
                print(f"警告: 管道 {i} ({u}→{v}) 坡度异常大 ({slope:.4f})，限制为 1")
                slope = 1.0

            # 计算水力传导能力（近似）
            capacity = (edge_diameter[i] ** (8 / 3)) * np.sqrt(slope) / edge_roughness[i]
            adj[u, v] = capacity
            edge_capacity[i] = capacity
            edge_slope_vals[i] = slope
            edge_diameter_vals[i] = edge_diameter[i]
            edge_roughness_vals[i] = edge_roughness[i]
            edge_length_vals[i] = edge_length[i]

            # 低坡度时可能出现倒灌/回流影响，按坡度设定一部分反向权重
            backflow_slope_thresh = 0.01  # 可调整阈值（单位：高程/长度）
            reverse_coef = 0.5  # 最大反向权重占上游传导能力的比例
            if slope < backflow_slope_thresh and slope > 0:
                reverse_ratio = min(1.0, (backflow_slope_thresh - slope) / backflow_slope_thresh) * reverse_coef
                adj[v, u] += capacity * reverse_ratio

            # 计算传输时延: 近似用Manning公式估算速度
            velocity = (edge_diameter[i] ** (2 / 3)) * np.sqrt(slope) / edge_roughness[i]
            if velocity <= 1e-6:
                velocity = 1e-6
            travel_time_min = edge_length[i] / velocity / 60.0
            edge_delay_steps[i] = max(1, int(round(travel_time_min / self.time_step_min)))

        max_capacity = max(np.max(edge_capacity), 1e-9)
        max_diameter = max(np.max(edge_diameter_vals), 1e-9)
        max_roughness = max(np.max(edge_roughness_vals), 1e-9)
        max_length = max(np.max(edge_length_vals), 1e-9)

        max_delay = int(np.max(edge_delay_steps))
        
        # 使用稀疏格式存储：字典 {delay: [(u, v, weight), ...]}
        delay_adj_sparse = {d: [] for d in range(max_delay + 1)}
        delay_edge_features_sparse = {d: [] for d in range(max_delay + 1)}

        for i in range(len(edge_from)):
            u = edge_from[i]
            v = edge_to[i]
            delay = edge_delay_steps[i]
            
            # 存储非零边
            delay_adj_sparse[delay].append((v, u, adj[u, v]))
            delay_edge_features_sparse[delay].append((
                v, u,
                edge_capacity[i] / max_capacity,
                edge_slope_vals[i],
                edge_diameter_vals[i] / max_diameter,
                edge_roughness_vals[i] / max_roughness,
                edge_length_vals[i] / max_length,
            ))

        # 自环放在 delay=0
        for i in range(num_nodes):
            delay_adj_sparse[0].append((i, i, 1.0))
            delay_edge_features_sparse[0].append((i, i, 1.0, 0.0, 0.0, 0.0, 0.0))

        # 转换为PyTorch稀疏张量
        indices_list = []
        values_list = []
        edge_feat_list = []
        
        all_values = []
        for d in range(max_delay + 1):
            for item in delay_adj_sparse[d]:
                all_values.append(item[2])
        
        global_max = max(all_values) if all_values else 1.0
        
        for d in range(max_delay + 1):
            for item in delay_adj_sparse[d]:
                u, v, w = item
                indices_list.append([d, v, u])
                values_list.append(w / global_max)
            
            for item in delay_edge_features_sparse[d]:
                u, v, cap, slope, diam, rough, length = item
                edge_feat_list.append([d, v, u, cap, slope, diam, rough, length])
        
        # 创建稀疏张量 (D, N, N)
        if indices_list:
            indices = torch.LongTensor(indices_list).t()  # (3, num_nonzero)
            values = torch.FloatTensor(values_list)
            self.adj_sparse = torch.sparse_coo_tensor(
                indices, values, 
                size=(max_delay + 1, num_nodes, num_nodes)
            ).coalesce()  # 必须coalesce才能获取indices
        else:
            self.adj_sparse = torch.sparse_coo_tensor(
                torch.empty((3, 0), dtype=torch.long),
                torch.empty(0, dtype=torch.float32),
                size=(max_delay + 1, num_nodes, num_nodes)
            ).coalesce()
        
        # 创建边特征稀疏张量 (D, N, N, 5)
        if edge_feat_list:
            edge_indices = torch.LongTensor([[item[0], item[1], item[2]] for item in edge_feat_list]).t()
            edge_values = torch.FloatTensor([[item[3], item[4], item[5], item[6], item[7]] for item in edge_feat_list])
            self.edge_features_sparse = torch.sparse_coo_tensor(
                edge_indices, edge_values,
                size=(max_delay + 1, num_nodes, num_nodes, 5)
            ).coalesce()  # 必须coalesce
        else:
            self.edge_features_sparse = torch.sparse_coo_tensor(
                torch.empty((3, 0), dtype=torch.long),
                torch.empty((0, 5), dtype=torch.float32),
                size=(max_delay + 1, num_nodes, num_nodes, 5)
            ).coalesce()

        # 保留稠密格式用于兼容（可选，调试时使用）
        self.adj = None  # 不再保存稠密矩阵
        self.adj_tensor = self.adj_sparse  # 使用稀疏张量
        self.edge_features = self.edge_features_sparse
        
        self.edge_feat_dim = 5
        self.max_delay_steps = max_delay
        self.edge_delay_steps = edge_delay_steps

        # 保存稀疏图结构数据
        sparse_data = {
            'adj_indices': self.adj_sparse.indices().numpy(),
            'adj_values': self.adj_sparse.values().numpy(),
            'adj_size': self.adj_sparse.shape,
            'edge_feat_indices': self.edge_features_sparse.indices().numpy(),
            'edge_feat_values': self.edge_features_sparse.values().numpy(),
            'edge_feat_size': self.edge_features_sparse.shape,
            'num_nodes': self.num_nodes,
            'num_edges': self.num_edges,
        }
        np.savez(
            os.path.join(self.stgcn_dir, "stgcn_graph_sparse.npz"),
            **sparse_data
        )

    def _build_node_features(self):
        """构建节点静态特征"""
        node_invert = self.graph_data["node_invert"]
        node_depth = self.graph_data["node_depth"]

        scaler = MinMaxScaler()
        features = np.column_stack([node_invert, node_depth])
        features_scaled = scaler.fit_transform(features)

        self.node_features = torch.FloatTensor(features_scaled)  # (num_nodes, 2)
        self.node_feat_dim = 2

    def __len__(self):
        return len(self.rainfall_events)

    def __getitem__(self, idx):
        """
        Returns:
            rainfall: (seq_length, 1) 降雨序列
            water_level: (num_nodes, seq_length) 多节点水位序列
            dwf: (num_nodes, seq_length) DWF序列
            monitor: (monitor_dim, seq_length) 监测节点序列
        """
        rainfall = torch.FloatTensor(self.rainfall_scaled[idx]).unsqueeze(
            -1
        )  # (seq_length, 1) (288, 1)
        water_level = torch.FloatTensor(
            self.water_level_scaled[idx]
        )  # (num_nodes, seq_length) (49, 288)

        dwf = torch.FloatTensor(self.dwf_scaled) if self.dwf_enabled else None   # (num_nodes, seq_length) (49, 288)
        monitor = torch.FloatTensor(self.monitor_scaled[idx]) if self.monitor_enabled else None  # (monitor_nodes, seq_length) (2, 288)
        return rainfall, water_level, dwf, monitor


class STGCNDataLoader:
    """
    STGCN数据加载器
    """

    def __init__(self, dataset, batch_size=16, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(dataset))

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

        for i in range(0, len(self.dataset), self.batch_size):
            batch_indices = self.indices[i : i + self.batch_size]

            # 收集批次数据
            rain_batch = []
            water_batch = []
            dwf_batch = []
            monitor_batch = []

            for idx in batch_indices:
                rain, water, dwf, monitor = self.dataset[idx]
                rain_batch.append(rain)
                water_batch.append(water)
                if self.dataset.dwf_enabled:
                    dwf_batch.append(dwf)
                if self.dataset.monitor_enabled:
                    monitor_batch.append(monitor)

            # 转换为张量
            rain_batch = torch.stack(rain_batch)  # (batch_size, seq_length, 1)    (16, 288, 1)
            water_batch = torch.stack(water_batch) # (batch_size, num_nodes, seq_length)    (16, 49, 288)
            water_batch = water_batch.unsqueeze(-1)  # (batch_size, num_nodes, seq_length, 1)    (16, 49, 288, 1)

            if self.dataset.dwf_enabled:
                dwf_batch = torch.stack(dwf_batch)  # (batch_size, num_nodes, seq_length)    (16, 49, 288)
                dwf_batch = dwf_batch.unsqueeze(-1)  # (batch_size, num_nodes, seq_length, 1)    (16, 49, 288, 1)
            else:
                dwf_batch = None

            if self.dataset.monitor_enabled:
                monitor_batch = torch.stack(monitor_batch)  # (batch_size, monitor_nodes, seq_length)    (16, 2, 288)
                monitor_batch = monitor_batch.unsqueeze(-1)  # (batch_size, monitor_nodes, seq_length, 1)    (16, 2, 288, 1)
            else:
                monitor_batch = None

            # 调试信息
            # print(f"DEBUG - Batch shapes:")
            # print(f"  rain_batch: {rain_batch.shape}")
            # print(f"  water_batch: {water_batch.shape}")
            # if dwf_batch is not None:
            #     print(f"  dwf_batch: {dwf_batch.shape}")
            # if monitor_batch is not None:
            #     print(f"  monitor_batch: {monitor_batch.shape}")

            yield rain_batch, water_batch, dwf_batch, monitor_batch, self.dataset.adj_tensor, self.dataset.node_features


    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


if __name__ == "__main__":
    try:
        print("\n=== 创建数据集 ===")
        simulator = SWMMSimulator(template_inp_path='template.inp')
        dataset = STGCNDataset(
            n_events=100,
            seq_length=288,
            time_step_min=5,
            swmm_simulator=simulator,
            dwf_enabled=True  # 启用DWF数据
        )
        stgcn_dir = os.path.dirname(os.path.abspath(__file__))
        # 加载降雨数据
        if os.path.exists(os.path.join(stgcn_dir, "stgcn_rainfall.npy")):
            rainfall = np.load(os.path.join(stgcn_dir, "stgcn_rainfall.npy"))
            print(f"降雨数据形状: {rainfall.shape}")
            # 显示前5个事件的前10个时间步
            # print("\n前5个降雨事件的前10个时间步:")
            # print(rainfall[:5, :10])
            # 保存为 CSV
            np.savetxt(os.path.join(stgcn_dir, 'stgcn_rainfall.csv'), rainfall, fmt='%.6f', delimiter=',', comments='')
            # print("\n已保存为 stgcn_rainfall.csv")
       
        # 加载水位数据
        if os.path.exists(os.path.join(stgcn_dir, "stgcn_water_level.npy")):
            water_level = np.load(os.path.join(stgcn_dir, "stgcn_water_level.npy"))
            print(f"水位数据形状: {water_level.shape}")  # (n_events, num_nodes, seq_length)

            # 显示第一个事件的前10个节点的前5个时间步
            # print("\n第一个事件的前10个节点的前5个时间步:")
            # print(water_level[0, :10, :5])

            # 保存每个事件为单独的 CSV
            # for i in range(min(5, water_level.shape[0])):
            #     np.savetxt(f'water_level_event_{i}.csv', water_level[i], delimiter=',')
            # print("\n已保存前5个事件的水位数据为 CSV")
            np.savetxt(os.path.join(stgcn_dir, 'water_level_event_0.csv'), water_level[0], fmt='%.6f', delimiter=',', comments='')

        if os.path.exists(os.path.join(stgcn_dir, "stgcn_dwf.npy")):
            dwf = np.load(os.path.join(stgcn_dir, "stgcn_dwf.npy"))
            print(f"DWF数据形状: {dwf.shape}")
            np.savetxt(os.path.join(stgcn_dir, 'stgcn_dwf.csv'), dwf, fmt='%.6f', delimiter=',', comments='')
        # 加载图结构数据
        if os.path.exists(os.path.join(stgcn_dir, "stgcn_graph.npz")):
            graph_data = np.load(os.path.join(stgcn_dir, "stgcn_graph.npz"))
            
            # 查看包含哪些数组
            print("npz 文件包含的数组:")
            for key in graph_data.keys():
                print(f"  {key}: {graph_data[key].shape}")

            # 显示邻接矩阵（前10x10）
            adj = graph_data['adjacency']
            print(adj)

            # 显示节点名称
            # node_names = graph_data['node_names']
            # print(f"\n节点名称: {node_names}")

            # 保存邻接矩阵为 CSV
            np.savetxt(os.path.join(stgcn_dir, 'stgcn_adjacency_matrix.csv'), adj, fmt='%.6f', delimiter=',', comments='')
            # print("\n邻接矩阵已保存为 adjacency_matrix.csv")

    except Exception as e:
        print(f"\n=== 训练出错: {e} ===")
        import traceback
        traceback.print_exc()