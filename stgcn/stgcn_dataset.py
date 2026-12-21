from datetime import datetime
from typing import OrderedDict
from sklearn.preprocessing import MinMaxScaler

import numpy as np
import torch
from torch.utils.data import Dataset
import os
import sys
from swmm import SWMMSimulator, resolve_inp_path, RainfallGenerator

def get_stgcn_dir():
    """获取 stgcn 目录（兼容开发和打包环境）"""
    if getattr(sys, "frozen", False):
        # 打包后：返回 exe 所在目录下的 stgcn 子目录
        return os.path.join(os.path.dirname(sys.executable), "stgcn")
    # 开发环境：返回当前文件所在目录
    return os.path.dirname(os.path.abspath(__file__))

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
        output_type: str = 'node',  # 输出要素类型，默认为'node'
        output_variable: str = 'depth',  # 输出变量类型，默认为'depth'
        load_from_disk: bool = True,  # 新增：是否优先从磁盘加载
        dwf_enabled: bool = True,  # 新增：是否启用DWF
        monitor_nodes: list | None = None,  # 新增：监测节点列表
        monitor_use_simulated: bool = True,  # 新增：是否使用模拟的结果（stgcn_output.npy）作为监测数据
        key_nodes: list | None = None,  # 新增：关键节点列表（子图训练）
        dataset_dir: str | None = None,  # 数据集文件目录，默认 stgcn 目录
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
            key_nodes: 关键节点列表（只保存和训练这些节点）
            dataset_dir: 降雨和模拟结果 NPY 文件目录
        """
        self.n_events = n_events
        self.seq_length = seq_length
        self.time_step_min = time_step_min
        self.dwf_enabled = dwf_enabled
        self.monitor_nodes = monitor_nodes or []
        self.key_nodes = key_nodes or []
        # 如果 True 则从已保存的模拟输出数据（stgcn_output.npy / output_events）中提取监测点位序列
        # 如果 False 则期望从/保存到独立的 stgcn_monitor.npy（真实监测数据）
        self.monitor_use_simulated = monitor_use_simulated

        self.stgcn_dir = get_stgcn_dir()
        self.dataset_dir = os.path.abspath(dataset_dir) if dataset_dir else self.stgcn_dir
        os.makedirs(self.dataset_dir, exist_ok=True)
        self.template_inp_path = resolve_inp_path('template.inp')
        # 创建降雨生成器
        self.rainfall_generator = RainfallGenerator(time_step_min=time_step_min)

        # 创建SWMM模拟器（如果未提供）
        if swmm_simulator is None:
            self.simulator = SWMMSimulator(template_inp_path=self.template_inp_path, output_type=output_type, output_variable=output_variable)
        else:
            self.simulator = swmm_simulator

        # 读取管网拓扑信息
        self.graph_data = self._read_swmm_inp(self.template_inp_path)
        self.full_num_nodes = self.graph_data["num_nodes"]            # 原始节点总数
        self.full_num_edges = self.graph_data["num_edges"]            # 原始边数量
        self.full_node_names = self.graph_data["node_names"].copy()   # 原始节点ID列表

        # 子图模式：只保留关键节点
        if self.key_nodes:
            self.node_names = [name for name in self.key_nodes if name in self.full_node_names]
            self.num_nodes = len(self.node_names)
            print(f"\n子图模式:")
            print(f"  原始节点数: {self.full_num_nodes}")
            print(f"  关键节点数: {self.num_nodes}")
            print(f"  内存节省: {(1 - self.num_nodes / self.full_num_nodes) * 100:.1f}%")
        else:
            self.node_names = self.full_node_names.copy()
            self.num_nodes = self.full_num_nodes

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
            self._read_dwf_from_inp(self.template_inp_path)
        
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
            os.path.join(self.dataset_dir, "stgcn_rainfall.npy"),
            os.path.join(self.dataset_dir, "stgcn_output.npy"),
        ]
        if self.dwf_enabled:
            required_files.append(os.path.join(self.dataset_dir, "stgcn_dwf.npy"))
        # 只有在启用监测节点且不使用模拟数据作为监测数据时，才要求存在 stgcn_monitor.npy
        if self.monitor_enabled and not self.monitor_use_simulated:
            required_files.append(os.path.join(self.dataset_dir, "stgcn_monitor.npy"))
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
        rainfall_data = np.load(os.path.join(self.dataset_dir, "stgcn_rainfall.npy"), allow_pickle=True).item()
        self.rainfall_events = rainfall_data['rainfall']
        self.rainfall_time_info = rainfall_data.get('time_info', [])
        
        # 加载模拟输出数据
        self.output_events = np.load(os.path.join(self.dataset_dir, "stgcn_output.npy"))
        
        # 加载DWF数据
        if self.dwf_enabled:
            self.dwf_events = np.load(os.path.join(self.dataset_dir, "stgcn_dwf.npy"))

        # 加载监测节点数据
        if self.monitor_enabled:
            if self.monitor_use_simulated:
                # monitor_indices已经是子图索引，直接使用
                self.monitor_events = self.output_events[:, self.monitor_indices]
            else:
                # 使用独立保存的真实监测数据文件
                self.monitor_events = np.load(os.path.join(self.dataset_dir, "stgcn_monitor.npy"))
        
        print(f"数据加载完成！")
        print(f"  降雨数据: {self.rainfall_events.shape}")
        print(f"  模拟结果数据: {self.output_events.shape}")

    def _generate_dataset(self):
        """生成降雨事件和对应的多节点模拟输出序列"""
        # 检查是否存在已保存的降雨数据
        rainfall_npy_path = os.path.join(self.dataset_dir, "stgcn_rainfall.npy")
        
        if os.path.exists(rainfall_npy_path):
            print(f"检测到已保存的降雨数据: {rainfall_npy_path}")
            rainfall_data = np.load(rainfall_npy_path, allow_pickle=True).item()
            self.rainfall_events = rainfall_data['rainfall']
            self.rainfall_time_info = rainfall_data.get('time_info', [])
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
                
                # 补充时间信息（默认时间）
                default_start = "01/01/2026 00:00:00"
                default_end = "01/02/2026 00:00:00"
                additional_time_info = [
                    {
                        'start_time': default_start,
                        'end_time': default_end
                    }
                    for _ in range(self.n_events - len(self.rainfall_time_info))
                ]
                self.rainfall_time_info.extend(additional_time_info)
                
                print(f"  补充后降雨数据形状: {self.rainfall_events.shape}")
            else:
                # 如果事件数足够，截取前n_events个
                self.rainfall_events = self.rainfall_events[:self.n_events]
                self.rainfall_time_info = self.rainfall_time_info[:self.n_events]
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
            
            # 生成默认时间信息
            default_start = "01/01/2026 00:00:00"
            default_end = "01/02/2026 00:00:00"
            self.rainfall_time_info = [
                {
                    'start_time': default_start,
                    'end_time': default_end
                }
                for _ in range(self.n_events)
            ]

        # 批量模拟
        print(f"开始批量模拟 {len(self.rainfall_events)} 场降雨...")
        self.output_events = []
        self.monitor_events = []
        failed_indices = []  # 记录失败的事件索引
        
        for i, rainfall in enumerate(self.rainfall_events):
            if (i + 1) % 10 == 0:
                print(f"  已模拟 {i+1}/{len(self.rainfall_events)} 个事件")

            try:
                # 获取降雨开始时间
                start_datetime = None
                if hasattr(self, 'rainfall_time_info') and i < len(self.rainfall_time_info):
                    time_info = self.rainfall_time_info[i]
                    if time_info.get('start_time'):
                        # 尝试多种时间格式
                        for fmt in ['%Y-%m-%d %H:%M:%S', '%m/%d/%Y %H:%M:%S']:
                            try:
                                start_datetime = datetime.strptime(time_info['start_time'], fmt)
                                break
                            except ValueError:
                                continue
                
                result = self.simulator.run_swmm_simulation_all_nodes(
                    rainfall_mm_h=rainfall,
                    start_datetime=start_datetime
                )
                all_node_values = result["values"]
                sim_node_names = result.get("node_names", self.full_node_names)

                # 子图模式：只提取关键节点的模拟输出
                if self.key_nodes:
                    key_indices = []
                    for name in self.key_nodes:
                        if name in sim_node_names:
                            key_indices.append(sim_node_names.index(name))
                        elif name in self.full_node_names:
                            key_indices.append(self.full_node_names.index(name))

                    if key_indices:
                        event_values = all_node_values[key_indices]
                    else:
                        print(f"警告: 没有找到关键节点，保存所有节点")
                        event_values = all_node_values
                else:
                    event_values = all_node_values

                if self.monitor_enabled:
                    monitor_values = event_values[self.monitor_indices]

                self.output_events.append(event_values)
                if self.monitor_enabled:
                    self.monitor_events.append(monitor_values)

            except Exception as e:
                print(f"事件 {i+1} 模拟失败: {e}")
                failed_indices.append(i)
                continue
        
        # 移除失败事件对应的降雨数据和时间信息
        if failed_indices:
            print(f"\n移除 {len(failed_indices)} 个失败事件的数据...")
            # 从后往前移除，避免索引变化
            for idx in sorted(failed_indices, reverse=True):
                self.rainfall_events = np.delete(self.rainfall_events, idx, axis=0)
                if hasattr(self, 'rainfall_time_info') and idx < len(self.rainfall_time_info):
                    self.rainfall_time_info.pop(idx)
            print(f"  剩余有效事件数: {len(self.rainfall_events)}")

        # 转换为numpy数组
        self.rainfall_events = np.array(self.rainfall_events)  # (n_events, seq_length)
       
        self.output_events = np.array(self.output_events)  # (n_events, num_key_nodes, seq_length)
        if self.monitor_enabled:
            self.monitor_events = np.array(self.monitor_events)  # (n_events, monitor_nodes, seq_length)

        print(f"\n数据集创建完成:")
        print(f"  降雨数据形状: {self.rainfall_events.shape}")
        print(f"  模拟结果数据: {self.output_events.shape}")
        if self.key_nodes:
            print(f"  关键节点数: {len(self.key_nodes)} (原节点数: {self.full_num_nodes})")
            print(f"  内存节省: {(1 - len(self.key_nodes) / self.full_num_nodes) * 100:.1f}%")


    def _preprocess_data(self):
        """数据预处理"""
        # 标准化降雨数据
        self.rain_scaler = MinMaxScaler()
        rainfall_2d = self.rainfall_events.reshape(-1, 1)
        self.rainfall_scaled = self.rain_scaler.fit_transform(rainfall_2d).reshape(
            self.rainfall_events.shape
        )

        # 标准化模拟输出数据
        self.output_scaler = MinMaxScaler()
        output_2d = self.output_events.reshape(-1, 1)
        self.output_scaled = self.output_scaler.fit_transform(output_2d).reshape(
            self.output_events.shape
        )

        # 标准化监测节点水位
        if self.monitor_enabled:
            if self.monitor_events.size > 0:
                monitor_2d = self.monitor_events.reshape(-1, 1)
                self.monitor_scaled = self.output_scaler.transform(monitor_2d).reshape(
                    self.monitor_events.shape
                )
            else:
                print("警告: 监测节点数据为空，禁用监测功能")
                self.monitor_enabled = False
                self.monitor_scaled = None

        # 处理NaN值
        if np.any(np.isnan(self.output_scaled)):
            self.output_scaled = np.nan_to_num(self.output_scaled)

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

        # 保存降雨数据（包含时间信息）
        save_data = {
            'rainfall': self.rainfall_events,
            'time_info': getattr(self, 'rainfall_time_info', []),
            'time_step_min': 5,
            'sequence_length': self.seq_length
        }
        np.save(os.path.join(self.dataset_dir, "stgcn_rainfall.npy"), save_data)

        # 保存模拟输出数据
        np.save(os.path.join(self.dataset_dir, "stgcn_output.npy"), self.output_events)

        if self.dwf_enabled:
            np.save(os.path.join(self.dataset_dir, "stgcn_dwf.npy"), self.dwf_events)
        # 仅当监测数据为独立真实监测数据时，才保存 stgcn_monitor.npy
        # if self.monitor_enabled and not self.monitor_use_simulated:
        #     np.save(os.path.join(self.stgcn_dir, "stgcn_monitor.npy"), self.monitor_events)
        # 保存归一化参数
        # np.savez(
        #     os.path.join(self.stgcn_dir, "stgcn_scalers.npz"),
        #     rain_min=self.rain_scaler.data_min_,
        #     rain_max=self.rain_scaler.data_max_,
        #     output_min=self.output_scaler.data_min_,
        #     output_max=self.output_scaler.data_max_,
        # )

        print("数据集保存完成！")

    def _build_directed_weighted_adjacency(self):
        """构建有向加权邻接矩阵（子图模式只保留关键节点之间的边）"""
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

        # 构建全图索引到子图索引的映射
        full_to_sub_idx = {}
        if self.key_nodes:
            for i, name in enumerate(self.node_names):
                full_to_sub_idx[self.full_node_names.index(name)] = i

        for i in range(len(edge_from)):
            u_full = edge_from[i]
            v_full = edge_to[i]

            # 子图模式：只保留两端都是关键节点的边
            if self.key_nodes:
                if u_full not in full_to_sub_idx or v_full not in full_to_sub_idx:
                    continue
                u = full_to_sub_idx[u_full]
                v = full_to_sub_idx[v_full]
            else:
                u = u_full
                v = v_full

            # 正确计算管道上下游高程
            upstream_elev = node_invert[u_full] + edge_in_offset[i]   # 上游井底 + InOffset
            downstream_elev = node_invert[v_full] + edge_out_offset[i] # 下游井底 + OutOffset

            # 计算坡度
            slope = (upstream_elev - downstream_elev) / edge_length[i]

            # 检查坡度是否合理
            if slope <= 0:
                print(f"警告: 管道 {i} ({u_full}→{v_full}) 坡度非正 ({slope:.4f})，使用最小坡度 0.001")
                slope = 0.001  # 使用最小坡度

            if slope > 1:
                print(f"警告: 管道 {i} ({u_full}→{v_full}) 坡度异常大 ({slope:.4f})，限制为 1")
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

        max_capacity = max(np.max(edge_capacity), 1e-9) if len(edge_capacity) > 0 else 1e-9
        max_diameter = max(np.max(edge_diameter_vals), 1e-9) if len(edge_diameter_vals) > 0 else 1e-9
        max_roughness = max(np.max(edge_roughness_vals), 1e-9) if len(edge_roughness_vals) > 0 else 1e-9
        max_length = max(np.max(edge_length_vals), 1e-9) if len(edge_length_vals) > 0 else 1e-9

        max_delay = int(np.max(edge_delay_steps)) if len(edge_delay_steps) > 0 else 1
        
        # 使用稀疏格式存储：字典 {delay: [(u, v, weight), ...]}
        delay_adj_sparse = {d: [] for d in range(max_delay + 1)}
        delay_edge_features_sparse = {d: [] for d in range(max_delay + 1)}

        for i in range(len(edge_from)):
            u_full = edge_from[i]
            v_full = edge_to[i]

            if self.key_nodes:
                if u_full not in full_to_sub_idx or v_full not in full_to_sub_idx:
                    continue
                u = full_to_sub_idx[u_full]
                v = full_to_sub_idx[v_full]
            else:
                u = u_full
                v = v_full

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
            'num_edges': self.full_num_edges,
        }
        np.savez(
            os.path.join(self.stgcn_dir, "stgcn_graph_sparse.npz"),
            **sparse_data
        )

    def _build_node_features(self):
        """构建节点静态特征（子图模式只保留关键节点的特征）"""
        node_invert = self.graph_data["node_invert"]
        node_depth = self.graph_data["node_depth"]

        if self.key_nodes:
            sub_invert = []
            sub_depth = []
            for name in self.node_names:
                idx = self.full_node_names.index(name)
                sub_invert.append(node_invert[idx])
                sub_depth.append(node_depth[idx])
            features = np.column_stack([sub_invert, sub_depth])
        else:
            features = np.column_stack([node_invert, node_depth])

        scaler = MinMaxScaler()
        features_scaled = scaler.fit_transform(features)

        self.node_features = torch.FloatTensor(features_scaled)  # (num_nodes, 2)
        self.node_feat_dim = 2

    def __len__(self):
        return len(self.rainfall_events)

    def __getitem__(self, idx):
        """
        Returns:
            rainfall: (seq_length, 1) 降雨序列
            output: (num_nodes, seq_length) 输出序列
            dwf: (num_nodes, seq_length) DWF序列
            monitor: (monitor_dim, seq_length) 监测节点序列
        """
        rainfall = torch.FloatTensor(self.rainfall_scaled[idx]).unsqueeze(
            -1
        )  # (seq_length, 1) (288, 1)
        output = torch.FloatTensor(
            self.output_scaled[idx]
        )  # (num_nodes, seq_length) (49, 288)

        dwf = torch.FloatTensor(self.dwf_scaled) if self.dwf_enabled else None   # (num_nodes, seq_length) (49, 288)
        monitor = torch.FloatTensor(self.monitor_scaled[idx]) if self.monitor_enabled else None  # (monitor_nodes, seq_length) (2, 288)
        return rainfall, output, dwf, monitor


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
            output_batch = []
            dwf_batch = []
            monitor_batch = []

            for idx in batch_indices:
                rain, output, dwf, monitor = self.dataset[idx]
                rain_batch.append(rain)
                output_batch.append(output)
                if self.dataset.dwf_enabled:
                    dwf_batch.append(dwf)
                if self.dataset.monitor_enabled:
                    monitor_batch.append(monitor)

            # 转换为张量
            rain_batch = torch.stack(rain_batch)  # (batch_size, seq_length, 1)    (16, 288, 1)
            output_batch = torch.stack(output_batch) # (batch_size, num_nodes, seq_length)    (16, 49, 288)
            output_batch = output_batch.unsqueeze(-1)  # (batch_size, num_nodes, seq_length, 1)    (16, 49, 288, 1)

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


            yield rain_batch, output_batch, dwf_batch, monitor_batch, self.dataset.adj_tensor, self.dataset.node_features


    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size