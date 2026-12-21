
import numpy as np
from datetime import datetime, timedelta
import os
import sys
import tempfile
from typing import List, Dict, Tuple, Optional
from swmm_api import SwmmInput, SwmmOutput, SwmmReport, read_inp_file, read_out_file
from swmm_api.input_file.sections import RainGage, Timeseries, TimeseriesData


def get_swmm_dir():
    """获取 SWMM 目录（兼容开发和打包环境）"""
    # 检查是否为打包后的环境
    if getattr(sys, "frozen", False):
        # 打包后：exe 所在目录的 swmm 子目录
        return os.path.join(os.path.dirname(sys.executable), "swmm")
    # 开发环境：当前文件所在目录
    return os.path.dirname(os.path.abspath(__file__))

SWMM_DIR = get_swmm_dir()


def resolve_inp_path(path: Optional[str] = None, default_name: str = 'template.inp') -> str:
    """Resolve a SWMM input file path relative to the swmm package directory."""
    if not path:
        path = default_name

    if os.path.isabs(path):
        return path

    return os.path.abspath(os.path.join(SWMM_DIR, path))


class SWMMSimulator:
    """
    SWMM模拟器类，用于调用SWMM进行管网模拟
    支持输出单个节点或所有节点的数据
    """
    
    def __init__(self, template_inp_path: str = None, output_dir: str = None,
                 output_element: str = 'J1', output_type: str = 'node', output_variable: str = 'depth'):
        """
        初始化SWMM模拟器
        
        参数:
            template_inp_path: SWMM模板文件路径
            output_dir: 输出目录
            output_element: 输出要素ID（用于单节点输出模式）
            output_type: 输出要素类型, 'node','link','subcatchment'，默认为'node'，且暂不支持其他类型
            output_variable: 输出变量类型，可选值：'depth'(水位), 'flow'(流量)，'flooding'(溢流)等，默认为'depth'
        """
        self.template_inp_path = resolve_inp_path(template_inp_path)
        self.output_dir = output_dir
        self.output_element = output_element
        self.output_type = output_type
        self.output_variable = output_variable

        if output_dir is not None and not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def run_swmm_simulation(self, rainfall_mm_h: np.ndarray, 
                           start_datetime: datetime = None,
                           time_step_min: int = 5) -> Dict:
        """
        运行SWMM模拟（单节点模式）
        
        参数:
            rainfall_mm_h: 降雨强度序列 (mm/h)
            start_datetime: 模拟开始时间
            time_step_min: 时间步长 (分钟)
            
        返回:
            模拟结果字典（单个节点）
        """
        # 设置开始时间
        if start_datetime is None:
            start_datetime = datetime(2026, 1, 1, 0, 0, 0)
        
        # 计算模拟时长
        duration_hours = len(rainfall_mm_h) * time_step_min / 60
        end_datetime = start_datetime + timedelta(hours=duration_hours)
                
        try:
            # 创建临时目录
            if self.output_dir is None:
                output_dir = tempfile.mkdtemp()
            else:
                output_dir = self.output_dir
            
            # 生成SWMM输入文件
            inp_path = os.path.join(output_dir, 'swmm_model.inp')
            self._create_swmm_input_file(inp_path, rainfall_mm_h, 
                                        start_datetime, end_datetime, time_step_min)
            
            # 运行SWMM模拟
            result = self._run_swmm_executable(inp_path, output_dir)
            
            # 清理临时文件
            if self.output_dir is None:
                self._cleanup_temp_files(output_dir)
            
            return result
            
        except Exception as e:
            print(f"SWMM模拟失败: {e}")
    
    def run_swmm_simulation_all_nodes(self, rainfall_mm_h: np.ndarray, 
                                     start_datetime: datetime = None,
                                     time_step_min: int = 5) -> Dict:
        """
        运行SWMM模拟（多节点模式）- 一次模拟获取所有节点数据
        
        参数:
            rainfall_mm_h: 降雨强度序列 (mm/h)
            start_datetime: 模拟开始时间
            time_step_min: 时间步长 (分钟)
            
        返回:
            模拟结果字典（所有节点）
            结构: {'node_names': [...], 'values': np.ndarray (num_nodes, seq_length), 'timestamps': [...]}
        """
        # 设置开始时间
        if start_datetime is None:
            start_datetime = datetime(2026, 1, 1, 0, 0, 0)
        
        # 计算模拟时长
        duration_hours = len(rainfall_mm_h) * time_step_min / 60
        end_datetime = start_datetime + timedelta(hours=duration_hours)
                
        try:
            # 创建临时目录
            if self.output_dir is None:
                output_dir = tempfile.mkdtemp()
            else:
                output_dir = self.output_dir
            
            # 生成SWMM输入文件
            inp_path = os.path.join(output_dir, 'swmm_model.inp')
            self._create_swmm_input_file(inp_path, rainfall_mm_h, 
                                        start_datetime, end_datetime, time_step_min)
            
            # 运行SWMM模拟
            result = self._run_swmm_executable_all_nodes(inp_path, output_dir)
            
            # 清理临时文件
            if self.output_dir is None:
                self._cleanup_temp_files(output_dir)
            
            return result
            
        except Exception as e:
            print(f"SWMM模拟失败: {e}")
    
    def _create_swmm_input_file(self, inp_path: str, rainfall_mm_h: np.ndarray,
                               start_datetime: datetime, end_datetime: datetime,
                               time_step_min: int):
        """创建SWMM输入文件"""
        
        # 读取模板文件或使用默认模板
        with open(self.template_inp_path, 'r', encoding='utf-8') as f:
            inp_content = f.read()
        
        # 替换OPTIONS中的模拟起止时间
        inp_content = self._update_options_times(inp_content, start_datetime, end_datetime)
        
        # 生成降雨时间序列数据
        timeseries_data = self._generate_timeseries_data(rainfall_mm_h, 
                                                         start_datetime, 
                                                         time_step_min)
        
        # 替换时间序列部分
        ts_start = inp_content.find('[TIMESERIES]')
        if ts_start != -1:
            ts_end = inp_content.find('\n[', ts_start + 1)
            if ts_end == -1:
                ts_end = len(inp_content)
            
            new_ts_section = f"[TIMESERIES]\n{timeseries_data}\n"
            inp_content = inp_content[:ts_start] + new_ts_section + inp_content[ts_end:]
        
        # 写入文件
        with open(inp_path, 'w', encoding='utf-8') as f:
            f.write(inp_content)
    
    def _update_options_times(self, inp_content: str, start_datetime: datetime, end_datetime: datetime) -> str:
        """更新OPTIONS部分的时间设置"""
        options_start = inp_content.find('[OPTIONS]')
        if options_start == -1:
            return inp_content
        
        # 找到OPTIONS节的结束位置
        options_end = inp_content.find('\n[', options_start + 1)
        if options_end == -1:
            options_end = len(inp_content)
        
        options_section = inp_content[options_start:options_end]
        
        # 格式化日期和时间
        start_date = start_datetime.strftime('%m/%d/%Y')
        start_time = start_datetime.strftime('%H:%M:%S')
        end_date = end_datetime.strftime('%m/%d/%Y')
        end_time = end_datetime.strftime('%H:%M:%S')
        
        # 更新或添加时间选项
        options_to_update = {
            'START_DATE': start_date,
            'START_TIME': start_time,
            'END_DATE': end_date,
            'END_TIME': end_time,
            'REPORT_START_DATE': start_date,
            'REPORT_START_TIME': start_time
        }
        
        for key, value in options_to_update.items():
            # 检查是否已存在该选项
            lines = options_section.split('\n')
            found = False
            for i, line in enumerate(lines):
                stripped = line.strip()
                if stripped and not stripped.startswith(';'):
                    parts = stripped.split()
                    if parts[0].upper() == key:
                        lines[i] = f"{key.ljust(20)} {value}"
                        found = True
                        break
            
            if not found:
                # 添加新选项
                lines.append(f"{key.ljust(20)} {value}")
            
            options_section = '\n'.join(lines)
        
        # 替换原OPTIONS部分
        inp_content = inp_content[:options_start] + options_section + inp_content[options_end:]
        
        return inp_content
    
    def _generate_timeseries_data(self, rainfall_mm_h: np.ndarray,
                                 start_datetime: datetime,
                                 time_step_min: int) -> str:
        """生成降雨时间序列数据"""
        ts_lines = []
        
        # 添加表头注释
        ts_lines.append(";;名称       日期       时间       值")
        
        # 生成时间序列
        current_time = start_datetime
        
        for i, intensity in enumerate(rainfall_mm_h):
            # SWMM降雨格式：时间 强度(mm/h)
            time_str = current_time.strftime('%H:%M:%S')
            date_str = current_time.strftime('%m/%d/%Y')
    
            ts_lines.append(f"TS1        {date_str}  {time_str}  {intensity:.2f}")
            
            # 增加时间
            current_time += timedelta(minutes=time_step_min)
        
        return '\n'.join(ts_lines)
    
    def _run_swmm_executable(self, inp_path: str, output_dir: str) -> Dict:
        """
        运行SWMM可执行文件（单节点模式）
        """
        import subprocess
        import sys
        
        # 设置输出文件路径
        rpt_path = os.path.join(output_dir, 'swmm_report.rpt')
        out_path = os.path.join(output_dir, 'swmm_output.out')
        
        # 构建SWMM命令
        swmm_executable = self._find_swmm_executable()
        
        # 运行SWMM
        cmd = [swmm_executable, inp_path, rpt_path, out_path]
        
        print(f"运行SWMM命令: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            
            if result.returncode != 0:
                print(f"SWMM运行错误: {result.stderr}")
                raise Exception(f"SWMM模拟失败，返回码: {result.returncode}")
            
            # 读取输出文件
            return self._read_swmm_output_single_node(out_path)
            
        except subprocess.TimeoutExpired:
            raise Exception("SWMM模拟超时")
        except Exception as e:
            raise Exception(f"SWMM模拟错误: {e}")
    
    def _run_swmm_executable_all_nodes(self, inp_path: str, output_dir: str) -> Dict:
        """
        运行SWMM可执行文件（多节点模式）
        """
        import subprocess
        
        # 设置输出文件路径
        rpt_path = os.path.join(output_dir, 'swmm_report.rpt')
        out_path = os.path.join(output_dir, 'swmm_output.out')
        
        # 构建SWMM命令
        swmm_executable = self._find_swmm_executable()
        
        # 运行SWMM
        cmd = [swmm_executable, inp_path, rpt_path, out_path]
        
        print(f"运行SWMM命令: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            
            if result.returncode != 0:
                print(f"SWMM运行错误: {result.stderr}")
                raise Exception(f"SWMM模拟失败，返回码: {result.returncode}")
            
            # 读取输出文件（所有节点）
            return self._read_swmm_output_all_nodes(out_path)
            
        except subprocess.TimeoutExpired:
            raise Exception("SWMM模拟超时")
        except Exception as e:
            raise Exception(f"SWMM模拟错误: {e}")
    
    def _find_swmm_executable(self) -> str:
        """查找SWMM可执行文件"""
        import subprocess
        
        possible_paths = [
            os.path.join(SWMM_DIR, 'runswmm.exe'),
            os.path.join(SWMM_DIR, 'swmm5.exe'),
            os.path.join(SWMM_DIR, 'swmm5'),
            'swmm5.exe',  # Windows
            'swmm5',      # Linux/macOS
            'runswmm.exe',    # 其他
            'C:\\Program Files\\EPA SWMM 5.1\\swmm5.exe',  # Windows默认路径
            '/usr/local/bin/swmm5',  # Linux常见路径
        ]
        
        for path in possible_paths:
            try:
                subprocess.run([path, '--version'], capture_output=True, check=False)
                return path
            except:
                continue
        
        raise Exception("未找到SWMM可执行文件，请确保SWMM已安装并添加到系统路径")
    
    def _read_swmm_output_single_node(self, out_path: str) -> Dict:
        """读取SWMM输出文件（单节点）"""
        try:
            out = read_out_file(out_path)
            
            # 获取节点结果
            data = out.get_part(kind=self.output_type, label=self.output_element, variable=self.output_variable)
            
            results = {
                'timestamps': data.index,
                'values': data.values,
                'type': self.output_type,
                'id': self.output_element,
                'variable': self.output_variable
            }
            
            return results
            
        except Exception as e:
            print(f"读取SWMM输出文件失败: {e}")
    
    def _read_swmm_output_all_nodes(self, out_path: str) -> Dict:
        """读取SWMM输出文件（所有节点）- 修复版"""
        try:
            out = read_out_file(out_path)
            
            # 获取所有节点名称（从.inp文件中读取，因为SwmmOutput可能没有直接的nodes属性）
            node_names = self._get_all_node_names_from_inp()
            
            # 获取所有节点的水位数据
            all_values = []
            timestamps = None
            
            for node_name in node_names:
                try:
                    data = out.get_part(kind=self.output_type, label=node_name, variable=self.output_variable)
                    all_values.append(data.values)
                    if timestamps is None:
                        timestamps = data.index
                except Exception as e:
                    # 如果某个节点没有数据，填充NaN
                    print(f"节点 {node_name} 数据读取失败: {e}")
                    if timestamps is not None:
                        all_values.append(np.zeros(len(timestamps)) * np.nan)
            
            # 转换为numpy数组
            all_values = np.array(all_values)  # (num_nodes, seq_length)
            
            results = {
                'timestamps': timestamps,
                'values': all_values,
                'node_names': node_names,
                'variable': self.output_variable
            }
            
            return results
            
        except Exception as e:
            print(f"读取SWMM输出文件失败: {e}")
            raise
    
    def _get_all_node_names_from_inp(self) -> List[str]:
        """从INP文件中获取所有节点名称"""
        node_names = []
        
        try:
            with open(self.template_inp_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            in_junctions = False
            for line in lines:
                line = line.strip()
                
                # 检测节开始
                if line.startswith('[') and line.endswith(']'):
                    section_name = line[1:-1].upper()
                    in_junctions = (section_name == 'JUNCTIONS')
                    continue
                
                # 解析JUNCTIONS部分
                if in_junctions and line and not line.startswith(';'):
                    parts = line.split()
                    if parts:
                        node_names.append(parts[0])
        
        except Exception as e:
            print(f"从INP文件读取节点名称失败: {e}")
        
        return node_names
    
    def _cleanup_temp_files(self, temp_dir: str):
        """清理临时文件"""
        import shutil
        try:
            shutil.rmtree(temp_dir)
        except:
            pass