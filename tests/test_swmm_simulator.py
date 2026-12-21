import os
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from swmm import SWMMSimulator, RainfallGenerator
from datetime import datetime
from typing import List, Dict
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]


def plot_rainfall(
    rainfall: np.ndarray = None,
    time_step_min: int = 5,
    title: str = None,
    show_cumulative: bool = True,
) -> plt.Figure:
    """
    绘制降雨过程线

    参数:
        rainfall: 降雨序列，如果为None则使用event_idx指定的历史事件
        event_idx: 历史事件索引
        title: 图表标题
        show_cumulative: 是否显示累积降雨量

    返回:
        matplotlib图表对象
    """

    # 创建时间轴
    time_hours = np.arange(len(rainfall)) * time_step_min / 60

    # 创建图表
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # 绘制降雨强度柱状图
    ax1.bar(
        time_hours,
        rainfall,
        width=time_step_min / 60 / 1.5,
        alpha=0.7,
        color="blue",
        edgecolor="darkblue",
    )
    ax1.set_xlabel("时间 (小时)", fontsize=12)
    ax1.set_ylabel("降雨强度 (mm/h)", color="blue", fontsize=12)
    ax1.tick_params(axis="y", labelcolor="blue")
    ax1.grid(True, alpha=0.3)

    # 添加标题
    if title is None:
        title = f"降雨过程线 - 最大强度: {rainfall.max():.1f} mm/h, 总降雨量: {rainfall.sum() * time_step_min/60:.1f} mm"
    ax1.set_title(title, fontsize=14, fontweight="bold")

    # 显示累积降雨量
    if show_cumulative:
        ax2 = ax1.twinx()
        cumulative = np.cumsum(rainfall) * time_step_min / 60  # 累积降雨量 (mm)
        ax2.plot(time_hours, cumulative, "r-", linewidth=2, label="累积降雨量")
        ax2.set_ylabel("累积降雨量 (mm)", color="red", fontsize=12)
        ax2.tick_params(axis="y", labelcolor="red")
        ax2.set_ylim(bottom=0)

        # 添加图例
        ax2.legend(loc="upper left")

    plt.tight_layout()
    return fig

def plot_simulation_results(rainfall_mm_h: np.ndarray, 
                               swmm_results: Dict, time_step_min: int = 5):
        """绘制模拟结果（单节点）"""
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # 绘制降雨
        time_hours = np.arange(len(rainfall_mm_h)) * time_step_min / 60
        ax1.bar(time_hours, rainfall_mm_h, width=time_step_min/60/1.5, 
                alpha=0.7, color='blue', edgecolor='darkblue')
        ax1.set_xlabel('时间 (小时)')
        ax1.set_ylabel('降雨强度 (mm/h)', color='blue')
        ax1.set_title('降雨过程线')
        ax1.grid(True, alpha=0.3)
        
        # 绘制水位
        ax2_twin = ax1.twinx()
        water_level = swmm_results['values']
        ax2_twin.plot(time_hours, water_level, 'r-', linewidth=2, label='水位')
        ax2_twin.set_ylabel('水位 (m)', color='red')
        ax2_twin.tick_params(axis='y', labelcolor='red')
        ax2_twin.legend(loc='upper right')
        
        # 绘制详细水位图
        ax2.plot(time_hours, water_level, 'g-', linewidth=2)
        ax2.fill_between(time_hours, 0, water_level, alpha=0.3, color='green')
        ax2.set_xlabel('时间 (小时)')
        ax2.set_ylabel('水位 (m)')
        ax2.set_title(f'{swmm_results["type"]} {swmm_results["id"]} {swmm_results["variable"]}响应过程线')
        ax2.grid(True, alpha=0.3)
        
        # 添加统计信息
        stats_text = (f"最大水位: {water_level.max():.2f} m\n"
                     f"平均水位: {water_level.mean():.2f} m\n"
                     f"响应延迟: {calculate_response_delay(rainfall_mm_h, water_level, time_step_min):.1f} 小时")
        
        ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        if swmm_results.get('simulated', False):
            fig.suptitle('简化模拟结果', fontsize=14, fontweight='bold')
        else:
            fig.suptitle('SWMM模拟结果', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
def plot_all_nodes_results(rainfall_mm_h: np.ndarray, 
                            swmm_results: Dict, time_step_min: int = 5, 
                            nodes_to_plot: int = 5):
    """绘制所有节点的模拟结果"""
    
    node_names = swmm_results['node_names']
    all_values = swmm_results['values']
    num_nodes = min(nodes_to_plot, len(node_names))
    
    fig, axes = plt.subplots(num_nodes, 1, figsize=(12, 2*num_nodes))
    time_hours = np.arange(len(rainfall_mm_h)) * time_step_min / 60
    
    for i in range(num_nodes):
        ax = axes[i] if num_nodes > 1 else axes
        ax.plot(time_hours, all_values[i], label=f'节点 {node_names[i]}', linewidth=2)
        ax.set_ylabel('水位 (m)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('时间 (小时)')
    plt.suptitle('所有节点水位响应')
    plt.tight_layout()
    return fig
    
def calculate_response_delay(rainfall: np.ndarray, 
                                water_level: np.ndarray, 
                                time_step_min: int) -> float:
    """计算水位响应延迟"""
    
    # 找到降雨峰值位置
    rainfall_peak_idx = np.argmax(rainfall)
    
    # 找到水位峰值位置
    water_level_peak_idx = np.argmax(water_level)
    
    # 计算时间差（小时）
    delay_hours = (water_level_peak_idx - rainfall_peak_idx) * time_step_min / 60
    
    return max(0, delay_hours)

if __name__ == "__main__":
    # 运行示例
    print("SWMM水位模拟演示")
    print("=" * 50)

    # 创建暴雨生成器
    rg = RainfallGenerator(time_step_min=5)

    # 生成一场降雨
    rainfall = rg.generate_rainfall_event(
        rain_type="chicago", duration_hours=2, return_period=10, peak_position=0.4
    )

    print(f"生成降雨数据: {len(rainfall)} 个时间点")
    print(f"最大降雨强度: {rainfall.max():.2f} mm/h")
    print(f"总降雨量: {rainfall.sum() * 5/60:.2f} mm")
    plot_rainfall(rainfall=rainfall, title="芝加哥雨型降雨事件")
    plt.show()

    # 创建SWMM模拟器
    simulator = SWMMSimulator(
        template_inp_path="template.inp",
        output_element="SN_001",
        output_type="node",
        output_variable="depth",
    )

    # 运行模拟
    print("\n运行SWMM模拟...")
    start_time = datetime.now()

    results = simulator.run_swmm_simulation(rainfall_mm_h=rainfall)

    end_time = datetime.now()
    elapsed = (end_time - start_time).total_seconds()

    print(f"模拟完成，耗时: {elapsed:.2f} 秒")
    print(f"要素类型: {results['type']}")
    print(f"要素编号: {results['id']}")
    print(f"结果变量: {results['variable']}")
    print(f"数据点数: {len(results['values'])}")
    print(f"最大水位: {results['values'].max():.2f} m")
    print(f"模拟方式: {'简化模拟' if results.get('simulated', False) else 'SWMM模拟'}")

    # 绘制结果
    fig = plot_simulation_results(rainfall, results, time_step_min=5)
    plt.show()

