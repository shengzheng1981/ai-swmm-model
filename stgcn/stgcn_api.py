import os
from datetime import datetime, timedelta
from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import torch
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
from swmm import SWMMSimulator, resolve_inp_path, RainfallGenerator

DEFAULT_MONITOR_NODES = ['SN_017', 'SN_028']
DEFAULT_VERIFY_NODES = ['SN_001']
DEFAULT_TEMPLATE_INP_PATH = resolve_inp_path('template.inp')

app = Flask(__name__)
CORS(app)

def get_device():
    """获取计算设备（兼容 CPU 环境）"""
    try:
        # 尝试检查 CUDA 是否可用
        if torch.cuda.is_available():
            return torch.device('cuda')
    except AttributeError:
        # torch.cuda 模块不存在（已被排除）
        pass
    # 默认使用 CPU
    return torch.device('cpu')

def get_stgcn_dir():
    """获取 stgcn 目录（兼容开发和打包环境）"""
    if getattr(sys, "frozen", False):
        # 打包后：返回 exe 所在目录下的 stgcn 子目录
        return os.path.join(os.path.dirname(sys.executable), "stgcn")
    # 开发环境：返回当前文件所在目录
    return os.path.dirname(os.path.abspath(__file__))

STGCN_DIR = get_stgcn_dir()
TEST_RAINFALL_FILE = os.path.join(STGCN_DIR, 'stgcn_test_rainfall.npy')
TEST_WATER_LEVEL_FILE = os.path.join(STGCN_DIR, 'stgcn_test_water_level.npy')
MODEL_PATH = os.path.join(STGCN_DIR, 'stgcn_model.pth')
STGCN_RESULT_FILE = os.path.join(STGCN_DIR, 'stgcn_result.npy')
DEFAULT_START_DATETIME = datetime(2026, 1, 1, 0, 0, 0)


def parse_node_list(value, default):
    if value is None:
        return default[:] if default is not None else []
    if isinstance(value, str):
        return [item.strip() for item in value.split(',') if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if item is not None]
    raise ValueError('monitor_nodes / verify_nodes must be a list or comma-separated string')


def bool_from_value(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes', 'y')
    return bool(value)


def generate_timestamps(seq_length: int, start_datetime: datetime, time_step_min: int):
    timestamps = []
    current = start_datetime
    for _ in range(seq_length):
        timestamps.append(current.strftime('%Y-%m-%d %H:%M:%S'))
        current += timedelta(minutes=time_step_min)
    return timestamps


def load_or_generate_test_data(seq_length: int,
                               time_step_min: int,
                               generate: bool = True,
                               simulate: bool = True):
    generate = bool_from_value(generate)
    simulate = bool_from_value(simulate)
    need_generate = generate or not os.path.exists(TEST_RAINFALL_FILE)
    need_simulate = simulate or not os.path.exists(TEST_WATER_LEVEL_FILE) or need_generate
    if not need_generate:
        try:
            rainfall = np.load(TEST_RAINFALL_FILE)
            if rainfall.ndim != 1 or rainfall.shape[0] != seq_length:
                need_generate = True
        except Exception:
            need_generate = True
    if not need_simulate:
        try:
            water_levels = np.load(TEST_WATER_LEVEL_FILE)
            if water_levels.ndim != 2 or water_levels.shape[1] != seq_length:
                need_simulate = True
        except Exception:
            need_simulate = True
    if need_generate:
        rainfall = generate_rainfall(
            seq_length=seq_length,
            time_step_min=time_step_min
        )
        np.save(TEST_RAINFALL_FILE, rainfall)
    if need_simulate:
        simulator = SWMMSimulator()
        swmm_results = simulator.run_swmm_simulation_all_nodes(
            rainfall_mm_h=rainfall,
            start_datetime=DEFAULT_START_DATETIME,
            time_step_min=time_step_min,
        )
        if swmm_results is None or swmm_results.get('values') is None:
            raise RuntimeError('SWMM 模拟失败，未返回结果')

        water_levels = np.asarray(swmm_results['values'])
        np.save(TEST_WATER_LEVEL_FILE, water_levels)

    return rainfall, water_levels


def predict_with_stgcn_model(seq_length: int,
                             time_step_min: int,
                             monitor_nodes,
                             rainfall: np.ndarray,
                             water_levels: np.ndarray):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f'STGCN 模型文件不存在: {MODEL_PATH}')

    device = get_device()
    dataset = STGCNDataset(
        n_events=1,
        seq_length=seq_length,
        time_step_min=time_step_min,
        swmm_simulator=None,
        dwf_enabled=False,
        monitor_nodes=monitor_nodes,
        monitor_use_simulated=True,
    )

    num_nodes = dataset.num_nodes
    adj = dataset.adj_tensor.to(device)
    edge_features = dataset.edge_features.to(device)
    node_features = dataset.node_features.to(device)

    model = STGCNModel(
        num_nodes=num_nodes,
        input_dim=dataset.input_dim,
        output_dim=1,
        hidden_dim=64,
        num_layers=3,
        K=3,
        kernel_size=3,
        node_feat_dim=dataset.node_feat_dim,
        dropout=0.3,
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    rainfall_scaled = dataset.rain_scaler.transform(rainfall.reshape(-1, 1)).reshape(-1)
    rain_tensor = torch.FloatTensor(rainfall_scaled).unsqueeze(0).unsqueeze(-1).to(device)

    monitor_tensor = None
    if dataset.monitor_enabled:
        monitor_levels = np.asarray(water_levels)[dataset.monitor_indices]
        monitor_scaled = dataset.water_scaler.transform(monitor_levels.reshape(-1, 1)).reshape(monitor_levels.shape)
        monitor_tensor = torch.FloatTensor(monitor_scaled).unsqueeze(0).unsqueeze(-1).to(device)

    with torch.no_grad():
        output = model(
            rain_tensor,
            adj,
            node_features,
            dwf=None,
            monitor=monitor_tensor,
            edge_features=edge_features,
        )

    pred_scaled = output[0, :, :, 0].cpu().numpy()
    predicted = np.zeros_like(pred_scaled)
    for idx in range(pred_scaled.shape[0]):
        predicted[idx] = dataset.water_scaler.inverse_transform(pred_scaled[idx].reshape(-1, 1)).flatten()
    predicted = np.maximum(predicted, 0)

    return predicted, dataset.node_names


def read_node_names_from_inp():
    inp_path = DEFAULT_TEMPLATE_INP_PATH
    if not os.path.exists(inp_path):
        raise FileNotFoundError(f"template.inp not found: {inp_path}")

    node_names = []
    in_junctions = False

    with open(inp_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(';'):
                continue
            if line.startswith('[') and line.endswith(']'):
                section_name = line[1:-1].upper()
                in_junctions = section_name == 'JUNCTIONS'
                continue
            if in_junctions:
                parts = line.split()
                if parts:
                    node_names.append(parts[0])

    if not node_names:
        raise ValueError('无法从模板 INP 文件中读取节点名称')
    return node_names


def generate_rainfall(seq_length: int, time_step_min: int):
    generator = RainfallGenerator(time_step_min=time_step_min)
    rainfall = generator.generate_random_rainfall_event(
        seq_length=seq_length,
        # rain_type=rain_type,
        # duration_hours=duration_hours,
        # return_period=return_period,
        # peak_position=peak_position,
    )
    return rainfall.astype(float)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/test', methods=['POST'])
def test():
    payload = request.get_json(silent=True) or {}
    node_names = parse_node_list(payload.get('nodes') or payload.get('node_names') or payload.get('target_nodes'), [])

    try:
        if not os.path.exists(TEST_RAINFALL_FILE):
            return jsonify({'error': f'降雨文件不存在: {TEST_RAINFALL_FILE}'}), 404
        if not os.path.exists(TEST_WATER_LEVEL_FILE):
            return jsonify({'error': f'水位文件不存在: {TEST_WATER_LEVEL_FILE}'}), 404

        rainfall = np.load(TEST_RAINFALL_FILE)
        water_levels = np.load(TEST_WATER_LEVEL_FILE)
        if water_levels.ndim != 2:
            return jsonify({'error': '水位数据格式不正确，期望二维数组'}), 500

        node_names_from_file = read_node_names_from_inp()
        if node_names:
            invalid_nodes = [node for node in node_names if node not in node_names_from_file]
            if invalid_nodes:
                return jsonify({'error': f'无效节点: {invalid_nodes}'}), 400

        node_to_index = {name: idx for idx, name in enumerate(node_names_from_file)}
        water_level_result = {}
        for node in node_names:
            idx = node_to_index.get(node)
            if idx is None or idx >= water_levels.shape[0]:
                continue
            water_level_result[node] = np.round(np.asarray(water_levels[idx], dtype=float), 3).tolist()

        return jsonify({
            'rainfall': np.asarray(rainfall, dtype=float).tolist(),
            'water_levels': water_level_result
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/simulate', methods=['POST'])
def simulate():
    payload = request.get_json(silent=True) or {}

    monitor_nodes = parse_node_list(payload.get('monitor_nodes'), DEFAULT_MONITOR_NODES)
    verify_nodes = parse_node_list(payload.get('verify_nodes'), DEFAULT_VERIFY_NODES)
    seq_length = int(payload.get('seq_length', 288))
    time_step_min = int(payload.get('time_step_min', 5))
    # rain_type = str(payload.get('rain_type', 'chicago'))
    # duration_hours = float(payload.get('duration_hours', 2.0))
    # return_period = int(payload.get('return_period', 10))
    # peak_position = float(payload.get('peak_position', 0.4))
    simulate = bool_from_value(payload.get('simulate', True))
    generate = bool_from_value(payload.get('generate', True))

    try:
        node_names = read_node_names_from_inp()
        invalid_monitor = [node for node in monitor_nodes if node not in node_names]
        invalid_verify = [node for node in verify_nodes if node not in node_names]
        if invalid_monitor:
            return jsonify({'error': f'无效监测节点: {invalid_monitor}'}), 400
        if invalid_verify:
            return jsonify({'error': f'无效验证节点: {invalid_verify}'}), 400

        rainfall, water_levels = load_or_generate_test_data(
            seq_length=seq_length,
            time_step_min=time_step_min,
            simulate=simulate,
            generate=generate
        )

        values = np.asarray(water_levels)
        node_to_index = {name: idx for idx, name in enumerate(node_names)}

        def nodes_to_series(nodes):
            result = {}
            for node in nodes:
                idx = node_to_index.get(node)
                if idx is None:
                    continue
                if idx >= values.shape[0]:
                    continue
                result[node] = np.round(values[idx].astype(float), 3).tolist()
            return result

        response = {
            'rainfall': rainfall.astype(float).tolist(),
            'monitor_nodes': monitor_nodes,
            'verify_nodes': verify_nodes,
            'monitor_water_levels': nodes_to_series(monitor_nodes),
            'verify_water_levels': nodes_to_series(verify_nodes)
        }
        return jsonify(response)

    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json(silent=True) or {}

    monitor_nodes = parse_node_list(payload.get('monitor_nodes'), DEFAULT_MONITOR_NODES)
    verify_nodes = parse_node_list(payload.get('verify_nodes'), DEFAULT_VERIFY_NODES)
    seq_length = int(payload.get('seq_length', 288))
    time_step_min = int(payload.get('time_step_min', 5))
    # rain_type = str(payload.get('rain_type', 'chicago'))
    # duration_hours = float(payload.get('duration_hours', 2.0))
    # return_period = int(payload.get('return_period', 10))
    # peak_position = float(payload.get('peak_position', 0.4))
    simulate = bool_from_value(payload.get('simulate', False))
    generate = bool_from_value(payload.get('generate', False))

    try:
        node_names = read_node_names_from_inp()
        invalid_monitor = [node for node in monitor_nodes if node not in node_names]
        invalid_verify = [node for node in verify_nodes if node not in node_names]
        if invalid_monitor:
            return jsonify({'error': f'无效监测节点: {invalid_monitor}'}), 400
        if invalid_verify:
            return jsonify({'error': f'无效验证节点: {invalid_verify}'}), 400

        rainfall, water_levels = load_or_generate_test_data(
            seq_length=seq_length,
            time_step_min=time_step_min,
            simulate=simulate,
            generate=generate
        )

        predicted_water_levels, predicted_node_names = predict_with_stgcn_model(
            seq_length=seq_length,
            time_step_min=time_step_min,
            monitor_nodes=monitor_nodes,
            rainfall=rainfall,
            water_levels=water_levels,
        )

        true_values = np.asarray(water_levels)
        node_index_map = {name: idx for idx, name in enumerate(predicted_node_names)}

        def calculate_metrics_for_node(node):
            if node not in node_index_map:
                return None
            node_idx = node_index_map[node]
            pred_series = np.asarray(predicted_water_levels[node_idx], dtype=float)
            true_series = np.asarray(true_values[node_idx], dtype=float)
            if pred_series.size == 0 or true_series.size == 0:
                return None
            diff = true_series - pred_series
            mse = float(np.mean(diff ** 2))
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(mse))
            true_mean = float(np.mean(true_series))
            denom = float(np.sum((true_series - true_mean) ** 2))
            nse = 1.0 - (float(np.sum(diff ** 2)) / denom) if denom != 0 else 1.0
            return {'mse': round(mse, 4), 'mae': round(mae, 4), 'rmse': round(rmse, 4), 'nse': round(nse, 4)}

        def calculate_mean_metrics_for_nodes(node_list):
            errors = []
            for node in node_list:
                metrics_for_node = calculate_metrics_for_node(node)
                if metrics_for_node is None:
                    continue
                errors.append(metrics_for_node)

            if not errors:
                return {'mse': None, 'mae': None, 'rmse': None, 'nse': None}

            return {
                'mse': round(float(np.mean([item['mse'] for item in errors])), 4),
                'mae': round(float(np.mean([item['mae'] for item in errors])), 4),
                'rmse': round(float(np.mean([item['rmse'] for item in errors])), 4),
                'nse': round(float(np.mean([item['nse'] for item in errors])), 3),
            }

        metrics = {
            'monitor': {node: calculate_metrics_for_node(node) for node in monitor_nodes if calculate_metrics_for_node(node) is not None},
            'verify': {node: calculate_metrics_for_node(node) for node in verify_nodes if calculate_metrics_for_node(node) is not None},
        }

        all_nodes = list(predicted_node_names)
        metrics['all'] = calculate_mean_metrics_for_nodes(all_nodes)

        result_data = {
            'predicted_water_levels': predicted_water_levels,
            'simulated_water_levels': np.asarray(water_levels),
            'node_names': predicted_node_names,
            'seq_length': seq_length,
            'time_step_min': time_step_min,
        }
        np.save(STGCN_RESULT_FILE, result_data, allow_pickle=True)

        response = {
            'monitor_nodes': monitor_nodes,
            'verify_nodes': verify_nodes,
            'metrics': metrics
        }
        return jsonify(response)

    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/import', methods=['POST'])
def import_data():
    """导入雨量和/或水位数据，并保存到对应文件"""
    payload = request.get_json(silent=True) or {}

    try:
        # 获取雨量数据
        rainfall_data = payload.get('rainfall')
        # 获取水位数据
        water_levels_data = payload.get('water_levels')

        # 检查是否至少传入了一种数据
        if rainfall_data is None and water_levels_data is None:
            return jsonify({'error': '至少需要传入雨量数据(rainfall)或水位数据(water_levels)'}), 400

        saved_files = []
        response_data = {}

        # 处理雨量数据（如果传入）
        if rainfall_data is not None:
            rainfall = np.asarray(rainfall_data, dtype=np.float32)
            if rainfall.ndim != 1:
                return jsonify({'error': '雨量数据必须是一维数组'}), 400
            np.save(TEST_RAINFALL_FILE, rainfall)
            saved_files.append(TEST_RAINFALL_FILE)
            response_data['rainfall_shape'] = rainfall.shape
            response_data['rainfall_file'] = TEST_RAINFALL_FILE

        # 处理水位数据（如果传入）
        if water_levels_data is not None:
            water_levels = np.asarray(water_levels_data, dtype=np.float32)
            if water_levels.ndim != 2:
                return jsonify({'error': '水位数据必须是二维数组'}), 400
            np.save(TEST_WATER_LEVEL_FILE, water_levels)
            saved_files.append(TEST_WATER_LEVEL_FILE)
            response_data['water_levels_shape'] = water_levels.shape
            response_data['water_levels_file'] = TEST_WATER_LEVEL_FILE

        response_data['success'] = True
        response_data['message'] = f'成功保存{len(saved_files)}个文件'

        return jsonify(response_data)

    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/result', methods=['POST'])
def result():
    payload = request.get_json(silent=True) or {}

    node_names = parse_node_list(payload.get('nodes') or payload.get('node_names') or payload.get('target_nodes'), [])

    try:
        if not os.path.exists(STGCN_RESULT_FILE):
            return jsonify({'error': f'预测结果文件不存在: {STGCN_RESULT_FILE}'}), 404

        stored = np.load(STGCN_RESULT_FILE, allow_pickle=True).item()
        predicted_water_levels = np.asarray(stored.get('predicted_water_levels'))
        simulated_water_levels = np.asarray(stored.get('simulated_water_levels'))
        predicted_node_names = list(stored.get('node_names', []))

        if not node_names:
            node_names = predicted_node_names[:]

        invalid_nodes = [node for node in node_names if node not in predicted_node_names]
        if invalid_nodes:
            return jsonify({'error': f'无效节点: {invalid_nodes}'}), 400

        node_to_index = {name: idx for idx, name in enumerate(predicted_node_names)}
        predicted_series = {}
        simulated_series = {}
        metrics = {}

        for node in node_names:
            idx = node_to_index.get(node)
            if idx is None or idx >= predicted_water_levels.shape[0] or idx >= simulated_water_levels.shape[0]:
                continue
            pred = np.asarray(predicted_water_levels[idx], dtype=float)
            sim = np.asarray(simulated_water_levels[idx], dtype=float)
            predicted_series[node] = np.round(pred, 3).tolist()
            simulated_series[node] = np.round(sim, 3).tolist()

            diff = sim - pred
            mse = float(np.mean(diff ** 2))
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(mse))
            sim_mean = float(np.mean(sim))
            denom = float(np.sum((sim - sim_mean) ** 2))
            nse = 1.0 - (float(np.sum(diff ** 2)) / denom) if denom != 0 else 1.0
            metrics[node] = {
                'mse': round(mse, 4),
                'mae': round(mae, 4),
                'rmse': round(rmse, 4),
                'nse': round(nse, 4),
            }

        return jsonify({
            'nodes': node_names,
            'predicted_water_levels': predicted_series,
            'simulated_water_levels': simulated_series,
            'metrics': metrics
        })

    except Exception as exc:
        return jsonify({'error': str(exc)}), 500

def start_api_server():
    app.run(host='0.0.0.0', port=5100, debug=False, use_reloader=False)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5100, debug=False, use_reloader=False)