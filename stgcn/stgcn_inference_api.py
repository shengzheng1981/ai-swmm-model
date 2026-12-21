import json
import os
import sys

import numpy as np
import torch
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from stgcn.stgcn_dataset import STGCNDataset
from stgcn.stgcn_model import STGCNModel

STGCN_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CONFIG_PATH = os.path.join(STGCN_DIR, 'model_config.json')

app = Flask(__name__)
_predictors = {}


def _read_model_config(model_id=None):
    if not os.path.isfile(MODEL_CONFIG_PATH):
        raise FileNotFoundError(f'模型配置文件不存在: {MODEL_CONFIG_PATH}')

    with open(MODEL_CONFIG_PATH, 'r', encoding='utf-8') as config_file:
        config = json.load(config_file)

    models = config.get('models')
    if not isinstance(models, dict) or not models:
        raise ValueError('模型配置文件中的 models 必须是非空对象')

    selected_id = model_id or config.get('default_model')
    if not isinstance(selected_id, str) or selected_id not in models:
        available_models = ', '.join(models)
        raise ValueError(f'未知 model_id: {selected_id}，可用模型: {available_models}')

    model_config = models[selected_id]
    if model_config.get('dwf_enabled') or model_config.get('monitor_nodes'):
        raise ValueError(f'模型 {selected_id} 需要额外输入；当前接口仅接收 rainfall')
    return selected_id, model_config


def _load_predictor(model_id):
    model_id, config = _read_model_config(model_id)
    model_path = os.path.abspath(os.path.join(STGCN_DIR, config['model_path']))
    dataset_dir = os.path.abspath(os.path.join(STGCN_DIR, config.get('dataset_dir', '.')))
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'STGCN 模型文件不存在: {model_path}')
    dataset_files = (
        os.path.join(dataset_dir, 'stgcn_rainfall.npy'),
        os.path.join(dataset_dir, 'stgcn_output.npy'),
    )
    missing_files = [path for path in dataset_files if not os.path.isfile(path)]
    if missing_files:
        raise FileNotFoundError(f'缺少训练数据文件: {missing_files}')

    sequence_length = int(config['sequence_length'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = STGCNDataset(
        n_events=1,
        seq_length=sequence_length,
        time_step_min=int(config['time_step_min']),
        output_type=config['output_type'],
        output_variable=config['output_variable'],
        load_from_disk=True,
        dwf_enabled=config.get('dwf_enabled', False),
        monitor_nodes=config.get('monitor_nodes', []),
        key_nodes=config.get('key_nodes', []),
        dataset_dir=dataset_dir,
    )

    architecture = config['architecture']
    model = STGCNModel(
        num_nodes=dataset.num_nodes,
        input_dim=dataset.input_dim,
        output_dim=architecture['output_dim'],
        hidden_dim=architecture['hidden_dim'],
        num_layers=architecture['num_layers'],
        K=architecture['K'],
        kernel_size=architecture['kernel_size'],
        node_feat_dim=dataset.node_feat_dim,
        dropout=architecture['dropout'],
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return dataset, model, device, config


def predict(rainfall, model_id=None):
    """Predict node outputs for one rainfall event using a configured model."""
    selected_id, config = _read_model_config(model_id)

    rainfall_values = np.asarray(rainfall, dtype=np.float32)
    sequence_length = int(config['sequence_length'])
    if rainfall_values.ndim != 1 or rainfall_values.shape[0] != sequence_length:
        raise ValueError(f'rainfall 必须是一维数组且长度为 {sequence_length}')
    if not np.all(np.isfinite(rainfall_values)):
        raise ValueError('rainfall 不能包含 NaN 或无穷值')
    if np.any(rainfall_values < 0):
        raise ValueError('rainfall 不能包含负值')

    if selected_id not in _predictors:
        _predictors[selected_id] = _load_predictor(selected_id)
    dataset, model, device, config = _predictors[selected_id]

    rainfall_scaled = dataset.rain_scaler.transform(
        rainfall_values.reshape(-1, 1)
    ).reshape(1, sequence_length, 1)
    rain_tensor = torch.as_tensor(rainfall_scaled, dtype=torch.float32, device=device)

    with torch.inference_mode():
        output = model(
            rain_tensor,
            dataset.adj_tensor.to(device),
            dataset.node_features.to(device),
            dwf=None,
            monitor=None,
            edge_features=dataset.edge_features.to(device),
        )

    predicted_scaled = output[0, :, :, 0].cpu().numpy()
    predicted = dataset.output_scaler.inverse_transform(
        predicted_scaled.reshape(-1, 1)
    ).reshape(dataset.num_nodes, sequence_length)
    predicted = np.maximum(predicted, 0)

    return {
        'model_id': selected_id,
        'node_names': dataset.node_names,
        'predictions': {
            name: values.astype(float).tolist()
            for name, values in zip(dataset.node_names, predicted)
        },
        'rainfall': rainfall_values.astype(float).tolist(),
        'time_step_min': int(config['time_step_min']),
        'output_variable': config['output_variable'],
        'output_unit': config.get('output_unit'),
    }


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or 'rainfall' not in payload:
        return jsonify({'error': '请求 JSON 必须包含 rainfall 一维数组'}), 400

    try:
        return jsonify(predict(payload['rainfall'], model_id=payload.get('model_id')))
    except (TypeError, ValueError) as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as exc:
        app.logger.exception('STGCN 推理失败')
        return jsonify({'error': str(exc)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5101)