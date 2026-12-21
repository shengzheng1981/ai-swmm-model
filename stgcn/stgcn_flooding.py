from pathlib import Path
import sys
import tempfile
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from stgcn.stgcn_dataset import STGCNDataset
from stgcn.stgcn_model import STGCNModel
from stgcn.stgcn_predict import calculate_nse, get_test_dwf, get_test_rainfall
from swmm import SWMMSimulator


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

KEY_NODES = [
    "SN_001", "SN_032", "SN_031", "SN_030",
    "SN_029", "SN_028", "SN_027", "SN_026",
    "SN_017", "SN_016", "SN_013", "SN_035",
    "SN_022", "SN_045", "SN_040", "SN_020",
]
MONITOR_NODES = ["SN_013", "SN_035"]
DWF_ENABLED = False
SEQ_LENGTH = 288
TIME_STEP_MIN = 5


def read_junction_limits(inp_path: Path, node_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return each junction's maximum depth and ponded area in requested node order."""
    junctions: dict[str, tuple[float, float]] = {}
    in_junctions = False

    with inp_path.open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                in_junctions = line[1:-1].upper() == "JUNCTIONS"
                continue
            if not in_junctions:
                continue

            fields = line.split()
            if len(fields) < 6:
                raise ValueError(f"JUNCTIONS 数据列不足: {line}")
            try:
                max_depth = float(fields[2])
                ponded_area = float(fields[5])
            except ValueError as exc:
                raise ValueError(f"JUNCTIONS 深度或 PondingArea 无效: {line}") from exc
            if not np.isfinite(max_depth) or max_depth < 0:
                raise ValueError(f"节点 {fields[0]} 的 MaxDepth 必须为非负有限数")
            if not np.isfinite(ponded_area) or ponded_area < 0:
                raise ValueError(f"节点 {fields[0]} 的 PondingArea 必须为非负有限数")
            junctions[fields[0]] = (max_depth, ponded_area)

    missing = [node for node in node_names if node not in junctions]
    if missing:
        raise ValueError(f"模板 INP 的 [JUNCTIONS] 中找不到节点: {missing}")

    max_depths = np.asarray([junctions[node][0] for node in node_names], dtype=np.float32)
    ponded_areas = np.asarray([junctions[node][1] for node in node_names], dtype=np.float32)
    return max_depths, ponded_areas


def calculate_flooding_rate(
    predicted_depth: np.ndarray,
    max_depths: np.ndarray,
    ponded_areas: np.ndarray,
    time_step_min: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate overflow depth, ponded volume, and positive volume-increment rate."""
    if predicted_depth.ndim != 2:
        raise ValueError("预测水深应为 (节点, 时间步) 二维数组")
    if predicted_depth.shape[0] != len(max_depths) or len(max_depths) != len(ponded_areas):
        raise ValueError("预测节点数量与 MaxDepth/PondingArea 数量不一致")
    if time_step_min <= 0:
        raise ValueError("time_step_min 必须大于 0")

    overflow_depth = np.maximum(predicted_depth - max_depths[:, None], 0.0)
    ponded_volume = overflow_depth * ponded_areas[:, None]
    interval_seconds = time_step_min * 60.0
    volume_increments = np.diff(ponded_volume, axis=1, prepend=ponded_volume[:, :1])
    flooding_rate = np.maximum(volume_increments, 0.0) / interval_seconds
    return overflow_depth, ponded_volume, flooding_rate


def _get_swmm_node_results(
    dataset: STGCNDataset,
    rainfall: np.ndarray,
    rainfall_time_info: dict,
) -> tuple[dict, dict]:
    """Load or run the separate full-network depth and flooding results."""
    cache_dir = Path(__file__).resolve().parent
    results_by_variable = {}
    start_datetime = None
    start_time = rainfall_time_info.get("start_time")
    if start_time:
        for time_format in ("%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            try:
                start_datetime = datetime.strptime(start_time, time_format)
                break
            except ValueError:
                continue

    for variable in ("depth", "flooding"):
        cache_path = cache_dir / f"stgcn_test_{variable}.npy"
        result = None
        if cache_path.is_file():
            cached = np.load(cache_path, allow_pickle=True).item()
            cached_rainfall = np.asarray(cached.get("rainfall", []))
            if (
                cached.get("variable") == variable
                and np.array_equal(cached_rainfall, rainfall)
                and "values" in cached
                and "node_names" in cached
                and "timestamps" in cached
                and len(cached["timestamps"]) == len(rainfall)
            ):
                result = cached
                print(f"加载 {variable} 模拟结果缓存: {cache_path}")
            else:
                print(f"{variable} 缓存与当前降雨不匹配，将重新模拟: {cache_path}")

        if result is None:
            print(f"运行 SWMM 获取 {variable} 模拟结果...")
            with tempfile.TemporaryDirectory(prefix=f"stgcn_test_{variable}_") as temp_dir:
                simulator = SWMMSimulator(
                    template_inp_path=dataset.template_inp_path,
                    output_dir=temp_dir,
                    output_type="node",
                    output_variable=variable,
                )
                result = simulator.run_swmm_simulation_all_nodes(
                    rainfall_mm_h=rainfall,
                    start_datetime=start_datetime,
                    time_step_min=dataset.time_step_min,
                )
            if not result or "values" not in result:
                raise RuntimeError(f"SWMM 未返回可用的 {variable} 模拟结果")
            if len(result.get("timestamps", [])) != len(rainfall):
                raise RuntimeError(
                    f"{variable} 模拟时间点数量与降雨长度不一致: "
                    f"{len(result.get('timestamps', []))} != {len(rainfall)}"
                )
            result = {
                **result,
                "variable": variable,
                "rainfall": rainfall.copy(),
                "rainfall_time_info": rainfall_time_info,
            }
            np.save(cache_path, result)
            print(f"{variable} 模拟结果已保存: {cache_path}")

        results_by_variable[variable] = result

    depth_result = results_by_variable["depth"]
    flooding_result = results_by_variable["flooding"]
    if list(depth_result["node_names"]) != list(flooding_result["node_names"]):
        raise ValueError("depth 与 flooding 模拟结果的节点顺序不一致")
    if not np.array_equal(
        np.asarray(depth_result["timestamps"]),
        np.asarray(flooding_result["timestamps"]),
    ):
        raise ValueError("depth 与 flooding 模拟结果的时间轴不一致")
    return depth_result, flooding_result


def predict_flooding(target_node_names: list[str] | None = None) -> dict[str, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = STGCNDataset(
        n_events=1,
        seq_length=SEQ_LENGTH,
        time_step_min=TIME_STEP_MIN,
        output_type="node",
        output_variable="depth",
        dwf_enabled=DWF_ENABLED,
        monitor_nodes=MONITOR_NODES,
        key_nodes=KEY_NODES,
    )
    target_node_names = target_node_names or dataset.node_names
    unknown_nodes = [name for name in target_node_names if name not in dataset.node_names]
    if unknown_nodes:
        raise ValueError(f"目标节点不在模型节点列表中: {unknown_nodes}")
    target_node_names = list(target_node_names)

    model = STGCNModel(
        num_nodes=dataset.num_nodes,
        input_dim=dataset.input_dim,
        output_dim=1,
        hidden_dim=64,
        num_layers=3,
        K=3,
        kernel_size=3,
        node_feat_dim=dataset.node_feat_dim,
        dropout=0.3,
    ).to(device)
    model_path = Path(__file__).resolve().parent / "stgcn_model.pth"
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到水深模型权重: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    rainfall, rainfall_time_info = get_test_rainfall(dataset)
    if len(rainfall) != dataset.seq_length:
        raise ValueError(
            f"测试降雨长度 {len(rainfall)} 与模型序列长度 {dataset.seq_length} 不一致"
        )
    depth_results, flooding_results = _get_swmm_node_results(
        dataset, rainfall, rainfall_time_info
    )
    depth_node_names = list(depth_results.get("node_names", dataset.full_node_names))
    missing_key_nodes = [
        name for name in dataset.node_names if name not in depth_node_names
    ]
    if missing_key_nodes:
        raise ValueError(f"depth 模拟结果缺少模型输入节点: {missing_key_nodes}")
    depth_matrix = np.asarray(depth_results["values"])
    true_depths = np.asarray(
        [depth_matrix[depth_node_names.index(name)] for name in dataset.node_names]
    )

    rainfall_scaled = dataset.rain_scaler.transform(
        rainfall.reshape(-1, 1)
    ).reshape(-1)
    rain_tensor = torch.as_tensor(
        rainfall_scaled, dtype=torch.float32, device=device
    ).unsqueeze(0).unsqueeze(-1)

    dwf_tensor = None
    if dataset.dwf_enabled:
        test_dwf = get_test_dwf(dataset)
        if test_dwf is None:
            raise FileNotFoundError("DWF 已启用，但没有可用的 stgcn_dwf.npy")
        dwf_scaled = dataset.dwf_scaler.transform(
            test_dwf.reshape(-1, 1)
        ).reshape(test_dwf.shape)
        dwf_tensor = torch.as_tensor(
            dwf_scaled, dtype=torch.float32, device=device
        ).unsqueeze(0).unsqueeze(-1)

    monitor_values = true_depths[dataset.monitor_indices]
    monitor_scaled = dataset.output_scaler.transform(
        monitor_values.reshape(-1, 1)
    ).reshape(monitor_values.shape)
    monitor_tensor = torch.as_tensor(
        monitor_scaled, dtype=torch.float32, device=device
    ).unsqueeze(0).unsqueeze(-1)

    with torch.no_grad():
        scaled_depths = model(
            rain_tensor,
            dataset.adj_tensor.to(device),
            dataset.node_features.to(device),
            dwf_tensor if dataset.dwf_enabled else None,
            monitor=monitor_tensor if dataset.monitor_enabled else None,
            edge_features=dataset.edge_features.to(device),
        )[0, :, :, 0].cpu().numpy()

    predicted_depths = dataset.output_scaler.inverse_transform(
        scaled_depths.reshape(-1, 1)
    ).reshape(dataset.num_nodes, dataset.seq_length)
    predicted_depths = np.maximum(predicted_depths, 0.0)

    node_indices = [dataset.node_names.index(name) for name in target_node_names]
    predicted_depths = predicted_depths[node_indices]
    flooding_node_names = list(flooding_results.get("node_names", []))
    missing_flooding_nodes = [
        name for name in target_node_names if name not in flooding_node_names
    ]
    if missing_flooding_nodes:
        raise ValueError(f"flooding 模拟结果缺少目标节点: {missing_flooding_nodes}")
    flooding_matrix = np.asarray(flooding_results["values"])
    true_flooding = np.asarray(
        [flooding_matrix[flooding_node_names.index(name)] for name in target_node_names],
        dtype=np.float32,
    )
    if true_flooding.shape != predicted_depths.shape:
        raise ValueError(
            "flooding 模拟结果与预测水深形状不一致: "
            f"{true_flooding.shape} != {predicted_depths.shape}"
        )

    inp_path = Path(dataset.template_inp_path)
    max_depths, ponded_areas = read_junction_limits(inp_path, target_node_names)
    overflow_depth, ponded_volume, flooding_rate = calculate_flooding_rate(
        predicted_depths,
        max_depths,
        ponded_areas,
        dataset.time_step_min,
    )
    nse_scores = np.asarray(
        [
            calculate_nse(true_flooding[index], flooding_rate[index])
            for index in range(len(target_node_names))
        ]
    )

    timestamps_hours = (
        np.arange(1, dataset.seq_length + 1) * dataset.time_step_min / 60.0
    )
    columns = 4
    rows = int(np.ceil(len(target_node_names) / columns))
    figure, axes = plt.subplots(
        rows, columns, figsize=(4.5 * columns, 3.2 * rows), squeeze=False
    )
    for index, node_name in enumerate(target_node_names):
        axis = axes[index // columns][index % columns]
        axis.plot(
            timestamps_hours,
            flooding_rate[index],
            color="tab:blue",
            label="预测水深换算",
        )
        axis.plot(
            timestamps_hours,
            true_flooding[index],
            color="tab:orange",
            linestyle="--",
            label="SWMM flooding",
        )
        axis.set_title(
            f"{node_name} (D={max_depths[index]:.2f} m, "
            f"A={ponded_areas[index]:.1f} m², "
            f"NSE={nse_scores[index]:.3f})"
        )
        axis.set_xlabel("时间 (小时)")
        axis.set_ylabel("溢流率 (m³/s)")
        axis.legend()
        axis.grid(True, alpha=0.3)
    for index in range(len(target_node_names), rows * columns):
        axes[index // columns][index % columns].axis("off")

    figure.suptitle("STGCN 水深换算溢流率与 SWMM flooding 对比")
    figure.tight_layout()
    plt.show()

    for index, node_name in enumerate(target_node_names):
        print(
            f"{node_name}: 最大预测水深={predicted_depths[index].max():.3f} m, "
            f"最大溢流水深={overflow_depth[index].max():.3f} m, "
            f"最大积水体积={ponded_volume[index].max():.3f} m^3, "
            f"最大预测溢流率={flooding_rate[index].max():.6f} m^3/s, "
            f"最大 SWMM flooding={true_flooding[index].max():.6f} m^3/s, "
            f"NSE={nse_scores[index]:.6f}"
        )
    return {
        "node_names": np.asarray(target_node_names),
        "predicted_depth": predicted_depths,
        "overflow_depth": overflow_depth,
        "ponded_volume": ponded_volume,
        "flooding_rate": flooding_rate,
        "swmm_flooding": true_flooding,
        "nse_scores": nse_scores,
        "time_hours": timestamps_hours,
    }


if __name__ == "__main__":
    predict_flooding()
