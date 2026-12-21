import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from swmm_api import read_out_file


PROJECT_DIR = Path(__file__).resolve().parent
KEY_NODES = [
    "SN_001", "SN_032", "SN_031", "SN_030",
    "SN_029", "SN_028", "SN_027", "SN_026",
    "SN_017", "SN_016", "SN_013", "SN_035",
    "SN_022", "SN_045", "SN_040", "SN_020",
]


def _resolve_path(path: str) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_DIR / resolved
    return resolved.resolve()


def _parse_interval(value: str) -> timedelta:
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError(f"不支持的雨量计时间间隔: {value}")
    hours, minutes = (int(part) for part in parts)
    interval = timedelta(hours=hours, minutes=minutes)
    if interval <= timedelta(0):
        raise ValueError(f"雨量计时间间隔必须大于 0: {value}")
    return interval


def _parse_inp_datetime(date_text: str, time_text: str) -> datetime:
    return datetime.strptime(f"{date_text} {time_text}", "%m/%d/%Y %H:%M:%S")


def read_rainfall_from_inp(inp_path: Path) -> tuple[np.ndarray, list[datetime], int]:
    """读取 INP 中雨量计引用的首个 TIMESERIES 序列。"""
    sections: dict[str, list[str]] = {}
    section_name = ""
    with inp_path.open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section_name = line[1:-1].upper()
                sections.setdefault(section_name, [])
                continue
            sections.setdefault(section_name, []).append(line)

    rain_gages = sections.get("RAINGAGES", [])
    timeseries_names = []
    intervals = []
    for line in rain_gages:
        fields = line.split()
        if len(fields) >= 6 and fields[4].upper() == "TIMESERIES":
            timeseries_names.append(fields[5])
            intervals.append(_parse_interval(fields[2]))
    if not timeseries_names:
        raise ValueError(f"INP 中没有引用 TIMESERIES 的雨量计: {inp_path}")
    if len(set(timeseries_names)) != 1:
        raise ValueError(f"当前脚本要求所有雨量计使用同一时间序列: {inp_path}")

    series_name = timeseries_names[0]
    rainfall_points = []
    for line in sections.get("TIMESERIES", []):
        fields = line.split()
        if len(fields) < 4 or fields[0] != series_name:
            continue
        timestamp = _parse_inp_datetime(fields[1], fields[2])
        rainfall_points.append((timestamp, float(fields[3])))

    if not rainfall_points:
        raise ValueError(f"INP 中找不到雨量序列 {series_name}: {inp_path}")

    time_step = intervals[0]
    timestamps = [point[0] for point in rainfall_points]
    rainfall = np.asarray([point[1] for point in rainfall_points], dtype=np.float32)
    for previous, current in zip(timestamps, timestamps[1:]):
        if current - previous != time_step:
            raise ValueError(
                f"INP 雨量时间序列不连续或与雨量计间隔不符: {inp_path}"
            )
    if time_step.total_seconds() % 60:
        raise ValueError(f"时间步长必须是整分钟: {inp_path}")

    return rainfall, timestamps, int(time_step.total_seconds() // 60)


def _as_datetime(value: object) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def read_node_outputs(
    out_path: Path,
    node_names: list[str],
    rainfall_timestamps: list[datetime],
    time_step_min: int,
    variable: str,
) -> np.ndarray:
    output = read_out_file(str(out_path))
    expected_length = len(rainfall_timestamps)
    node_series = []

    for node_name in node_names:
        try:
            data = output.get_part(kind="node", label=node_name, variable=variable)
        except Exception as exc:
            raise ValueError(
                f"读取节点 {node_name} 的 {variable} 数据失败: {out_path}"
            ) from exc

        values = np.asarray(data.values).reshape(-1)
        timestamps = list(data.index)
        if len(values) != len(timestamps) or len(values) < expected_length:
            raise ValueError(
                f"节点 {node_name} 输出长度不足，降雨 {expected_length} 步、"
                f"模拟结果 {len(values)} 步: {out_path}"
            )

        all_output_times = [_as_datetime(value) for value in timestamps]
        expected_step = timedelta(minutes=time_step_min)
        aligned_start = None
        for candidate_start in (
            rainfall_timestamps[0],
            rainfall_timestamps[0] + expected_step,
        ):
            try:
                candidate_index = all_output_times.index(candidate_start)
            except ValueError:
                continue
            candidate_times = all_output_times[
                candidate_index:candidate_index + expected_length
            ]
            if len(candidate_times) == expected_length and all(
                current - previous == expected_step
                for previous, current in zip(candidate_times, candidate_times[1:])
            ):
                aligned_start = candidate_index
                break

        if aligned_start is None:
            raise ValueError(
                f"节点 {node_name} 输出时间轴无法与 INP 降雨对齐: {out_path}"
            )

        node_series.append(
            values[aligned_start:aligned_start + expected_length].astype(np.float32)
        )

    return np.stack(node_series, axis=0)


def build_dataset(
    simulations_dir: Path,
    dataset_dir: Path,
    node_names: list[str],
    variable: str,
    mode: str = "overwrite",
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    if mode not in {"overwrite", "append"}:
        raise ValueError(f"不支持的数据集写入模式: {mode}")

    event_dirs = sorted(
        (path for path in simulations_dir.glob("event_*") if path.is_dir()),
        key=lambda path: path.name,
    )
    if not event_dirs:
        raise FileNotFoundError(f"没有找到 event_* 模拟目录: {simulations_dir}")

    rainfall_events = []
    output_events = []
    time_info = []
    event_ids = []
    time_step_min = None
    sequence_length = None

    for event_dir in event_dirs:
        inp_path = event_dir / "swmm_model.inp"
        out_path = event_dir / "swmm_output.out"
        if not inp_path.is_file() or not out_path.is_file():
            print(f"跳过缺少 INP 或 OUT 文件的目录: {event_dir}")
            continue

        rainfall, timestamps, event_time_step = read_rainfall_from_inp(inp_path)
        if time_step_min is not None and event_time_step != time_step_min:
            raise ValueError(f"事件时间步长不一致: {event_dir}")
        if sequence_length is not None and len(rainfall) != sequence_length:
            raise ValueError(f"事件降雨序列长度不一致: {event_dir}")

        outputs = read_node_outputs(
            out_path,
            node_names,
            timestamps,
            event_time_step,
            variable,
        )
        rainfall_events.append(rainfall)
        output_events.append(outputs)
        event_ids.append(event_dir.name)
        time_info.append(
            {
                "start_time": timestamps[0].strftime("%m/%d/%Y %H:%M:%S"),
                "end_time": (timestamps[-1] + timedelta(minutes=event_time_step)).strftime(
                    "%m/%d/%Y %H:%M:%S"
                ),
            }
        )
        time_step_min = event_time_step
        sequence_length = len(rainfall)
        print(f"已读取 {event_dir.name}: {len(rainfall)} 步，节点 {len(node_names)} 个")

    if not rainfall_events:
        raise FileNotFoundError(f"没有包含 INP 和 OUT 文件的模拟事件: {simulations_dir}")

    rainfall_array = np.stack(rainfall_events, axis=0)
    output_array = np.stack(output_events, axis=0)
    rainfall_data = {
        "rainfall": rainfall_array,
        "time_info": time_info,
        "time_step_min": time_step_min,
        "sequence_length": sequence_length,
        "event_ids": event_ids,
        "node_names": node_names,
        "output_variable": variable,
    }

    os.makedirs(dataset_dir, exist_ok=True)
    rainfall_path = dataset_dir / "stgcn_rainfall.npy"
    output_path = dataset_dir / "stgcn_output.npy"
    if mode == "append":
        if rainfall_path.exists() != output_path.exists():
            raise FileNotFoundError(
                "追加模式要求 stgcn_rainfall.npy 和 stgcn_output.npy 同时存在"
            )
        if not rainfall_path.exists():
            raise FileNotFoundError(
                f"追加模式下未找到已有数据集: {dataset_dir}"
            )

        saved_rainfall = np.load(rainfall_path, allow_pickle=True).item()
        if not isinstance(saved_rainfall, dict) or "rainfall" not in saved_rainfall:
            raise ValueError(f"已有降雨文件格式无效: {rainfall_path}")
        old_rainfall = np.asarray(saved_rainfall["rainfall"])
        old_output = np.load(output_path)
        if old_rainfall.ndim != 2 or old_output.ndim != 3:
            raise ValueError("已有数据集维度无效，追加要求 rainfall 为二维、output 为三维")
        if len(old_rainfall) != len(old_output):
            raise ValueError("已有降雨和模拟结果的事件数量不一致，无法追加")
        if old_rainfall.shape[1] != rainfall_array.shape[1]:
            raise ValueError("已有数据集与新数据的降雨序列长度不一致，无法追加")
        if old_output.shape[1:] != output_array.shape[1:]:
            raise ValueError("已有数据集与新数据的节点数或模拟序列长度不一致，无法追加")
        if saved_rainfall.get("time_step_min", time_step_min) != time_step_min:
            raise ValueError("已有数据集与新数据的时间步长不一致，无法追加")
        if saved_rainfall.get("sequence_length", rainfall_array.shape[1]) != rainfall_array.shape[1]:
            raise ValueError("已有数据集元信息中的序列长度不一致，无法追加")
        old_node_names = saved_rainfall.get("node_names")
        if old_node_names is not None and list(old_node_names) != node_names:
            raise ValueError("已有数据集与新数据的节点顺序不一致，无法追加")
        old_variable = saved_rainfall.get("output_variable")
        if old_variable is not None and old_variable != variable:
            raise ValueError("已有数据集与新数据的模拟变量不一致，无法追加")

        old_event_count = len(old_rainfall)
        old_time_info = list(saved_rainfall.get("time_info", []))
        old_event_ids = list(saved_rainfall.get("event_ids", []))
        if old_time_info and len(old_time_info) != old_event_count:
            raise ValueError("已有数据集的时间信息与事件数量不一致，无法追加")
        if old_event_ids and len(old_event_ids) != old_event_count:
            raise ValueError("已有数据集的事件 ID 与事件数量不一致，无法追加")
        if not old_event_ids:
            old_event_ids = [f"existing_{i + 1:04d}" for i in range(old_event_count)]

        rainfall_array = np.concatenate((old_rainfall, rainfall_array), axis=0)
        output_array = np.concatenate((old_output, output_array), axis=0)
        event_ids = old_event_ids + event_ids
        time_info = old_time_info + time_info
        rainfall_data["rainfall"] = rainfall_array
        rainfall_data["time_info"] = time_info
        rainfall_data["event_ids"] = event_ids

    np.save(rainfall_path, rainfall_data)
    np.save(output_path, output_array)
    return rainfall_array, output_array, event_ids, time_step_min


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 SWMM INP/OUT 文件生成 STGCNDataset 可加载的 NPY 数据。"
    )
    parser.add_argument(
        "--simulations-dir",
        default="output/simulations",
        help="模拟事件目录，默认 output/simulations",
    )
    parser.add_argument(
        "--dataset-dir",
        default="output/dataset",
        help="数据集输出目录，默认 output/dataset",
    )
    parser.add_argument(
        "--nodes",
        default=",".join(KEY_NODES),
        help="按顺序读取的节点 ID，逗号分隔；默认与 stgcn_train.py 的 KEY_NODES 一致",
    )
    parser.add_argument(
        "--variable",
        default="depth",
        help="OUT 中读取的节点变量，默认 depth，与 stgcn_train.py 一致",
    )
    parser.add_argument(
        "--mode",
        choices=("overwrite", "append"),
        default="overwrite",
        help="数据集已存在时覆盖（默认）或追加",
    )
    args = parser.parse_args()

    node_names = [name.strip() for name in args.nodes.split(",") if name.strip()]
    if not node_names:
        parser.error("--nodes 至少需要一个节点 ID")
    if len(set(node_names)) != len(node_names):
        parser.error("--nodes 不能包含重复的节点 ID")

    rainfall, outputs, event_ids, time_step_min = build_dataset(
        _resolve_path(args.simulations_dir),
        _resolve_path(args.dataset_dir),
        node_names,
        args.variable,
        args.mode,
    )
    print(f"数据集已保存到: {_resolve_path(args.dataset_dir)}")
    print(f"事件: {len(event_ids)}，时间步长: {time_step_min} 分钟")
    print(f"stgcn_rainfall.npy: {rainfall.shape}")
    print(f"stgcn_output.npy: {outputs.shape} (事件, 节点, 时间步)")


if __name__ == "__main__":
    main()
