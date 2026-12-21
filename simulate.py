import argparse
import csv
import math
import os
import re
from pathlib import Path

import numpy as np

from swmm import RainfallGenerator, SWMMSimulator


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须是大于 0 的整数")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须是大于 0 的有限数")
    return number


def _save_simulation_results(results: dict, output_path: Path) -> None:
    if not results or "values" not in results or "timestamps" not in results:
        raise RuntimeError("模拟器未返回有效的时间序列结果")

    values = np.asarray(results["values"]).reshape(-1)
    timestamps = results["timestamps"]
    if len(timestamps) != len(values):
        raise RuntimeError(
            f"模拟结果时间戳数量 ({len(timestamps)}) 与数据点数量 ({len(values)}) 不一致"
        )

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["timestamp", results.get("variable", "value")])
        writer.writerows((str(timestamp), float(value)) for timestamp, value in zip(timestamps, values))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="生成多场随机降雨，调用 SWMM 模拟并保存每场模拟结果。"
    )
    parser.add_argument("--count", type=_positive_int, default=100, help="降雨场数，默认 100")
    parser.add_argument(
        "--output-dir",
        default="output/simulations",
        help="模拟结果输出目录，默认 output/simulations",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="从 event_0001 开始覆盖已存在目录中的脚本生成文件",
    )
    parser.add_argument(
        "--template",
        default="template.inp",
        help="SWMM 模板文件，默认使用 swmm/template.inp",
    )
    parser.add_argument("--node", default="J1", help="要保存结果的节点 ID，默认 J1")
    parser.add_argument(
        "--rain-type",
        choices=("chicago", "triangle"),
        default="chicago",
        help="降雨类型，默认 chicago",
    )
    parser.add_argument("--time-step", type=_positive_int, default=5, help="时间步长（分钟）")
    parser.add_argument("--seq-length", type=_positive_int, default=288, help="每场序列步数")
    parser.add_argument("--min-duration", type=_positive_float, default=1.0, help="最短雨历时（小时）")
    parser.add_argument("--max-duration", type=_positive_float, default=6.0, help="最长雨历时（小时）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（可选）")
    args = parser.parse_args()

    if args.min_duration > args.max_duration:
        parser.error("--min-duration 不能大于 --max-duration")
    max_rain_steps = math.ceil(args.max_duration * 60 / args.time_step)
    if args.seq_length <= max_rain_steps + 12:
        parser.error(
            "--seq-length 必须大于最长降雨步数加 12 步，以便随机安排降雨起止位置"
        )

    if args.seed is not None:
        np.random.seed(args.seed)

    output_dir = Path(args.output_dir).resolve()
    os.makedirs(output_dir, exist_ok=True)

    generator = RainfallGenerator(time_step_min=args.time_step)

    existing_indices = [
        int(match.group(1))
        for path in output_dir.glob("event_*")
        if path.is_dir()
        for match in [re.fullmatch(r"event_(\d+)", path.name)]
        if match is not None
    ]
    first_event_index = 1 if args.overwrite else max(existing_indices, default=0) + 1

    for event_index in range(first_event_index, first_event_index + args.count):
        event_dir = output_dir / f"event_{event_index:04d}"
        if event_dir.exists():
            if not args.overwrite:
                raise FileExistsError(
                    f"目标事件目录已存在，拒绝覆盖: {event_dir}"
                )
            if not event_dir.is_dir():
                raise NotADirectoryError(f"事件路径已存在但不是目录: {event_dir}")
        else:
            event_dir.mkdir(parents=True)

        generated_files = (
            "rainfall.csv",
            "swmm_model.inp",
            "swmm_report.rpt",
            "swmm_output.out",
            "simulation_results.csv",
        )
        for filename in generated_files:
            generated_path = event_dir / filename
            if generated_path.is_dir():
                raise IsADirectoryError(f"预期为文件但发现目录: {generated_path}")
            if generated_path.exists():
                generated_path.unlink()

        simulator = SWMMSimulator(
            template_inp_path=args.template,
            output_dir=str(event_dir),
            output_element=args.node,
            output_type="node",
            output_variable="depth",
        )

        rainfall = generator.generate_random_rainfall_event(
            seq_length=args.seq_length,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            rain_type=args.rain_type,
        )
        generator.export_to_csv(rainfall, str(event_dir / "rainfall.csv"))

        results = simulator.run_swmm_simulation(
            rainfall_mm_h=rainfall,
            time_step_min=args.time_step,
        )
        _save_simulation_results(results, event_dir / "simulation_results.csv")
        generated_index = event_index - first_event_index + 1
        print(f"[{generated_index}/{args.count}] 结果已保存到: {event_dir}")


if __name__ == "__main__":
    main()
