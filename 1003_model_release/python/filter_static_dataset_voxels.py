#!/usr/bin/env python3
"""Keep one static-simulation sample per end-effector position voxel.

The voxel convention intentionally matches the original project's
``uniformize_end_effector_voxel.py``: Rot_EndX/Y/Z are expressed in cm,
the voxel origin is (0, 0, 0), and the integer index is floor(position /
voxel_size).  The source CSV is never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep one simulation row per end-effector position voxel."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--voxel-mm", type=float, default=1.0)
    parser.add_argument("--keep", choices=("first", "random"), default="first")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--x-col", default="Rot_EndX(cm)")
    parser.add_argument("--y-col", default="Rot_EndY(cm)")
    parser.add_argument("--z-col", default="Rot_EndZ(cm)")
    return parser.parse_args()


def voxel_index(values_cm: tuple[float, float, float], voxel_cm: float) -> tuple[int, int, int]:
    return tuple(math.floor(value / voxel_cm) for value in values_cm)


def main() -> None:
    args = parse_args()
    if args.voxel_mm <= 0.0:
        raise ValueError("--voxel-mm must be positive")
    source_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if source_path == output_path:
        raise ValueError("input and output paths must differ")
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    voxel_cm = args.voxel_mm / 10.0
    rng = random.Random(args.seed)
    chosen: dict[tuple[int, int, int], dict[str, str]] = {}
    occupancy: Counter[tuple[int, int, int]] = Counter()
    total_rows = 0
    invalid_rows = 0
    coordinate_min = [float("inf")] * 3
    coordinate_max = [float("-inf")] * 3

    with source_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("CSV header is empty")
        required = (args.x_col, args.y_col, args.z_col)
        missing = [name for name in required if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"missing coordinate columns: {missing}")

        for row in reader:
            total_rows += 1
            try:
                values_cm = tuple(float(row[name]) for name in required)
            except (TypeError, ValueError):
                invalid_rows += 1
                continue
            if not all(math.isfinite(value) for value in values_cm):
                invalid_rows += 1
                continue
            for axis, value in enumerate(values_cm):
                coordinate_min[axis] = min(coordinate_min[axis], value)
                coordinate_max[axis] = max(coordinate_max[axis], value)
            key = voxel_index(values_cm, voxel_cm)
            occupancy[key] += 1
            if key not in chosen:
                chosen[key] = row
            elif args.keep == "random" and rng.randrange(occupancy[key]) == 0:
                chosen[key] = row

        fieldnames = reader.fieldnames

    selected_rows = list(chosen.values())
    if selected_rows and "SampleID" in selected_rows[0]:
        selected_rows.sort(key=lambda row: int(row["SampleID"]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected_rows)
    temporary_path.replace(output_path)

    occupancy_values = list(occupancy.values())
    metadata = {
        "source_csv": str(source_path),
        "output_csv": str(output_path),
        "coordinate_columns_cm": list(required),
        "voxel_size_mm": args.voxel_mm,
        "voxel_origin_cm": [0.0, 0.0, 0.0],
        "index_rule": "floor(coordinate_cm / voxel_size_cm)",
        "keep_strategy": args.keep,
        "random_seed": args.seed if args.keep == "random" else None,
        "source_rows": total_rows,
        "invalid_coordinate_rows": invalid_rows,
        "valid_rows": total_rows - invalid_rows,
        "selected_rows": len(selected_rows),
        "removed_same_voxel_rows": (total_rows - invalid_rows) - len(selected_rows),
        "occupied_voxels": len(occupancy),
        "multi_sample_voxels": sum(value > 1 for value in occupancy_values),
        "maximum_voxel_occupancy": max(occupancy_values, default=0),
        "coordinate_min_cm": coordinate_min,
        "coordinate_max_cm": coordinate_max,
    }
    metadata_path = output_path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Input: {source_path}")
    print(f"Output: {output_path}")
    print(f"Voxel: {args.voxel_mm:g} mm, keep={args.keep}")
    print(
        "Rows: "
        f"source={total_rows}, valid={metadata['valid_rows']}, "
        f"selected={len(selected_rows)}, removed={metadata['removed_same_voxel_rows']}"
    )
    print(
        "Voxels: "
        f"occupied={len(occupancy)}, multi_sample={metadata['multi_sample_voxels']}, "
        f"max_occupancy={metadata['maximum_voxel_occupancy']}"
    )
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
