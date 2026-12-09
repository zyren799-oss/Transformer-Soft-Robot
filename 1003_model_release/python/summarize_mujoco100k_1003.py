#!/usr/bin/env python3
"""Create one concise JSON summary for the MuJoCo-1003 experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=PROJECT_ROOT / "models/mujoco100k_1003",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "reports/mujoco100k_1003",
    )
    parser.add_argument(
        "--original-physical-report",
        type=Path,
        default=(
            PROJECT_ROOT
            / "reports/unfiltered_from_filtered_best/physical_state_estimation.json"
        ),
    )
    parser.add_argument(
        "--original-mismatch-report",
        type=Path,
        default=(
            PROJECT_ROOT
            / "reports/mujoco100k_1003/original_1003_mismatch_d2_d3/state_estimation_report.json"
        ),
    )
    return parser.parse_args()


def compact_state_metrics(method: dict) -> dict:
    estimated = method["estimated"]
    return {
        "shape": estimated["shape"]["all_disks_error_mm"],
        "orientation_error_to_actual_deg": estimated[
            "terminal_direction_error_to_actual_deg"
        ],
        "tip_position_error_to_actual_mm": estimated[
            "terminal_position_error_to_actual_mm"
        ],
    }


def relative_change_percent(new: float, old: float) -> float:
    return 100.0 * (new / old - 1.0)


def main() -> None:
    args = parse_args()
    training = json.loads(
        (args.model_dir / "test_metrics.json").read_text(encoding="utf-8")
    )
    physical = json.loads(
        (args.report_dir / "physical_state_estimation.json").read_text(
            encoding="utf-8"
        )
    )
    mismatch = json.loads(
        (
            args.report_dir
            / "mismatch_d2_d3/state_estimation_report.json"
        ).read_text(encoding="utf-8")
    )
    original_physical = json.loads(
        args.original_physical_report.read_text(encoding="utf-8")
    )
    original_mismatch = json.loads(
        args.original_mismatch_report.read_text(encoding="utf-8")
    )
    generation = json.loads(
        (PROJECT_ROOT / "data/mujoco/static_100k_nominal.json").read_text(
            encoding="utf-8"
        )
    )
    stage1 = json.loads(
        (
            PROJECT_ROOT
            / "models/mujoco100k_1003_filtered/test_metrics.json"
        ).read_text(encoding="utf-8")
    )
    forward_benchmark = json.loads(
        (args.report_dir / "forward_benchmark.json").read_text(encoding="utf-8")
    )
    simulation_128 = json.loads(
        (args.report_dir / "simulation_state_estimation_128.json").read_text(
            encoding="utf-8"
        )
    )
    direct_transfer = json.loads(
        (args.report_dir / "direct_transfer_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    paired_comparison = json.loads(
        (
            args.report_dir / "paired_comparison_vs_original_1003.json"
        ).read_text(encoding="utf-8")
    )
    transformer_physical = physical["methods"]["Transformer"]
    summary = {
        "model": "MuJoCo 100k, two-stage 1003 protocol",
        "checkpoint": str(
            (args.model_dir / "compact_0930_transformer.pt").resolve()
        ),
        "data_generation": generation,
        "training": {
            "stage1_filtered": stage1["training"],
            "stage1_data": stage1["data"],
            "stage2_complete_100k": training["training"],
            "stage2_data": training["data"],
            "parameter_count": training["parameter_count"],
            "model_config": training["model_config"],
        },
        "nominal_mujoco_forward_test": training["test"],
        "forward_timing": forward_benchmark["models"]["Transformer"][
            "timing"
        ],
        "direct_prediction_before_endpoint_optimization": direct_transfer[
            "direct_prediction"
        ],
        "independent_nominal_mujoco_state_estimation_128": simulation_128,
        "physical_0429": {
            "shape": transformer_physical["shape"],
            "orientation_error_deg": transformer_physical[
                "orientation_error_deg"
            ],
            "tip_position_error_mm": transformer_physical[
                "tip_position_error_mm"
            ],
            "runtime_ms_per_case": transformer_physical["runtime_ms_per_case"],
            "all_methods": physical["methods"],
        },
        "mismatched_mujoco": {},
        "comparison_to_original_1003": {
            "physical_0429": {},
            "mismatched_mujoco": {},
        },
        "paired_bootstrap_vs_original_1003": paired_comparison,
    }
    for condition, values in mismatch["conditions"].items():
        method = values["methods"]["1003 Transformer"]
        summary["mismatched_mujoco"][condition] = {
            "shape": method["estimated"]["shape"],
            "orientation_error_to_actual_deg": method["estimated"][
                "terminal_direction_error_to_actual_deg"
            ],
            "tip_position_error_to_actual_mm": method["estimated"][
                "terminal_position_error_to_actual_mm"
            ],
            "prior": method["prior"],
            "all_methods": values["methods"],
        }

    old_physical = original_physical["methods"]["Transformer"]
    new_shape = transformer_physical["shape"]["all_disks_error_mm"]
    old_shape = old_physical["shape"]["all_disks_error_mm"]
    summary["comparison_to_original_1003"]["physical_0429"] = {
        "new_shape": new_shape,
        "original_shape": old_shape,
        "mean_change_percent": relative_change_percent(
            new_shape["mean"], old_shape["mean"]
        ),
        "p90_change_percent": relative_change_percent(
            new_shape["p90"], old_shape["p90"]
        ),
        "new_orientation_error_deg": transformer_physical[
            "orientation_error_deg"
        ],
        "original_orientation_error_deg": old_physical[
            "orientation_error_deg"
        ],
    }
    for condition in sorted(
        set(mismatch["conditions"]) & set(original_mismatch["conditions"])
    ):
        new_metrics = compact_state_metrics(
            mismatch["conditions"][condition]["methods"]["1003 Transformer"]
        )
        old_metrics = compact_state_metrics(
            original_mismatch["conditions"][condition]["methods"]
            ["1003 Transformer"]
        )
        summary["comparison_to_original_1003"]["mismatched_mujoco"][
            condition
        ] = {
            "new": new_metrics,
            "original": old_metrics,
            "shape_mean_change_percent": relative_change_percent(
                new_metrics["shape"]["mean"],
                old_metrics["shape"]["mean"],
            ),
            "shape_p90_change_percent": relative_change_percent(
                new_metrics["shape"]["p90"],
                old_metrics["shape"]["p90"],
            ),
        }
    output = args.report_dir / "summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
