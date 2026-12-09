#!/usr/bin/env python3
"""Test simulation-selected legacy position-only inversion on 0429 real data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
)
from compare_post_input_latent_inversion_uiuc_gatech import LegacyHiddenAdapter
from estimate_state_from_tip_pose import EstimatorConfig
from evaluate_legacy_position_only_hidden_inversion import (
    CONFIGS,
    PositionOnlyConfig,
    evaluate,
)
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
    load_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION_REPORT = (
    PROJECT_ROOT / "reports" / "legacy_old_sim_position_only_hidden_inversion.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "legacy_position_only_0429_frozen.json"
)
DEFAULT_SWEEP_OUTPUT = (
    PROJECT_ROOT / "reports" / "legacy_position_only_0429_exploratory_sweep.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_LEGACY_POSITION_CHECKPOINT
    )
    parser.add_argument(
        "--selection-report", type=Path, default=DEFAULT_SELECTION_REPORT
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-exploratory-sweep", action="store_true")
    parser.add_argument("--sweep-output", type=Path, default=DEFAULT_SWEEP_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection_report = json.loads(args.selection_report.read_text(encoding="utf-8"))
    config = PositionOnlyConfig(**selection_report["selection"]["selected_config"])
    latent_depth = int(selection_report["protocol"]["latent_depth"])

    records = load_records(args.data_root, args.orientation_utils)
    if len(records) != 35:
        raise ValueError(f"expected 35 usable 0429 records, got {len(records)}")
    sample_arrays = {
        "pulls": np.asarray(
            [[record["pull_m"]] for record in records], dtype=np.float32
        ),
        "angles": np.stack([record["angles_deg"] for record in records]),
        "truth": np.stack([record["measured_disks_cm"] for record in records]),
        "sample_ids": np.asarray(
            [f"{record['dataset']}/{record['capture']}" for record in records]
        ),
    }

    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=latent_depth)
    result = evaluate(adapter, sample_arrays, config)
    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "real_dataset": str(args.data_root.resolve()),
            "selection_report": str(args.selection_report.resolve()),
            "selected_config_name": config.name,
            "selected_config_source": "old-physics simulation validation only",
            "real_data_used_for_configuration_selection": False,
            "latent_depth": latent_depth,
            "optimized_variable": "hidden tokens; physical controls held fixed",
            "measured_observation_in_objective": ["terminal 3-D position"],
            "terminal_orientation_used": False,
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_final_scoring_only": True,
            "num_cases": len(records),
            "record_ids": sample_arrays["sample_ids"].tolist(),
        },
        "frozen_0429_evaluation": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    direct = result["direct_forward"]["all_disks_error_mm"]
    inverse = result["inverse_position_only"]["all_disks_error_mm"]
    direct_tip = result["direct_forward"]["tip_error_mm"]
    inverse_tip = result["inverse_position_only"]["tip_error_mm"]
    print(
        f"0429 all disks: mean {direct['mean']:.3f} -> {inverse['mean']:.3f} mm, "
        f"P90 {direct['p90']:.3f} -> {inverse['p90']:.3f} mm, "
        f"max {direct['max']:.3f} -> {inverse['max']:.3f} mm"
    )
    print(
        f"0429 tip: mean {direct_tip['mean']:.3f} -> {inverse_tip['mean']:.3f} mm, "
        f"P90 {direct_tip['p90']:.3f} -> {inverse_tip['p90']:.3f} mm, "
        f"max {direct_tip['max']:.3f} -> {inverse_tip['max']:.3f} mm"
    )
    print(f"Report: {args.output.resolve()}")

    if args.run_exploratory_sweep:
        candidates = []
        for candidate_config in CONFIGS:
            candidate = evaluate(adapter, sample_arrays, candidate_config)
            candidates.append(candidate)
            metric = candidate["inverse_position_only"]["all_disks_error_mm"]
            print(
                f"exploratory {candidate_config.name}: mean={metric['mean']:.3f} mm, "
                f"P90={metric['p90']:.3f} mm, max={metric['max']:.3f} mm",
                flush=True,
            )
        best_index = min(
            range(len(candidates)),
            key=lambda index: candidates[index]["inverse_position_only"][
                "all_disks_error_mm"
            ]["p90"],
        )
        sweep_report = {
            "warning": (
                "Exploratory only: the best candidate is selected using 0429 real "
                "intermediate-disk ground truth and is not a blind/frozen result."
            ),
            "observations_used_by_optimizer": ["terminal 3-D position"],
            "terminal_orientation_used": False,
            "best_config_name": CONFIGS[best_index].name,
            "best": candidates[best_index],
            "candidates": candidates,
        }
        args.sweep_output.parent.mkdir(parents=True, exist_ok=True)
        args.sweep_output.write_text(
            json.dumps(sweep_report, indent=2), encoding="utf-8"
        )
        print(f"Exploratory sweep: {args.sweep_output.resolve()}")


if __name__ == "__main__":
    main()
