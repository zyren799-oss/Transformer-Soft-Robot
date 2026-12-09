#!/usr/bin/env python3
"""Evaluate direct (pre-optimization) transfer of the MuJoCo-trained model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_report1_forward import metrics, predict_transformer
from compare_legacy_transformer_uiuc_gatech import (
    LegacyTipPoseGradientStateEstimator,
)
from estimate_state_from_tip_pose import EstimatorConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "models/mujoco100k_1003/compact_0930_transformer.pt"
        ),
    )
    parser.add_argument(
        "--physical-arrays",
        type=Path,
        default=(
            PROJECT_ROOT
            / "reports/mujoco100k_1003/physical_state_estimation.npz"
        ),
    )
    parser.add_argument(
        "--simulation-arrays",
        type=Path,
        default=PROJECT_ROOT / "reports/report1_mujoco_validation.npz",
    )
    parser.add_argument(
        "--mismatch-report",
        type=Path,
        default=(
            PROJECT_ROOT
            / "reports/mujoco100k_1003/mismatch_d2_d3/state_estimation_report.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "reports/mujoco100k_1003/direct_transfer_metrics.json"
        ),
    )
    return parser.parse_args()


def evaluate(
    estimator: LegacyTipPoseGradientStateEstimator,
    pulls: np.ndarray,
    angles: np.ndarray,
    truth: np.ndarray,
    directions: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    predicted_shape, predicted_direction = predict_transformer(
        estimator,
        np.asarray(pulls, dtype=np.float64),
        np.asarray(angles, dtype=np.float64),
    )
    return (
        metrics(predicted_shape, truth, predicted_direction, directions),
        predicted_shape,
        predicted_direction,
    )


def main() -> None:
    args = parse_args()
    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device="auto",
        config=EstimatorConfig(steps=1),
    )

    physical = np.load(args.physical_arrays)
    physical_metrics, physical_shape, physical_direction = evaluate(
        estimator,
        physical["pulls_m"],
        physical["angles_deg"],
        np.asarray(physical["truth_cm"], dtype=np.float64),
        np.asarray(physical["measured_direction"], dtype=np.float64),
    )

    simulation = np.load(args.simulation_arrays)
    simulation_metrics, simulation_shape, simulation_direction = evaluate(
        estimator,
        simulation["pulls_m"],
        simulation["angles_deg"],
        np.asarray(simulation["positions_cm"][:, 1:], dtype=np.float64),
        np.asarray(simulation["terminal_directions"], dtype=np.float64),
    )

    mismatch = json.loads(args.mismatch_report.read_text(encoding="utf-8"))
    mismatch_summary = {}
    for condition, values in mismatch["conditions"].items():
        method = values["methods"]["1003 Transformer"]
        mismatch_summary[condition] = {
            "prior": method["prior"],
            "estimated": method["estimated"],
        }

    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "direct_prediction": "network forward pass before endpoint optimization",
            "physical_cases": int(len(physical["pulls_m"])),
            "independent_mujoco_cases": int(len(simulation["pulls_m"])),
        },
        "direct_prediction": {
            "physical_0429": physical_metrics,
            "independent_nominal_mujoco_128": simulation_metrics,
        },
        "mismatch_prior_and_estimated": mismatch_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        physical_record_ids=physical["record_ids"],
        physical_truth_cm=physical["truth_cm"],
        physical_predicted_cm=physical_shape,
        physical_predicted_direction=physical_direction,
        simulation_sample_ids=simulation["sample_ids"],
        simulation_truth_cm=simulation["positions_cm"][:, 1:],
        simulation_predicted_cm=simulation_shape,
        simulation_predicted_direction=simulation_direction,
    )
    print(json.dumps(report["direct_prediction"], indent=2), flush=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
