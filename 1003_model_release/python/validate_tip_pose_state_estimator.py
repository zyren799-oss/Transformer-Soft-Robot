#!/usr/bin/env python3
"""Closed-loop validation of tip-pose gradient state estimation on static data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from estimate_state_from_tip_pose import (
    DEFAULT_CHECKPOINT,
    EstimatorConfig,
    TipPoseGradientStateEstimator,
)
from train_static_shape_transformer import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = (
    PROJECT_ROOT / "data" / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "tip_pose_gradient_validation.json"


def summaries(error_mm: np.ndarray) -> dict[str, float]:
    return {
        "mean_mm": float(error_mm.mean()),
        "median_mm": float(np.median(error_mm)),
        "p90_mm": float(np.quantile(error_mm, 0.90)),
        "p95_mm": float(np.quantile(error_mm, 0.95)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cases", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--pull-error-sigma-mm", type=float, default=3.0)
    parser.add_argument("--angle-error-sigma-deg", type=float, default=6.0)
    parser.add_argument("--position-noise-sigma-mm", type=float, default=0.0)
    parser.add_argument("--orientation-noise-sigma-deg", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    data = load_dataset(args.csv)
    if args.cases > len(data.lact_m):
        raise ValueError("--cases exceeds the number of valid rows")
    indices = rng.choice(len(data.lact_m), size=args.cases, replace=False)
    true_pull = data.lact_m[indices]
    true_angles = data.angles_deg[indices]
    truth = data.positions_cm[indices]
    true_orientation = data.orientations[indices]
    commanded_pull = np.clip(
        true_pull + rng.normal(0.0, args.pull_error_sigma_mm / 1000.0, true_pull.shape),
        0.0, 0.05,
    ).astype(np.float32)
    commanded_angles = true_angles + rng.normal(
        0.0, args.angle_error_sigma_deg, true_angles.shape
    ).astype(np.float32)
    commanded_angles = np.degrees(
        np.arctan2(np.sin(np.radians(commanded_angles)), np.cos(np.radians(commanded_angles)))
    ).astype(np.float32)
    measured_tip = truth[:, -1] + rng.normal(
        0.0, args.position_noise_sigma_mm / 10.0, (args.cases, 3)
    ).astype(np.float32)
    measured_orientation = true_orientation.copy()
    if args.orientation_noise_sigma_deg > 0.0:
        measured_orientation += rng.normal(
            0.0, np.radians(args.orientation_noise_sigma_deg), measured_orientation.shape
        ).astype(np.float32)
        measured_orientation /= np.linalg.norm(measured_orientation, axis=1, keepdims=True)

    estimator = TipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=args.steps),
    )
    with torch.no_grad():
        prior_shape, prior_orientation = estimator.forward(
            torch.as_tensor(commanded_pull, device=estimator.device),
            torch.as_tensor(commanded_angles, device=estimator.device),
        )
    estimate = estimator.estimate_batch(
        commanded_pull, commanded_angles, measured_tip, measured_orientation
    )
    prior = prior_shape.cpu().numpy()
    corrected = estimate["shape_cm"].cpu().numpy()
    prior_error = np.linalg.norm(prior - truth, axis=2) * 10.0
    corrected_error = np.linalg.norm(corrected - truth, axis=2) * 10.0
    estimated_pull = estimate["estimated_pull_m"].cpu().numpy()
    estimated_angles = estimate["estimated_angles_deg"].cpu().numpy()
    pull_error_mm = np.abs(estimated_pull - true_pull)[:, 0] * 1000.0
    angle_difference = np.degrees(
        np.arctan2(
            np.sin(np.radians(estimated_angles - true_angles)),
            np.cos(np.radians(estimated_angles - true_angles)),
        )
    )
    report = {
        "protocol": {
            "source": str(args.csv.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "cases": args.cases,
            "seed": args.seed,
            "command_prior_pull_error_sigma_mm": args.pull_error_sigma_mm,
            "command_prior_angle_error_sigma_deg": args.angle_error_sigma_deg,
            "measurement_position_noise_sigma_mm": args.position_noise_sigma_mm,
            "measurement_orientation_noise_sigma_deg": args.orientation_noise_sigma_deg,
            "optimizer_steps": args.steps,
            "device": str(estimator.device),
        },
        "prior_all_disks": summaries(prior_error.reshape(-1)),
        "estimated_all_disks": summaries(corrected_error.reshape(-1)),
        "prior_hidden_disks_1_to_9": summaries(prior_error[:, :9].reshape(-1)),
        "estimated_hidden_disks_1_to_9": summaries(corrected_error[:, :9].reshape(-1)),
        "prior_tip": summaries(prior_error[:, -1]),
        "estimated_tip": summaries(corrected_error[:, -1]),
        "measurement_fit": {
            "tip_position": summaries(estimate["tip_position_error_mm"].cpu().numpy()),
            "tip_orientation_mean_deg": float(
                estimate["tip_orientation_error_deg"].cpu().numpy().mean()
            ),
        },
        "control_recovery": {
            "pull_absolute_error": summaries(pull_error_mm),
            "angle_absolute_error_mean_deg": float(np.abs(angle_difference).mean()),
            "angle_absolute_error_p90_deg": float(np.quantile(np.abs(angle_difference), 0.90)),
        },
        "runtime": {
            "batch_seconds": float(estimate["runtime_seconds"]),
            "milliseconds_per_case": 1000.0 * float(estimate["runtime_seconds"]) / args.cases,
        },
        "note": (
            "The endpoint supplies fewer independent constraints than the 11 controls. "
            "Control recovery is therefore regularized and non-unique; full-shape error "
            "is the main state-estimation metric."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
