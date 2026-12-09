#!/usr/bin/env python3
"""Cross-validate a low-dimensional real-data residual shape calibrator.

At deployment the calibrator consumes only the frozen network prediction and
the measured terminal position/direction.  Full intermediate-disk positions
are required only in the offline calibration set.  Two validation protocols
are reported:

* leave-one-pull-level-out: the angle family is calibrated at other pulls;
* leave-one-angle-family-out: the complete rotation pattern is unseen.

The second protocol is the stricter estimate for arbitrary new disk rotations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare_legacy_transformer_uiuc_gatech import shape_metrics
from estimate_state_from_tip_pose import EstimatorConfig, TipPoseGradientStateEstimator
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
    load_records,
)
from validate_uiuc_gatech_tip_pose import (
    DEFAULT_DATASET,
    model_angles,
    parse_matlab_release,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer_large"
    / "static_shape_transformer.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "endpoint_residual_calibration.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--uiuc-dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--tip-anchor-power", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def load_uiuc(path: Path) -> dict:
    selected = [
        record
        for record in parse_matlab_release(path)
        if record.has_direction and record.group in {"567_90", "91011_90"}
    ]
    if len(selected) != 8:
        raise ValueError(f"expected 8 compatible UIUC records, got {len(selected)}")
    return {
        "pulls": np.asarray([[r.pull_m] for r in selected], dtype=np.float32),
        "angles": np.stack([model_angles(r) for r in selected]),
        "truth": np.stack([r.points_cm[1:] for r in selected]),
        "directions": np.stack([r.tip_direction for r in selected]),
        "groups": np.asarray([r.group for r in selected]),
        "ids": [str(r.matlab_index) for r in selected],
    }


def load_0429(root: Path, orientation_utils: Path) -> dict:
    records = load_records(root, orientation_utils)
    if len(records) != 35:
        raise ValueError(f"expected 35 usable 0429 records, got {len(records)}")
    return {
        "pulls": np.asarray([[r["pull_m"]] for r in records], dtype=np.float32),
        "angles": np.stack([r["angles_deg"] for r in records]),
        "truth": np.stack([r["measured_disks_cm"] for r in records]),
        "directions": np.stack([r["tip_direction"] for r in records]),
        "groups": np.asarray([r["dataset"] for r in records]),
        "ids": [f"{r['dataset']}/{r['capture']}" for r in records],
    }


def forward_prior(estimator: TipPoseGradientStateEstimator, arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        positions, directions = estimator.forward(
            torch.as_tensor(arrays["pulls"], dtype=torch.float32, device=estimator.device),
            torch.as_tensor(arrays["angles"], dtype=torch.float32, device=estimator.device),
        )
    return positions.cpu().numpy(), directions.cpu().numpy()


def endpoint_features(
    prior_shape: np.ndarray,
    prior_direction: np.ndarray,
    measured_tip: np.ndarray,
    measured_direction: np.ndarray,
) -> np.ndarray:
    """Ten-dimensional endpoint discrepancy feature vector."""
    return np.concatenate(
        [
            measured_tip - prior_shape[:, -1],
            measured_direction - prior_direction,
            np.cross(prior_direction, measured_direction),
            np.sum(prior_direction * measured_direction, axis=1, keepdims=True),
        ],
        axis=1,
    ).astype(np.float64)


def ridge_predict(
    features: np.ndarray,
    targets: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    alpha: float,
) -> np.ndarray:
    train_x = features[train_indices]
    mean_x = train_x.mean(axis=0)
    std_x = train_x.std(axis=0)
    std_x[std_x < 1e-6] = 1.0
    normalized_train = (train_x - mean_x) / std_x
    target_mean = targets[train_indices].mean(axis=0)
    centered_target = targets[train_indices] - target_mean
    gram = normalized_train.T @ normalized_train
    weights = np.linalg.solve(
        gram + alpha * np.eye(gram.shape[0]),
        normalized_train.T @ centered_target,
    )
    return ((features[test_indices] - mean_x) / std_x) @ weights + target_mean


def folds_from_keys(keys: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, str]]:
    folds = []
    for key in sorted(set(keys.tolist())):
        test = np.flatnonzero(keys == key)
        train = np.flatnonzero(keys != key)
        folds.append((train, test, str(key)))
    return folds


def cross_validated_prediction(
    prior: np.ndarray,
    truth: np.ndarray,
    features: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray, str]],
    *,
    alpha: float,
    tip_anchor_power: float,
) -> tuple[np.ndarray, list[dict]]:
    target_residual = (truth - prior).reshape(len(truth), -1).astype(np.float64)
    predicted_residual = np.zeros_like(target_residual)
    fold_rows = []
    for train, test, label in folds:
        predicted_residual[test] = ridge_predict(
            features, target_residual, train, test, alpha
        )
        fold_rows.append(
            {"held_out": label, "train_cases": len(train), "test_cases": len(test)}
        )
    predicted = prior + predicted_residual.reshape(prior.shape).astype(np.float32)

    # The measured terminal position is an allowed online observation.  Anchor it
    # exactly while distributing the remaining correction smoothly from the base.
    arc = (np.arange(1, 11, dtype=np.float32) / 10.0) ** tip_anchor_power
    tip_delta = truth[:, -1] - predicted[:, -1]
    predicted = predicted + arc[None, :, None] * tip_delta[:, None, :]
    return predicted, fold_rows


def evaluate_protocol(
    prior: np.ndarray,
    truth: np.ndarray,
    features: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray, str]],
    *,
    alpha: float,
    tip_anchor_power: float,
) -> dict:
    predicted, fold_rows = cross_validated_prediction(
        prior,
        truth,
        features,
        folds,
        alpha=alpha,
        tip_anchor_power=tip_anchor_power,
    )
    return {
        "metrics": shape_metrics(predicted, truth),
        "folds": fold_rows,
    }


def evaluate_dataset(
    estimator: TipPoseGradientStateEstimator,
    arrays: dict,
    *,
    alpha: float,
    tip_anchor_power: float,
) -> dict:
    prior, prior_direction = forward_prior(estimator, arrays)
    truth = arrays["truth"]
    features = endpoint_features(
        prior, prior_direction, truth[:, -1], arrays["directions"]
    )
    pull_keys = np.asarray(
        [f"{1000.0 * value:.3f}mm" for value in arrays["pulls"][:, 0]]
    )
    group_keys = np.asarray(arrays["groups"])
    return {
        "num_cases": len(truth),
        "num_angle_families": len(set(group_keys.tolist())),
        "direct_forward": shape_metrics(prior, truth),
        "leave_one_pull_level_out": evaluate_protocol(
            prior,
            truth,
            features,
            folds_from_keys(pull_keys),
            alpha=alpha,
            tip_anchor_power=tip_anchor_power,
        ),
        "leave_one_angle_family_out": evaluate_protocol(
            prior,
            truth,
            features,
            folds_from_keys(group_keys),
            alpha=alpha,
            tip_anchor_power=tip_anchor_power,
        ),
    }


def print_score(dataset: str, protocol: str, result: dict) -> None:
    score = result["metrics"]["all_disks_error_mm"]
    print(
        f"{dataset} {protocol}: mean={score['mean']:.3f} mm, "
        f"P90={score['p90']:.3f} mm, max={score['max']:.3f} mm, "
        f"<=5.4mm={score['fraction_le_target']:.3f}"
    )


def main() -> None:
    args = parse_args()
    estimator = TipPoseGradientStateEstimator(
        args.checkpoint, device=args.device, config=EstimatorConfig(steps=1)
    )
    datasets = {
        "uiuc_gatech": evaluate_dataset(
            estimator,
            load_uiuc(args.uiuc_dataset),
            alpha=args.ridge_alpha,
            tip_anchor_power=args.tip_anchor_power,
        ),
        "0429": evaluate_dataset(
            estimator,
            load_0429(args.data_0429_root, args.orientation_utils),
            alpha=args.ridge_alpha,
            tip_anchor_power=args.tip_anchor_power,
        ),
    }
    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "method": "10-feature ridge residual calibration plus exact smooth tip anchoring",
            "ridge_alpha": args.ridge_alpha,
            "tip_anchor_power": args.tip_anchor_power,
            "online_inputs": [
                "frozen network shape and direction",
                "measured terminal position",
                "measured terminal direction",
            ],
            "offline_calibration_requires_internal_disks": True,
            "held_out_samples_are_never_used_to_fit_their_residual": True,
            "interpretation": {
                "leave_one_pull_level_out": (
                    "interpolation/extrapolation after each tested angle family has other "
                    "pull levels in the calibration set"
                ),
                "leave_one_angle_family_out": (
                    "strict generalization to a completely unseen disk-rotation family"
                ),
            },
            "warning": (
                "alpha and feature form were explored on these available real datasets; "
                "results require confirmation on newly collected held-out trajectories"
            ),
        },
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for dataset_name, result in datasets.items():
        print_score(dataset_name, "pull-holdout", result["leave_one_pull_level_out"])
        print_score(dataset_name, "angle-family-holdout", result["leave_one_angle_family_out"])
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
