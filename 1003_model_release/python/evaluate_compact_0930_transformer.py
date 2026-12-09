#!/usr/bin/env python3
"""Evaluate a compact 0930 Transformer on simulation and 0429 H0 inversion."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from compare_legacy_transformer_uiuc_gatech import (
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from compare_post_input_latent_inversion_uiuc_gatech import (
    CONFIGS,
    LegacyHiddenAdapter,
    evaluate,
)
from estimate_state_from_tip_pose import EstimatorConfig, angular_error_deg
from evaluate_large_transformer_real_datasets import load_0429
from evaluate_legacy_position_only_hidden_inversion import recreate_splits, select_subset
from train_0930d_encoder_decoder import DEFAULT_CSV, distribution
from train_static_shape_transformer import load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "compact_0930_d192_l6_ff576"
    / "compact_0930_transformer.pt"
)
DEFAULT_REFERENCE_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "0930_legacy_transformer_orientation"
    / "forward_all_disks_orientation_transformer.pt"
)
DEFAULT_REFERENCE_REPORT = PROJECT_ROOT / "reports" / "0930_full_h0_adam_0429.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "compact_0930_d192_l6_comparison.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--reference-checkpoint", type=Path, default=DEFAULT_REFERENCE_CHECKPOINT
    )
    parser.add_argument("--reference-report", type=Path, default=DEFAULT_REFERENCE_REPORT)
    parser.add_argument("--sim-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--selection-samples", type=int, default=256)
    parser.add_argument("--simulation-test-samples", type=int, default=512)
    parser.add_argument("--sample-seed", type=int, default=20261002)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def fixed_config(name: str):
    return next(config for config in CONFIGS if config.name == name)


def compact_score(result: dict) -> float:
    return float(result["estimated_shape"]["all_disks_error_mm"]["p90"])


def predict_all(
    estimator: LegacyTipPoseGradientStateEstimator,
    pulls: np.ndarray,
    angles: np.ndarray,
    *,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    positions: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(pulls), batch_size):
            pull_t = torch.as_tensor(
                pulls[start : start + batch_size],
                dtype=torch.float32,
                device=estimator.device,
            )
            angle_t = torch.as_tensor(
                angles[start : start + batch_size],
                dtype=torch.float32,
                device=estimator.device,
            )
            position, direction = estimator.forward(pull_t, angle_t)
            positions.append(position.cpu().numpy())
            directions.append(direction.cpu().numpy())
    return np.concatenate(positions), np.concatenate(directions)


def forward_metrics(
    estimator: LegacyTipPoseGradientStateEstimator,
    pulls: np.ndarray,
    angles: np.ndarray,
    truth: np.ndarray,
    direction_truth: np.ndarray,
) -> dict:
    positions, directions = predict_all(estimator, pulls, angles)
    coordinate_difference = positions - truth
    direction_t = torch.as_tensor(direction_truth, dtype=torch.float32)
    direction_p = torch.as_tensor(directions, dtype=torch.float32)
    return {
        "coordinate_rmse_mm": float(
            np.sqrt(np.mean(coordinate_difference**2)) * 10.0
        ),
        "coordinate_mae_mm": float(np.mean(np.abs(coordinate_difference)) * 10.0),
        "shape": shape_metrics(positions, truth),
        "orientation_error_deg": distribution(
            angular_error_deg(direction_p, direction_t).numpy()
        ),
    }


def benchmark(
    estimator: LegacyTipPoseGradientStateEstimator,
    pull: np.ndarray,
    angles: np.ndarray,
    iterations: int = 1000,
) -> dict:
    pull_t = torch.as_tensor(pull[:1], dtype=torch.float32, device=estimator.device)
    angle_t = torch.as_tensor(angles[:1], dtype=torch.float32, device=estimator.device)
    with torch.no_grad():
        for _ in range(100):
            estimator.forward(pull_t, angle_t)
        if estimator.device.type == "cuda":
            torch.cuda.synchronize(estimator.device)
        start = time.perf_counter()
        for _ in range(iterations):
            estimator.forward(pull_t, angle_t)
        if estimator.device.type == "cuda":
            torch.cuda.synchronize(estimator.device)
    elapsed = time.perf_counter() - start
    return {
        "iterations": iterations,
        "milliseconds_per_sample": 1000.0 * elapsed / iterations,
        "frequency_hz": iterations / elapsed,
    }


def main() -> None:
    args = parse_args()
    base_config = EstimatorConfig(steps=1)
    compact_estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint, device=args.device, config=base_config
    )
    reference_estimator = LegacyTipPoseGradientStateEstimator(
        args.reference_checkpoint, device=args.device, config=base_config
    )
    compact_adapter = LegacyHiddenAdapter(compact_estimator, latent_depth=0)

    simulation = load_dataset(args.sim_csv)
    _, validation_indices, test_indices = recreate_splits(len(simulation.lact_m), 42)
    rng = np.random.default_rng(args.sample_seed)
    selected_validation_indices = select_subset(
        validation_indices, args.selection_samples, rng
    )
    selected_test_indices = select_subset(
        test_indices, args.simulation_test_samples, rng
    )

    def sim_arrays(indices: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "pulls": simulation.lact_m[indices],
            "angles": simulation.angles_deg[indices],
            "truth": simulation.positions_cm[indices],
            "directions": simulation.orientations[indices],
        }

    validation = sim_arrays(selected_validation_indices)
    print("Selecting H0 configuration on simulation validation only ...", flush=True)
    simulation_candidates = []
    for config in CONFIGS:
        metrics = evaluate(
            compact_adapter,
            validation["pulls"],
            validation["angles"],
            validation["truth"],
            validation["directions"],
            config,
        )
        simulation_candidates.append({"config": asdict(config), "metrics": metrics})
        print(
            f"  {config.name}: P90={compact_score(metrics):.3f} mm", flush=True
        )
    simulation_selected = min(
        simulation_candidates, key=lambda item: compact_score(item["metrics"])
    )
    selected_config = fixed_config(simulation_selected["config"]["name"])
    same_0930_config = fixed_config("offset_0p20")

    test = sim_arrays(selected_test_indices)
    simulation_test = evaluate(
        compact_adapter,
        test["pulls"],
        test["angles"],
        test["truth"],
        test["directions"],
        selected_config,
    )
    full_test_forward_compact = forward_metrics(
        compact_estimator,
        simulation.lact_m[test_indices],
        simulation.angles_deg[test_indices],
        simulation.positions_cm[test_indices],
        simulation.orientations[test_indices],
    )
    full_test_forward_reference = forward_metrics(
        reference_estimator,
        simulation.lact_m[test_indices],
        simulation.angles_deg[test_indices],
        simulation.positions_cm[test_indices],
        simulation.orientations[test_indices],
    )

    real = load_0429(args.data_0429_root, args.orientation_utils)
    real_selected = evaluate(
        compact_adapter,
        np.asarray(real["pulls"]),
        np.asarray(real["angles"]),
        np.asarray(real["truth"]),
        np.asarray(real["directions"]),
        selected_config,
    )
    real_same_config = evaluate(
        compact_adapter,
        np.asarray(real["pulls"]),
        np.asarray(real["angles"]),
        np.asarray(real["truth"]),
        np.asarray(real["directions"]),
        same_0930_config,
    )

    compact_checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    reference_checkpoint = torch.load(
        args.reference_checkpoint, map_location="cpu", weights_only=False
    )
    compact_parameters = sum(
        value.numel() for value in compact_checkpoint["model_state_dict"].values()
    )
    reference_parameters = sum(
        value.numel() for value in reference_checkpoint["model_state_dict"].values()
    )
    reference_report = json.loads(args.reference_report.read_text(encoding="utf-8"))
    report = {
        "protocol": {
            "compact_checkpoint": str(args.checkpoint.resolve()),
            "reference_checkpoint": str(args.reference_checkpoint.resolve()),
            "training_data": str(args.sim_csv.resolve()),
            "compact_trained_from_scratch": True,
            "teacher_or_distillation_used": False,
            "real_data_used_for_training_or_selection": False,
            "h0_selection_dataset": "seeded subset of simulation validation split",
            "h0_selection_samples": args.selection_samples,
            "simulation_test_samples": args.simulation_test_samples,
            "intermediate_disks_used_by_online_optimizer": False,
        },
        "model_size": {
            "compact_parameters": compact_parameters,
            "reference_0930_parameters": reference_parameters,
            "retained_fraction": compact_parameters / reference_parameters,
            "reduction_fraction": 1.0 - compact_parameters / reference_parameters,
        },
        "simulation_forward_full_test": {
            "compact": full_test_forward_compact,
            "reference_0930": full_test_forward_reference,
        },
        "simulation_h0_selection": {
            "selected_config_name": selected_config.name,
            "candidates": simulation_candidates,
        },
        "simulation_h0_frozen_test": simulation_test,
        "real_0429": {
            "num_cases": len(np.asarray(real["pulls"])),
            "record_ids": real["record_ids"],
            "simulation_selected_config": real_selected,
            "same_offset_0p20_as_reported_0930": real_same_config,
        },
        "reported_reference_0930_0429": reference_report,
        "single_sample_forward_speed": {
            "compact": benchmark(
                compact_estimator, simulation.lact_m, simulation.angles_deg
            ),
            "reference_0930": benchmark(
                reference_estimator, simulation.lact_m, simulation.angles_deg
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for label, result in (
        ("0429 simulation-selected", real_selected),
        ("0429 same offset_0p20", real_same_config),
    ):
        metric = result["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{label}: mean={metric['mean']:.3f} mm, P90={metric['p90']:.3f} mm, "
            f"max={metric['max']:.3f} mm, <=5.4={metric['fraction_le_target']:.3f}",
            flush=True,
        )
    print(f"Report: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
