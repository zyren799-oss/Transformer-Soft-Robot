#!/usr/bin/env python3
"""Compare three tip-pose state-estimation methods on physical captures."""

from __future__ import annotations

import json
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
    invert_hidden,
)
from estimate_state_from_tip_pose import EstimatorConfig, angular_error_deg
from evaluate_large_transformer_real_datasets import load_0429
from evaluate_parameter_matched_mlp import MLPStateEstimator
from train_0930d_encoder_decoder import distribution
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRANSFORMER_CHECKPOINT = (
    PROJECT_ROOT / "models" / "report1" / "report1_transformer.pt"
)
MLP_CHECKPOINT = (
    PROJECT_ROOT / "models" / "report1_mlp_2305k" / "parameter_matched_mlp.pt"
)
PHYSICS_REPORT = (
    PROJECT_ROOT / "reports" / "chain_rule_physical_state_inversion_0429.json"
)
PHYSICS_ARRAYS = (
    PROJECT_ROOT / "reports" / "chain_rule_physical_state_inversion_0429.npz"
)
OUTPUT = PROJECT_ROOT / "reports" / "report1_real_state_estimation.json"
ARRAYS = PROJECT_ROOT / "reports" / "report1_real_state_estimation.npz"


def fixed_config(name: str):
    return next(config for config in CONFIGS if config.name == name)


def direction_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    error = angular_error_deg(
        torch.as_tensor(prediction, dtype=torch.float32),
        torch.as_tensor(target, dtype=torch.float32),
    ).numpy()
    return distribution(error)


def neural_result(
    adapter,
    pulls: np.ndarray,
    angles: np.ndarray,
    truth: np.ndarray,
    direction: np.ndarray,
    config,
) -> tuple[dict, dict]:
    result = invert_hidden(
        adapter,
        pulls,
        angles,
        truth[:, -1],
        direction,
        config,
    )
    metrics = {
        "config": asdict(config),
        "shape": shape_metrics(result["estimated_shape_cm"], truth),
        "orientation_error_deg": distribution(
            result["estimated_direction_error_deg"]
        ),
        "tip_position_error_mm": distribution(result["tip_position_error_mm"]),
        "runtime_seconds": float(result["runtime_seconds"]),
        "runtime_ms_per_case": float(1000.0 * result["runtime_seconds"] / len(pulls)),
    }
    return metrics, result


def main() -> None:
    real = load_0429(DEFAULT_DATA_ROOT, DEFAULT_ORIENTATION_UTILS)
    pulls = np.asarray(real["pulls"])
    angles = np.asarray(real["angles"])
    truth = np.asarray(real["truth"])
    direction = np.asarray(real["directions"])
    record_ids = np.asarray(real["record_ids"])
    config = fixed_config("offset_0p20")

    transformer = LegacyTipPoseGradientStateEstimator(
        TRANSFORMER_CHECKPOINT,
        device="auto",
        config=EstimatorConfig(steps=1),
    )
    transformer_adapter = LegacyHiddenAdapter(transformer, latent_depth=0)
    transformer_metrics, transformer_result = neural_result(
        transformer_adapter, pulls, angles, truth, direction, config
    )

    mlp = MLPStateEstimator(MLP_CHECKPOINT, str(transformer.device))
    mlp_metrics, mlp_result = neural_result(
        mlp, pulls, angles, truth, direction, config
    )

    physics_report = json.loads(PHYSICS_REPORT.read_text(encoding="utf-8"))
    physics_arrays = np.load(PHYSICS_ARRAYS)
    if not np.array_equal(record_ids.astype(str), physics_arrays["record_ids"].astype(str)):
        raise ValueError("physical-model arrays do not match the capture order")
    physics_shape = np.asarray(physics_arrays["estimated_shape_cm"])
    physics_direction = np.asarray(physics_arrays["estimated_direction"])
    physics_gradient_seconds = float(
        physics_report["exploratory_selected"]["runtime_seconds"]
    )
    physics_prior_seconds = float(
        physics_report["protocol"]["matlab_total_solve_seconds"]
    )
    physics_total_seconds = physics_prior_seconds + physics_gradient_seconds
    physics_metrics = {
        "config": physics_report["exploratory_selected"]["config"],
        "shape": shape_metrics(physics_shape, truth),
        "orientation_error_deg": direction_metrics(physics_direction, direction),
        "gradient_runtime_seconds": physics_gradient_seconds,
        "prior_runtime_seconds": physics_prior_seconds,
        "runtime_seconds": physics_total_seconds,
        "runtime_ms_per_case": 1000.0 * physics_total_seconds / len(pulls),
    }

    report = {
        "protocol": {
            "evaluation_population": "physical robot captures",
            "num_cases": int(len(pulls)),
            "observations_used_by_optimizer": [
                "terminal 3-D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_scoring_only": True,
            "neural_state": "post-token-projection H0 [sample,11,192]",
            "neural_config_fixed_without_physical_shape_selection": asdict(config),
            "internal_dataset_codes_allowed_in_figure_text": False,
        },
        "methods": {
            "Transformer": transformer_metrics,
            "MLP": mlp_metrics,
            "Physics Model": physics_metrics,
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        ARRAYS,
        record_ids=record_ids,
        truth_cm=truth,
        measured_direction=direction,
        pulls_m=pulls,
        angles_deg=angles,
        transformer_prior_cm=transformer_result["prior_shape_cm"],
        transformer_estimated_cm=transformer_result["estimated_shape_cm"],
        transformer_estimated_direction_error_deg=transformer_result[
            "estimated_direction_error_deg"
        ],
        mlp_prior_cm=mlp_result["prior_shape_cm"],
        mlp_estimated_cm=mlp_result["estimated_shape_cm"],
        mlp_estimated_direction_error_deg=mlp_result[
            "estimated_direction_error_deg"
        ],
        physics_prior_cm=physics_arrays["prior_shape_cm"],
        physics_estimated_cm=physics_shape,
        physics_estimated_direction=physics_direction,
    )
    for name, values in report["methods"].items():
        error = values["shape"]["all_disks_error_mm"]
        print(
            f"{name}: mean={error['mean']:.3f} mm, "
            f"P90={error['p90']:.3f} mm, max={error['max']:.3f} mm, "
            f"time={values['runtime_ms_per_case']:.3f} ms/case",
            flush=True,
        )
    print(f"saved={OUTPUT}", flush=True)
    print(f"arrays={ARRAYS}", flush=True)


if __name__ == "__main__":
    main()
