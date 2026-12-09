#!/usr/bin/env python3
"""Compare Transformer, matched MLP, and physics state inversion in MuJoCo."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy.io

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
from evaluate_chain_rule_physical_state_inversion import (
    DEFAULT_LEGACY_MODEL_ROOT,
    DEFAULT_MATLAB,
    DEFAULT_MATLAB_DIR,
    InversionConfig,
    generate_chain_rule_priors,
    invert_physical_state,
)
from evaluate_parameter_matched_mlp import MLPStateEstimator
from train_0930d_encoder_decoder import distribution


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MUJOCO_ARRAYS = PROJECT_ROOT / "reports/report1_mujoco_validation.npz"
TRANSFORMER_CHECKPOINT = PROJECT_ROOT / "models/report1/report1_transformer.pt"
MLP_CHECKPOINT = (
    PROJECT_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
)
PHYSICS_COMMANDS = PROJECT_ROOT / "reports/report1_mujoco_physics_commands.mat"
PHYSICS_PRIORS = PROJECT_ROOT / "reports/report1_mujoco_physics_priors.mat"
OUTPUT = PROJECT_ROOT / "reports/report1_mujoco_state_estimation.json"
ARRAYS = PROJECT_ROOT / "reports/report1_mujoco_state_estimation.npz"


def fixed_neural_config(name: str):
    return next(config for config in CONFIGS if config.name == name)


def direction_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    import torch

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
    data = np.load(MUJOCO_ARRAYS)
    pulls = np.asarray(data["pulls_m"], dtype=np.float64)
    angles = np.asarray(data["angles_deg"], dtype=np.float64)
    truth_with_base = np.asarray(data["positions_cm"], dtype=np.float64)
    truth = truth_with_base[:, 1:]
    direction = np.asarray(data["terminal_directions"], dtype=np.float64)
    sample_ids = np.asarray(data["sample_ids"])
    if not np.all(data["converged"]):
        raise RuntimeError("MuJoCo validation contains unconverged cases")

    neural_config = fixed_neural_config("offset_0p20")
    transformer = LegacyTipPoseGradientStateEstimator(
        TRANSFORMER_CHECKPOINT,
        device="auto",
        config=EstimatorConfig(steps=1),
    )
    transformer_adapter = LegacyHiddenAdapter(transformer, latent_depth=0)
    transformer_metrics, transformer_result = neural_result(
        transformer_adapter,
        pulls,
        angles,
        truth,
        direction,
        neural_config,
    )

    mlp = MLPStateEstimator(MLP_CHECKPOINT, str(transformer.device))
    mlp_metrics, mlp_result = neural_result(
        mlp,
        pulls,
        angles,
        truth,
        direction,
        neural_config,
    )

    if not PHYSICS_PRIORS.exists():
        generate_chain_rule_priors(
            pulls,
            angles,
            commands_mat=PHYSICS_COMMANDS,
            priors_mat=PHYSICS_PRIORS,
            matlab_executable=DEFAULT_MATLAB,
            matlab_dir=DEFAULT_MATLAB_DIR,
            legacy_model_root=DEFAULT_LEGACY_MODEL_ROOT,
        )
    priors = scipy.io.loadmat(PHYSICS_PRIORS, squeeze_me=False)
    prior_state = np.asarray(priors["curvatures"], dtype=np.float64)
    exitflags = np.asarray(priors["exitflags"]).reshape(-1)
    if np.any(exitflags <= 0):
        raise RuntimeError(
            f"MATLAB prior failed at indices {np.flatnonzero(exitflags <= 0).tolist()}"
        )
    physics_config = InversionConfig(
        name="state_offset_20_per_m",
        max_state_offset_per_m=20.0,
        steps=500,
        learning_rate=0.05,
    )
    physics_result = invert_physical_state(
        prior_state,
        truth[:, -1],
        direction,
        physics_config,
        device=transformer.device,
    )
    prior_runtime_seconds = float(np.sum(np.asarray(priors["solve_times_s"])))
    gradient_runtime_seconds = float(physics_result["runtime_seconds"])
    total_physics_runtime = prior_runtime_seconds + gradient_runtime_seconds
    physics_metrics = {
        "config": asdict(physics_config),
        "shape": shape_metrics(physics_result["estimated_shape_cm"], truth),
        "orientation_error_deg": direction_metrics(
            physics_result["estimated_direction"], direction
        ),
        "tip_position_error_mm": distribution(
            np.asarray(physics_result["tip_position_error_mm"])
        ),
        "gradient_runtime_seconds": gradient_runtime_seconds,
        "prior_runtime_seconds": prior_runtime_seconds,
        "runtime_seconds": total_physics_runtime,
        "runtime_ms_per_case": 1000.0 * total_physics_runtime / len(pulls),
    }

    report = {
        "protocol": {
            "evaluation_population": "independent MuJoCo equilibria",
            "num_cases": int(len(pulls)),
            "commands": "stratified held-out inputs selected before simulation",
            "truth_source": "MuJoCo rigid-link elastic-joint dynamics",
            "training_source": "simulation-only historical chain-rule data",
            "observations_used_by_optimizer": [
                "terminal 3-D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_scoring_only": True,
            "neural_state": "post-token-projection H0 [sample,11,192]",
            "neural_config_fixed_without_mujoco_shape_selection": asdict(
                neural_config
            ),
            "physics_config_fixed_without_mujoco_shape_selection": asdict(
                physics_config
            ),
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
        sample_ids=sample_ids,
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
        physics_prior_cm=physics_result["prior_shape_cm"],
        physics_estimated_cm=physics_result["estimated_shape_cm"],
        physics_estimated_direction=physics_result["estimated_direction"],
    )
    for name, values in report["methods"].items():
        error = values["shape"]["all_disks_error_mm"]
        orientation = values["orientation_error_deg"]
        print(
            f"{name}: mean={error['mean']:.3f} mm, P90={error['p90']:.3f} mm, "
            f"max={error['max']:.3f} mm, direction={orientation['mean']:.3f} deg, "
            f"runtime={values['runtime_ms_per_case']:.2f} ms/case"
        )
    print(f"Saved {OUTPUT}")
    print(f"Saved {ARRAYS}")


if __name__ == "__main__":
    main()
