#!/usr/bin/env python3
"""Evaluate 1003, matched MLP, and chain-rule inversion on SOFA truth.

The nominal pull and disk rotations are model inputs.  The optimizer observes
the SOFA terminal position and SOFA terminal tangent.  SOFA intermediate disk
centers are withheld until offline scoring.  No configuration is selected on
the SOFA shapes.
"""

from __future__ import annotations

import argparse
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
from estimate_state_from_tip_pose import EstimatorConfig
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
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_DATASET = (
    WORKSPACE_ROOT
    / "cosserat_robot_model_project/sofa_softrobot_validation/output/sofa_heldout_50.npz"
)
DEFAULT_TRANSFORMER = PROJECT_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_MLP = PROJECT_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/sofa_state_estimation_50"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--transformer", type=Path, default=DEFAULT_TRANSFORMER)
    parser.add_argument("--mlp", type=Path, default=DEFAULT_MLP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="cpu",
        help="CPU is the default so inverse-optimization results are reproducible",
    )
    parser.add_argument("--skip-physics", action="store_true")
    parser.add_argument("--regenerate-physics-priors", action="store_true")
    return parser.parse_args()


def fixed_neural_config(name: str):
    return next(config for config in CONFIGS if config.name == name)


def direction_distribution(prediction: np.ndarray, target: np.ndarray) -> dict:
    prediction = np.array(prediction, dtype=np.float64, copy=True)
    target = np.array(target, dtype=np.float64, copy=True)
    prediction /= np.linalg.norm(prediction, axis=1, keepdims=True).clip(1e-15)
    target /= np.linalg.norm(target, axis=1, keepdims=True).clip(1e-15)
    cross_norm = np.linalg.norm(np.cross(prediction, target), axis=1)
    dot = np.sum(prediction * target, axis=1)
    errors = np.rad2deg(np.arctan2(cross_norm, dot))
    return distribution(errors)


def neural_result(
    adapter,
    pulls: np.ndarray,
    angles: np.ndarray,
    truth: np.ndarray,
    directions: np.ndarray,
    config,
) -> tuple[dict, dict]:
    result = invert_hidden(
        adapter,
        pulls,
        angles,
        truth[:, -1],
        directions,
        config,
    )
    metrics = {
        "config": asdict(config),
        "prior_shape": shape_metrics(result["prior_shape_cm"], truth),
        "estimated_shape": shape_metrics(result["estimated_shape_cm"], truth),
        "prior_orientation_error_deg": direction_distribution(
            result["prior_direction"], directions
        ),
        "estimated_orientation_error_deg": direction_distribution(
            result["estimated_direction"], directions
        ),
        "terminal_position_residual_mm": distribution(
            result["tip_position_error_mm"]
        ),
        "runtime_seconds": float(result["runtime_seconds"]),
        "runtime_ms_per_case": float(
            1000.0 * result["runtime_seconds"] / len(pulls)
        ),
    }
    return metrics, result


def main() -> None:
    args = parse_args()
    data = np.load(args.dataset)
    valid = (
        np.asarray(data["valid"], dtype=bool)
        if "valid" in data.files
        else np.asarray(data["converged"], dtype=bool)
    )
    if not np.any(valid):
        raise RuntimeError("SOFA dataset has no valid converged cases")
    pulls = np.asarray(data["pulls_m"], dtype=np.float64)[valid]
    angles = np.asarray(data["angles_deg"], dtype=np.float64)[valid]
    truth_with_base = np.asarray(data["positions_cm"], dtype=np.float64)[valid]
    truth = truth_with_base[:, 1:]
    directions = np.asarray(data["terminal_directions"], dtype=np.float64)[valid]
    sample_ids = np.asarray(data["sample_ids"])[valid]

    neural_config = fixed_neural_config("offset_0p20")
    transformer = LegacyTipPoseGradientStateEstimator(
        args.transformer,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    transformer_adapter = LegacyHiddenAdapter(transformer, latent_depth=0)
    transformer_metrics, transformer_result = neural_result(
        transformer_adapter,
        pulls,
        angles,
        truth,
        directions,
        neural_config,
    )

    mlp = MLPStateEstimator(args.mlp, str(transformer.device))
    mlp_metrics, mlp_result = neural_result(
        mlp,
        pulls,
        angles,
        truth,
        directions,
        neural_config,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods = {
        "1003 Transformer": transformer_metrics,
        "Parameter-matched MLP": mlp_metrics,
    }
    physics_result = None
    if not args.skip_physics:
        commands_path = args.output_dir / "physics_commands.mat"
        priors_path = args.output_dir / "physics_priors.mat"
        cached_commands_match = False
        if commands_path.exists() and priors_path.exists():
            cached_commands = scipy.io.loadmat(commands_path, squeeze_me=False)
            cached_pulls = np.asarray(
                cached_commands.get("pulls_m", []), dtype=np.float64
            ).reshape(-1)
            cached_angles = np.asarray(
                cached_commands.get("angles_deg", []), dtype=np.float64
            )
            cached_commands_match = (
                cached_pulls.shape == pulls.shape
                and cached_angles.shape == angles.shape
                and np.allclose(cached_pulls, pulls, atol=1e-12, rtol=0.0)
                and np.allclose(cached_angles, angles, atol=1e-10, rtol=0.0)
            )
        if args.regenerate_physics_priors or not cached_commands_match:
            generate_chain_rule_priors(
                pulls,
                angles,
                commands_mat=commands_path,
                priors_mat=priors_path,
                matlab_executable=DEFAULT_MATLAB,
                matlab_dir=DEFAULT_MATLAB_DIR,
                legacy_model_root=DEFAULT_LEGACY_MODEL_ROOT,
            )
        priors = scipy.io.loadmat(priors_path, squeeze_me=False)
        prior_state = np.asarray(priors["curvatures"], dtype=np.float64)
        exitflags = np.asarray(priors["exitflags"]).reshape(-1)
        if prior_state.shape != (len(pulls), 10, 3):
            raise ValueError(
                f"physics priors do not match current valid cases: {prior_state.shape}"
            )
        if np.any(exitflags <= 0):
            raise RuntimeError(
                "chain-rule prior failed at valid-case indices "
                f"{np.flatnonzero(exitflags <= 0).tolist()}"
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
            directions,
            physics_config,
            device=transformer.device,
        )
        prior_runtime = float(np.sum(np.asarray(priors["solve_times_s"])))
        gradient_runtime = float(physics_result["runtime_seconds"])
        methods["Chain-rule Physics"] = {
            "config": asdict(physics_config),
            "prior_shape": shape_metrics(physics_result["prior_shape_cm"], truth),
            "estimated_shape": shape_metrics(
                physics_result["estimated_shape_cm"], truth
            ),
            "prior_orientation_error_deg": direction_distribution(
                physics_result["prior_direction"], directions
            ),
            "estimated_orientation_error_deg": direction_distribution(
                physics_result["estimated_direction"], directions
            ),
            "terminal_position_residual_mm": distribution(
                physics_result["tip_position_error_mm"]
            ),
            "prior_runtime_seconds": prior_runtime,
            "gradient_runtime_seconds": gradient_runtime,
            "runtime_seconds": prior_runtime + gradient_runtime,
            "runtime_ms_per_case": 1000.0
            * (prior_runtime + gradient_runtime)
            / len(pulls),
        }

    report = {
        "protocol": {
            "evaluation_population": "valid independent SOFA equilibria",
            "dataset": str(args.dataset.resolve()),
            "total_generated_cases": int(len(valid)),
            "valid_scored_cases": int(np.count_nonzero(valid)),
            "nominal_model_inputs": [
                "commanded tendon pull",
                "ten commanded disk rotations",
            ],
            "observations_used_by_optimizer": [
                "SOFA actual terminal 3-D position",
                "SOFA actual terminal unit tangent",
            ],
            "intermediate_sofa_disks_used_by_optimizer": False,
            "intermediate_sofa_disks_used_for_scoring_only": True,
            "observation_noise": "none (exact SOFA terminal pose)",
            "evaluation_device": str(transformer.device),
            "transformer_checkpoint": str(args.transformer.resolve()),
            "mlp_checkpoint": str(args.mlp.resolve()),
            "neural_state": "post-token-projection H0 [sample,11,192]",
            "neural_config_fixed_before_sofa_evaluation": asdict(neural_config),
            "sofa_shapes_used_for_hyperparameter_selection": False,
        },
        "methods": methods,
    }
    output_json = args.output_dir / "metrics.json"
    output_arrays = args.output_dir / "arrays.npz"
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    arrays = {
        "sample_ids": sample_ids,
        "pulls_m": pulls,
        "angles_deg": angles,
        "truth_cm": truth,
        "measured_terminal_direction": directions,
        "transformer_prior_cm": transformer_result["prior_shape_cm"],
        "transformer_estimated_cm": transformer_result["estimated_shape_cm"],
        "transformer_estimated_direction": transformer_result[
            "estimated_direction"
        ],
        "mlp_prior_cm": mlp_result["prior_shape_cm"],
        "mlp_estimated_cm": mlp_result["estimated_shape_cm"],
        "mlp_estimated_direction": mlp_result["estimated_direction"],
    }
    if physics_result is not None:
        arrays.update(
            {
                "physics_prior_cm": physics_result["prior_shape_cm"],
                "physics_estimated_cm": physics_result["estimated_shape_cm"],
                "physics_estimated_direction": physics_result[
                    "estimated_direction"
                ],
            }
        )
    np.savez_compressed(output_arrays, **arrays)

    for name, metrics in methods.items():
        prior = metrics["prior_shape"]["all_disks_error_mm"]
        estimated = metrics["estimated_shape"]["all_disks_error_mm"]
        direction = metrics["estimated_orientation_error_deg"]
        print(
            f"{name}: prior mean/P90={prior['mean']:.3f}/{prior['p90']:.3f} mm; "
            f"estimated mean/P90/max={estimated['mean']:.3f}/"
            f"{estimated['p90']:.3f}/{estimated['max']:.3f} mm; "
            f"direction mean/P90={direction['mean']:.3f}/{direction['p90']:.3f} deg",
            flush=True,
        )
    print(f"Saved {output_json}")
    print(f"Saved {output_arrays}")


if __name__ == "__main__":
    main()
