#!/usr/bin/env python3
"""Evaluate frozen estimators on paired unloaded SoRoSim observations.

N0 uses the exact SoRoSim terminal pose. N1/N2 add bounded observation noise
only to the terminal position and direction. All shape scores are measured
against the same noise-free SoRoSim disk-center ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy.io
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = PROJECT_ROOT.parent / "1003_model_release"
RELEASE_PYTHON = RELEASE_ROOT / "python"
sys.path.insert(0, str(RELEASE_PYTHON))

from compare_legacy_transformer_uiuc_gatech import (  # noqa: E402
    LegacyTipPoseGradientStateEstimator,
)
from compare_post_input_latent_inversion_uiuc_gatech import (  # noqa: E402
    CONFIGS,
    LegacyHiddenAdapter,
    invert_hidden,
)
from estimate_state_from_tip_pose import EstimatorConfig  # noqa: E402
from evaluate_chain_rule_physical_state_inversion import (  # noqa: E402
    DEFAULT_LEGACY_MODEL_ROOT,
    DEFAULT_MATLAB,
    DEFAULT_MATLAB_DIR,
    InversionConfig,
    chain_rule_kinematics,
    generate_chain_rule_priors,
    invert_physical_state,
)
from evaluate_loaded_tip_em_20261005 import (  # noqa: E402
    per_case_metrics,
    summarize_prediction,
)
from evaluate_parameter_matched_mlp import MLPStateEstimator  # noqa: E402

from evaluate_three_estimators import load_sorosim_dataset  # noqa: E402


DEFAULT_DATASET = PROJECT_ROOT / "results/no_load_250/sorosim_no_load_250.mat"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results/no_load_250/state_estimation"
DEFAULT_TRANSFORMER = RELEASE_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_MLP = (
    RELEASE_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
)
NOISE_LEVELS = {
    "N0": {"position_max_mm": 0.0, "direction_max_deg": 0.0},
    "N1": {"position_max_mm": 1.0, "direction_max_deg": 1.0},
    "N2": {"position_max_mm": 2.0, "direction_max_deg": 2.0},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--transformer", type=Path, default=DEFAULT_TRANSFORMER)
    parser.add_argument("--mlp", type=Path, default=DEFAULT_MLP)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--matlab", type=Path, default=DEFAULT_MATLAB)
    parser.add_argument("--matlab-dir", type=Path, default=DEFAULT_MATLAB_DIR)
    parser.add_argument(
        "--legacy-model-root", type=Path, default=DEFAULT_LEGACY_MODEL_ROOT
    )
    parser.add_argument("--noise-seed", type=int, default=20261005)
    parser.add_argument(
        "--noise-levels",
        nargs="+",
        choices=tuple(NOISE_LEVELS),
        default=("N0", "N1", "N2"),
    )
    parser.add_argument("--regenerate-priors", action="store_true")
    return parser.parse_args()


def distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "min": float(values.min()),
    }


def normalized_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def angular_error_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.rad2deg(
        np.arccos(np.clip(np.sum(first * second, axis=1), -1.0, 1.0))
    )


def make_noise_template(count: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "position_direction": normalized_rows(rng.normal(size=(count, 3))),
        "position_radius_fraction": rng.random(count) ** (1.0 / 3.0),
        "direction_reference": rng.normal(size=(count, 3)),
        "signed_angle_fraction": rng.uniform(-1.0, 1.0, size=count),
    }


def noisy_terminal_observation(
    actual_tip_cm: np.ndarray,
    actual_direction: np.ndarray,
    template: dict[str, np.ndarray],
    *,
    position_max_mm: float,
    direction_max_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    position_noise_mm = (
        template["position_direction"]
        * template["position_radius_fraction"][:, None]
        * position_max_mm
    )
    measured_tip_cm = actual_tip_cm + position_noise_mm / 10.0

    direction = normalized_rows(actual_direction)
    reference = template["direction_reference"]
    tangent = reference - np.sum(reference * direction, axis=1, keepdims=True) * direction
    tangent_norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    bad = tangent_norm[:, 0] < 1e-10
    if np.any(bad):
        fallback = np.zeros((int(bad.sum()), 3), dtype=np.float64)
        fallback[:, 0] = 1.0
        nearly_x = np.abs(direction[bad, 0]) > 0.9
        fallback[nearly_x] = np.asarray([0.0, 1.0, 0.0])
        tangent[bad] = fallback - np.sum(
            fallback * direction[bad], axis=1, keepdims=True
        ) * direction[bad]
    tangent = normalized_rows(tangent)
    signed_angle_deg = template["signed_angle_fraction"] * direction_max_deg
    angle_rad = np.deg2rad(signed_angle_deg)
    measured_direction = normalized_rows(
        np.cos(angle_rad)[:, None] * direction
        + np.sin(angle_rad)[:, None] * tangent
    )
    return (
        measured_tip_cm,
        measured_direction,
        position_noise_mm,
        np.abs(signed_angle_deg),
    )


def observation_residual(
    shape_cm: np.ndarray,
    direction: np.ndarray,
    measured_tip_cm: np.ndarray,
    measured_direction: np.ndarray,
) -> dict:
    return {
        "tip_position_mm": distribution(
            10.0 * np.linalg.norm(shape_cm[:, -1] - measured_tip_cm, axis=1)
        ),
        "direction_deg": distribution(
            angular_error_deg(normalized_rows(direction), measured_direction)
        ),
    }


def evaluate_neural_observed(
    adapter,
    pulls: np.ndarray,
    angles: np.ndarray,
    truth: np.ndarray,
    truth_direction: np.ndarray,
    measured_tip: np.ndarray,
    measured_direction: np.ndarray,
    config,
) -> tuple[dict, dict]:
    result = invert_hidden(
        adapter, pulls, angles, measured_tip, measured_direction, config
    )
    prior_shape = np.asarray(result["prior_shape_cm"])
    prior_direction = np.asarray(result["prior_direction"])
    estimated_shape = np.asarray(result["estimated_shape_cm"])
    estimated_direction = np.asarray(result["estimated_direction"])
    report = {
        "config": asdict(config),
        "prior": summarize_prediction(
            prior_shape, prior_direction, truth, truth_direction
        ),
        "estimated": summarize_prediction(
            estimated_shape, estimated_direction, truth, truth_direction
        ),
        "estimated_residual_to_observation": observation_residual(
            estimated_shape, estimated_direction, measured_tip, measured_direction
        ),
        "gradient_runtime_seconds": float(result["runtime_seconds"]),
        "gradient_runtime_ms_per_case": float(
            1000.0 * result["runtime_seconds"] / len(pulls)
        ),
    }
    return report, result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_sorosim_dataset(args.dataset)
    if not np.allclose(data["tip_forces_robot_n"], 0.0, atol=0.0):
        raise ValueError("This evaluator only accepts zero external terminal force.")

    pulls = data["pulls_m"]
    angles = data["angles_deg"]
    truth = data["truth_cm"]
    truth_direction = data["directions"]
    names = [f"sorosim_no_load_{i:03d}" for i in range(1, len(pulls) + 1)]

    transformer = LegacyTipPoseGradientStateEstimator(
        args.transformer, device=args.device, config=EstimatorConfig(steps=1)
    )
    transformer_adapter = LegacyHiddenAdapter(transformer, latent_depth=0)
    mlp = MLPStateEstimator(args.mlp, str(transformer.device))
    neural_config = next(config for config in CONFIGS if config.name == "offset_0p20")
    physical_config = InversionConfig(
        name="state_offset_20_per_m",
        max_state_offset_per_m=20.0,
        steps=500,
        learning_rate=0.05,
    )

    commands_mat = args.output_dir / "chain_rule_commands.mat"
    priors_mat = args.output_dir / "chain_rule_priors.mat"
    if args.regenerate_priors or not priors_mat.exists():
        generate_chain_rule_priors(
            pulls,
            angles,
            commands_mat=commands_mat,
            priors_mat=priors_mat,
            matlab_executable=args.matlab,
            matlab_dir=args.matlab_dir,
            legacy_model_root=args.legacy_model_root,
        )
    priors = scipy.io.loadmat(priors_mat, squeeze_me=False)
    prior_state = np.asarray(priors["curvatures"], dtype=np.float64)
    prior_shape = np.asarray(priors["positions_cm"], dtype=np.float64)
    prior_direction = normalized_rows(np.asarray(priors["directions"], dtype=np.float64))
    exitflags = np.asarray(priors["exitflags"], dtype=np.int64).reshape(-1)
    if prior_state.shape != (len(pulls), 10, 3):
        raise ValueError(f"unexpected physical prior state shape {prior_state.shape}")
    if np.any(exitflags <= 0):
        raise RuntimeError(
            f"chain-rule prior failed for rows {np.flatnonzero(exitflags <= 0).tolist()}"
        )
    with torch.no_grad():
        check_shape, check_direction = chain_rule_kinematics(
            torch.as_tensor(prior_state, dtype=torch.float64, device=transformer.device)
        )

    report = {
        "protocol": {
            "dataset": str(args.dataset.resolve()),
            "sample_count": len(pulls),
            "external_terminal_force_n": [0.0, 0.0, 0.0],
            "gravity_and_robot_self_weight_enabled": True,
            "ground_truth": "noise-free SoRoSim complete shape",
            "nominal_inputs": "tendon pull and ten guide-disk rotations",
            "observations": "SoRoSim terminal position and axial direction only",
            "intermediate_disks_visible_to_optimizer": False,
            "sorosim_data_used_for_training": False,
            "paired_cases_and_noise_across_methods": True,
            "paired_noise_across_noise_levels": True,
            "noise_seed": args.noise_seed,
            "noise_distribution": {
                "position": "uniform inside a 3-D ball with listed maximum radius",
                "direction": "uniform signed angular perturbation within listed bound",
            },
            "transformer_checkpoint": str(args.transformer.resolve()),
            "mlp_checkpoint": str(args.mlp.resolve()),
            "neural_config_fixed_without_retuning": asdict(neural_config),
            "physical_config_fixed_without_retuning": asdict(physical_config),
        },
        "sorosim_quality": {
            "max_tendon_length_residual_mm": float(
                np.max(np.abs(data["length_residuals_m"])) * 1000.0
            ),
            "max_static_equilibrium_residual": float(
                np.max(data["equilibrium_residual_norms"])
            ),
            "mean_generation_runtime_s_per_case": float(np.mean(data["runtime_s"])),
        },
        "physical_implementation_validation": {
            "max_matlab_vs_pytorch_position_difference_mm": float(
                np.max(np.abs(check_shape.cpu().numpy() - prior_shape)) * 10.0
            ),
            "max_matlab_vs_pytorch_direction_difference_deg": float(
                np.max(
                    angular_error_deg(
                        normalized_rows(check_direction.cpu().numpy()), prior_direction
                    )
                )
            ),
        },
        "conditions": {},
    }
    saved_arrays: dict[str, np.ndarray] = {
        "case_names": np.asarray(names),
        "pulls_m": pulls,
        "angles_deg": angles,
        "truth_cm": truth,
        "truth_direction": truth_direction,
        "physics_prior_cm": prior_shape,
        "physics_prior_direction": prior_direction,
    }

    noise_template = make_noise_template(len(pulls), args.noise_seed)
    report_path = args.output_dir / "state_estimation_report.json"
    arrays_path = args.output_dir / "state_estimation_arrays.npz"
    for noise_name in args.noise_levels:
        noise_cfg = NOISE_LEVELS[noise_name]
        measured_tip, measured_direction, position_noise_mm, angle_noise_deg = (
            noisy_terminal_observation(
                truth[:, -1], truth_direction, noise_template, **noise_cfg
            )
        )
        if noise_name == "N0":
            if not np.array_equal(measured_tip, truth[:, -1]):
                raise AssertionError("N0 terminal positions are not exact")
            if not np.allclose(measured_direction, truth_direction, atol=1e-14):
                raise AssertionError("N0 terminal directions are not exact")

        print(
            f"[{noise_name}] position <= {noise_cfg['position_max_mm']:.0f} mm; "
            f"direction <= {noise_cfg['direction_max_deg']:.0f} deg",
            flush=True,
        )
        transformer_report, transformer_result = evaluate_neural_observed(
            transformer_adapter,
            pulls,
            angles,
            truth,
            truth_direction,
            measured_tip,
            measured_direction,
            neural_config,
        )
        mlp_report, mlp_result = evaluate_neural_observed(
            mlp,
            pulls,
            angles,
            truth,
            truth_direction,
            measured_tip,
            measured_direction,
            neural_config,
        )
        physical_result = invert_physical_state(
            prior_state,
            measured_tip,
            measured_direction,
            physical_config,
            device=transformer.device,
        )
        physical_estimated_shape = np.asarray(physical_result["estimated_shape_cm"])
        physical_estimated_direction = np.asarray(physical_result["estimated_direction"])
        physical_report = {
            "config": asdict(physical_config),
            "prior": summarize_prediction(
                prior_shape, prior_direction, truth, truth_direction
            ),
            "estimated": summarize_prediction(
                physical_estimated_shape,
                physical_estimated_direction,
                truth,
                truth_direction,
            ),
            "estimated_residual_to_observation": observation_residual(
                physical_estimated_shape,
                physical_estimated_direction,
                measured_tip,
                measured_direction,
            ),
            "prior_runtime_seconds": float(np.sum(priors["solve_times_s"])),
            "gradient_runtime_seconds": float(physical_result["runtime_seconds"]),
            "gradient_runtime_ms_per_case": float(
                1000.0 * physical_result["runtime_seconds"] / len(pulls)
            ),
        }

        methods = {
            "1003 Transformer": (transformer_report, transformer_result),
            "Parameter-matched MLP": (mlp_report, mlp_result),
            "Chain-rule Physics": (physical_report, physical_result),
        }
        condition_report = {
            "noise": {
                **noise_cfg,
                "realized_position_magnitude_mm": distribution(
                    np.linalg.norm(position_noise_mm, axis=1)
                ),
                "realized_direction_angle_deg": distribution(angle_noise_deg),
            },
            "methods": {},
        }
        for method_name, (method_report, result) in methods.items():
            method_report["per_case"] = per_case_metrics(
                names,
                np.asarray(result["estimated_shape_cm"]),
                np.asarray(result["estimated_direction"]),
                truth,
                truth_direction,
            )
            condition_report["methods"][method_name] = method_report
            estimated = method_report["estimated"]
            disk = estimated["shape"]["all_disks_error_mm"]
            print(
                f"  {method_name}: RMSE={estimated['coordinate_rmse_mm']:.3f} mm; "
                f"all-disk mean/P90/max={disk['mean']:.3f}/"
                f"{disk['p90']:.3f}/{disk['max']:.3f} mm",
                flush=True,
            )

        report["conditions"][noise_name] = condition_report
        prefix = noise_name.lower()
        saved_arrays[f"{prefix}_measured_tip_cm"] = measured_tip
        saved_arrays[f"{prefix}_measured_direction"] = measured_direction
        saved_arrays[f"{prefix}_position_noise_mm"] = position_noise_mm
        saved_arrays[f"{prefix}_direction_noise_deg"] = angle_noise_deg
        saved_arrays[f"{prefix}_transformer_estimated_cm"] = transformer_result[
            "estimated_shape_cm"
        ]
        saved_arrays[f"{prefix}_transformer_estimated_direction"] = (
            transformer_result["estimated_direction"]
        )
        saved_arrays[f"{prefix}_mlp_estimated_cm"] = mlp_result[
            "estimated_shape_cm"
        ]
        saved_arrays[f"{prefix}_mlp_estimated_direction"] = mlp_result[
            "estimated_direction"
        ]
        saved_arrays[f"{prefix}_physics_estimated_cm"] = physical_result[
            "estimated_shape_cm"
        ]
        saved_arrays[f"{prefix}_physics_estimated_direction"] = physical_result[
            "estimated_direction"
        ]
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        np.savez_compressed(arrays_path, **saved_arrays)

    print(f"Saved {report_path}", flush=True)
    print(f"Saved {arrays_path}", flush=True)


if __name__ == "__main__":
    main()
