#!/usr/bin/env python3
"""Evaluate state estimation on D2/D3 mismatched MuJoCo truth.

The nominal tendon pull and ten routing-disk angles are supplied unchanged to
all three estimators.  The complete ground-truth shape comes from the
mismatched MuJoCo virtual robot.  Only its terminal position and direction are
observed, after adding paired bounded sensor noise.  Intermediate disk centers
remain hidden from the optimizer and are used only for scoring.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy.io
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
from estimate_state_from_tip_pose import EstimatorConfig, resolve_device
from evaluate_chain_rule_physical_state_inversion import (
    DEFAULT_LEGACY_MODEL_ROOT,
    DEFAULT_MATLAB,
    DEFAULT_MATLAB_DIR,
    InversionConfig,
    generate_chain_rule_priors,
    invert_physical_state,
)
from evaluate_parameter_matched_mlp import MLPStateEstimator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MISMATCH_ARRAYS = (
    PROJECT_ROOT
    / "reports/mujoco_mismatch_d1_d4_50/mujoco_mismatch_d1_d4_50.npz"
)
DEFAULT_TRANSFORMER = PROJECT_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_MLP = PROJECT_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/mujoco_mismatch_d2_d3_state_estimation"


NOISE_LEVELS = {
    "N0": {"position_max_mm": 0.0, "direction_max_deg": 0.0},
    "N1": {"position_max_mm": 1.0, "direction_max_deg": 1.0},
    "N2": {"position_max_mm": 2.0, "direction_max_deg": 2.0},
}


def fixed_neural_config(name: str):
    return next(config for config in CONFIGS if config.name == name)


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


def angular_error_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    dot = np.sum(first * second, axis=-1)
    return np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))


def normalized_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def make_noise_template(count: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    position_direction = normalized_rows(rng.normal(size=(count, 3)))
    # Radius U^(1/3) makes the displacement uniform inside a 3-D ball.
    position_radius_fraction = rng.random(count) ** (1.0 / 3.0)
    direction_reference = rng.normal(size=(count, 3))
    signed_angle_fraction = rng.uniform(-1.0, 1.0, size=count)
    return {
        "position_direction": position_direction,
        "position_radius_fraction": position_radius_fraction,
        "direction_reference": direction_reference,
        "signed_angle_fraction": signed_angle_fraction,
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
        projected = fallback - np.sum(
            fallback * direction[bad], axis=1, keepdims=True
        ) * direction[bad]
        tangent[bad] = projected
    tangent = normalized_rows(tangent)
    signed_angle_deg = template["signed_angle_fraction"] * direction_max_deg
    angle_rad = np.deg2rad(signed_angle_deg)
    measured_direction = (
        np.cos(angle_rad)[:, None] * direction
        + np.sin(angle_rad)[:, None] * tangent
    )
    measured_direction = normalized_rows(measured_direction)
    return measured_tip_cm, measured_direction, position_noise_mm, np.abs(signed_angle_deg)


def estimator_metrics(
    result: dict,
    truth_cm: np.ndarray,
    actual_direction: np.ndarray,
    measured_tip_cm: np.ndarray,
    measured_direction: np.ndarray,
    *,
    extra_runtime: float = 0.0,
) -> dict:
    prior_shape = np.asarray(result["prior_shape_cm"], dtype=np.float64)
    prior_direction = np.asarray(result["prior_direction"], dtype=np.float64)
    estimate = np.asarray(result["estimated_shape_cm"], dtype=np.float64)
    estimated_direction = np.asarray(result["estimated_direction"], dtype=np.float64)
    return {
        "prior": {
            "shape": shape_metrics(prior_shape, truth_cm),
            "terminal_position_error_to_actual_mm": distribution(
                10.0 * np.linalg.norm(prior_shape[:, -1] - truth_cm[:, -1], axis=1)
            ),
            "terminal_direction_error_to_actual_deg": distribution(
                angular_error_deg(prior_direction, actual_direction)
            ),
        },
        "estimated": {
            "shape": shape_metrics(estimate, truth_cm),
            "terminal_position_error_to_actual_mm": distribution(
                10.0 * np.linalg.norm(estimate[:, -1] - truth_cm[:, -1], axis=1)
            ),
            "terminal_direction_error_to_actual_deg": distribution(
                angular_error_deg(estimated_direction, actual_direction)
            ),
            "terminal_position_residual_to_noisy_observation_mm": distribution(
                10.0 * np.linalg.norm(estimate[:, -1] - measured_tip_cm, axis=1)
            ),
            "terminal_direction_residual_to_noisy_observation_deg": distribution(
                angular_error_deg(estimated_direction, measured_direction)
            ),
        },
        "gradient_runtime_seconds": float(result["runtime_seconds"]),
        "extra_nominal_prior_runtime_seconds": float(extra_runtime),
        "total_runtime_seconds": float(result["runtime_seconds"] + extra_runtime),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mismatch-arrays", type=Path, default=DEFAULT_MISMATCH_ARRAYS)
    parser.add_argument("--transformer", type=Path, default=DEFAULT_TRANSFORMER)
    parser.add_argument("--mlp", type=Path, default=DEFAULT_MLP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--noise-seed", type=int, default=20261005)
    parser.add_argument(
        "--levels", nargs="+", choices=("D2", "D3"), default=("D2", "D3")
    )
    parser.add_argument(
        "--noise-levels", nargs="+", choices=tuple(NOISE_LEVELS), default=("N1", "N2")
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--regenerate-priors", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.mismatch_arrays)
    count = len(data["pulls_m"])
    if args.limit is not None:
        count = min(count, int(args.limit))
    pulls = np.asarray(data["pulls_m"][:count], dtype=np.float64)
    angles = np.asarray(data["angles_deg"][:count], dtype=np.float64)
    sample_ids = np.asarray(data["sample_ids"][:count])
    level_names = [str(name) for name in data["level_names"]]
    level_indices = {name: level_names.index(name) for name in args.levels}
    selected_noise_levels = {name: NOISE_LEVELS[name] for name in args.noise_levels}

    device = resolve_device(args.device)
    print(f"Device: {device}", flush=True)
    transformer_estimator = LegacyTipPoseGradientStateEstimator(
        args.transformer,
        device=str(device),
        config=EstimatorConfig(steps=1),
    )
    transformer = LegacyHiddenAdapter(transformer_estimator, latent_depth=0)
    mlp = MLPStateEstimator(args.mlp, str(device))
    neural_config = fixed_neural_config("offset_0p20")
    physics_config = InversionConfig(
        name="state_offset_20_per_m",
        max_state_offset_per_m=20.0,
        steps=500,
        learning_rate=0.05,
    )

    commands_mat = args.output_dir / f"nominal_commands_{count}.mat"
    priors_mat = args.output_dir / f"nominal_chain_rule_priors_{count}.mat"
    if args.regenerate_priors or not priors_mat.exists():
        print(f"Generating nominal physical priors for {count} commands ...", flush=True)
        generate_chain_rule_priors(
            pulls,
            angles,
            commands_mat=commands_mat,
            priors_mat=priors_mat,
            matlab_executable=DEFAULT_MATLAB,
            matlab_dir=DEFAULT_MATLAB_DIR,
            legacy_model_root=DEFAULT_LEGACY_MODEL_ROOT,
        )
    priors = scipy.io.loadmat(priors_mat, squeeze_me=False)
    prior_state = np.asarray(priors["curvatures"], dtype=np.float64)
    exitflags = np.asarray(priors["exitflags"]).reshape(-1)
    if prior_state.shape != (count, 10, 3):
        raise ValueError(f"Unexpected physical prior shape: {prior_state.shape}")
    if np.any(exitflags <= 0):
        raise RuntimeError(
            f"MATLAB prior failed at indices {np.flatnonzero(exitflags <= 0).tolist()}"
        )
    prior_runtime_total = float(np.sum(np.asarray(priors["solve_times_s"])))
    prior_runtime_per_batch = prior_runtime_total

    noise_template = make_noise_template(count, args.noise_seed)
    report: dict = {
        "protocol": {
            "truth": f"{'/'.join(args.levels)} mismatched MuJoCo complete shapes",
            "model_actuation_input": "unchanged nominal tendon pull and disk rotations",
            "optimizer_observation": (
                "mismatched-MuJoCo actual terminal position and direction after bounded noise"
            ),
            "scoring_reference": "noise-free mismatched-MuJoCo actual complete shape",
            "intermediate_disks_visible_to_optimizer": False,
            "num_cases_per_combination": int(count),
            "paired_cases_and_noise_across_methods": True,
            "paired_noise_across_selected_mismatch_levels": True,
            "noise_seed": int(args.noise_seed),
            "noise_distribution": {
                "position": "uniform inside a 3-D ball with the listed maximum radius",
                "direction": "uniform signed angular perturbation within the listed bound",
            },
            "transformer_checkpoint": str(args.transformer.resolve()),
            "mlp_checkpoint": str(args.mlp.resolve()),
            "neural_config_fixed_without_retuning": asdict(neural_config),
            "physics_config_fixed_without_retuning": asdict(physics_config),
            "nominal_physical_prior_runtime_seconds": prior_runtime_total,
        },
        "conditions": {},
    }
    saved_arrays: dict[str, np.ndarray] = {
        "sample_ids": sample_ids,
        "pulls_m": pulls,
        "angles_deg": angles,
    }
    full_start = time.perf_counter()

    for level_name, level_index in level_indices.items():
        truth_with_base = np.asarray(
            data["actual_positions_cm"][level_index, :count], dtype=np.float64
        )
        truth = truth_with_base[:, 1:]
        actual_direction = np.asarray(
            data["actual_terminal_directions"][level_index, :count], dtype=np.float64
        )
        saved_arrays[f"{level_name}_truth_cm"] = truth
        saved_arrays[f"{level_name}_actual_direction"] = actual_direction

        for noise_name, noise_cfg in selected_noise_levels.items():
            condition = f"{level_name}_{noise_name}"
            measured_tip, measured_direction, position_noise_mm, angle_noise_deg = (
                noisy_terminal_observation(
                    truth[:, -1],
                    actual_direction,
                    noise_template,
                    **noise_cfg,
                )
            )
            source_validation = {
                "measured_tip_minus_actual_tip_max_abs_mm": float(
                    10.0 * np.max(np.abs(measured_tip - truth[:, -1]))
                ),
                "measured_direction_minus_actual_direction_max_abs": float(
                    np.max(np.abs(measured_direction - actual_direction))
                ),
            }
            if noise_name == "N0":
                if source_validation["measured_tip_minus_actual_tip_max_abs_mm"] > 1e-10:
                    raise AssertionError("N0 terminal position is not the D-level actual tip")
                if source_validation[
                    "measured_direction_minus_actual_direction_max_abs"
                ] > 1e-10:
                    raise AssertionError("N0 terminal direction is not the D-level actual direction")
            print(
                f"[{condition}] position <= {noise_cfg['position_max_mm']:.0f} mm, "
                f"direction <= {noise_cfg['direction_max_deg']:.0f} deg",
                flush=True,
            )
            condition_report: dict = {
                "noise": {
                    **noise_cfg,
                    "realized_position_magnitude_mm": distribution(
                        np.linalg.norm(position_noise_mm, axis=1)
                    ),
                    "realized_direction_angle_deg": distribution(angle_noise_deg),
                },
                "actual_terminal_source_validation": source_validation,
                "methods": {},
            }
            saved_arrays[f"{condition}_measured_tip_cm"] = measured_tip
            saved_arrays[f"{condition}_measured_direction"] = measured_direction

            neural_methods = (
                ("1003 Transformer", transformer),
                ("Parameter-matched MLP", mlp),
            )
            for method_name, adapter in neural_methods:
                print(f"  Optimizing {method_name} ...", flush=True)
                result = invert_hidden(
                    adapter,
                    pulls,
                    angles,
                    measured_tip,
                    measured_direction,
                    neural_config,
                )
                metrics = estimator_metrics(
                    result,
                    truth,
                    actual_direction,
                    measured_tip,
                    measured_direction,
                )
                condition_report["methods"][method_name] = metrics
                key = "transformer" if method_name.startswith("1003") else "mlp"
                saved_arrays[f"{condition}_{key}_estimated_cm"] = np.asarray(
                    result["estimated_shape_cm"]
                )
                saved_arrays[f"{condition}_{key}_estimated_direction"] = np.asarray(
                    result["estimated_direction"]
                )
                shape = metrics["estimated"]["shape"]["all_disks_error_mm"]
                tip = metrics["estimated"]["terminal_position_error_to_actual_mm"]
                ori = metrics["estimated"]["terminal_direction_error_to_actual_deg"]
                print(
                    f"    shape mean/P90={shape['mean']:.3f}/{shape['p90']:.3f} mm; "
                    f"true tip={tip['mean']:.3f} mm; true direction={ori['mean']:.3f} deg",
                    flush=True,
                )

            print("  Optimizing nominal physical model state ...", flush=True)
            physics_result = invert_physical_state(
                prior_state,
                measured_tip,
                measured_direction,
                physics_config,
                device=device,
            )
            physics_metrics = estimator_metrics(
                physics_result,
                truth,
                actual_direction,
                measured_tip,
                measured_direction,
                extra_runtime=prior_runtime_per_batch,
            )
            condition_report["methods"]["Physics Model"] = physics_metrics
            saved_arrays[f"{condition}_physics_estimated_cm"] = np.asarray(
                physics_result["estimated_shape_cm"]
            )
            saved_arrays[f"{condition}_physics_estimated_direction"] = np.asarray(
                physics_result["estimated_direction"]
            )
            shape = physics_metrics["estimated"]["shape"]["all_disks_error_mm"]
            tip = physics_metrics["estimated"]["terminal_position_error_to_actual_mm"]
            ori = physics_metrics["estimated"]["terminal_direction_error_to_actual_deg"]
            print(
                f"    shape mean/P90={shape['mean']:.3f}/{shape['p90']:.3f} mm; "
                f"true tip={tip['mean']:.3f} mm; true direction={ori['mean']:.3f} deg",
                flush=True,
            )
            report["conditions"][condition] = condition_report

    report["runtime_seconds"] = float(time.perf_counter() - full_start)
    arrays_path = args.output_dir / "state_estimation_arrays.npz"
    report_path = args.output_dir / "state_estimation_report.json"
    np.savez_compressed(arrays_path, **saved_arrays)
    report["files"] = {"arrays": str(arrays_path.resolve())}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {arrays_path}", flush=True)
    print(f"Saved {report_path}", flush=True)
    print(f"Optimization runtime: {report['runtime_seconds']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
