#!/usr/bin/env python3
"""Evaluate the three frozen state estimators on independent SoRoSim truth."""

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
    evaluate_neural,
    per_case_metrics,
    summarize_prediction,
)
from evaluate_parameter_matched_mlp import MLPStateEstimator  # noqa: E402


DEFAULT_DATASET = PROJECT_ROOT / "results/sorosim_benchmark_48.mat"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results/three_estimator_evaluation"
DEFAULT_TRANSFORMER = RELEASE_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_MLP = (
    RELEASE_ROOT
    / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
)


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
    parser.add_argument("--regenerate-priors", action="store_true")
    return parser.parse_args()


def load_sorosim_dataset(path: Path) -> dict[str, np.ndarray]:
    raw = scipy.io.loadmat(path, squeeze_me=True)
    pulls = np.asarray(raw["pulls_m"], dtype=np.float64).reshape(-1, 1)
    angles = np.asarray(raw["angles_deg"], dtype=np.float64)
    full_truth_cm = np.asarray(raw["positions_m"], dtype=np.float64) * 100.0
    directions = np.asarray(raw["directions"], dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    n_samples = len(pulls)
    if angles.shape != (n_samples, 10):
        raise ValueError(f"unexpected angle shape {angles.shape}")
    if full_truth_cm.shape != (n_samples, 11, 3):
        raise ValueError(f"unexpected truth shape {full_truth_cm.shape}")
    if directions.shape != (n_samples, 3):
        raise ValueError(f"unexpected direction shape {directions.shape}")

    exitflags = np.asarray(raw["equilibrium_exitflags"]).reshape(-1)
    length_residual = np.asarray(raw["length_residuals_m"]).reshape(-1)
    equilibrium_residual = np.asarray(raw["equilibrium_residual_norms"]).reshape(-1)
    valid = (
        (exitflags > 0)
        & (np.abs(length_residual) < 1.0e-5)
        & (equilibrium_residual < 1.0e-6)
    )
    if not np.all(valid):
        raise RuntimeError(
            f"invalid SoRoSim rows: {np.flatnonzero(~valid).tolist()}"
        )
    return {
        "pulls_m": pulls,
        "angles_deg": angles,
        "full_truth_cm": full_truth_cm,
        "truth_cm": full_truth_cm[:, 1:],
        "directions": directions,
        "tip_forces_robot_n": np.asarray(
            raw["tip_forces_robot_n"], dtype=np.float64
        ),
        "tensions_n": np.asarray(raw["tensions_n"], dtype=np.float64).reshape(-1),
        "length_residuals_m": length_residual,
        "equilibrium_residual_norms": equilibrium_residual,
        "angle_scale_applied": np.asarray(
            raw["angle_scale_applied"], dtype=np.float64
        ).reshape(-1),
        "runtime_s": np.asarray(raw["runtime_s"], dtype=np.float64).reshape(-1),
        "family_labels": np.asarray(raw["family_labels"]).astype(str).reshape(-1),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_sorosim_dataset(args.dataset)
    pulls = data["pulls_m"]
    angles = data["angles_deg"]
    truth = data["truth_cm"]
    direction = data["directions"]
    names = [f"sorosim_{index:03d}" for index in range(1, len(pulls) + 1)]

    transformer = LegacyTipPoseGradientStateEstimator(
        args.transformer,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    transformer_adapter = LegacyHiddenAdapter(transformer, latent_depth=0)
    mlp = MLPStateEstimator(args.mlp, str(transformer.device))
    neural_config = next(config for config in CONFIGS if config.name == "offset_0p20")

    transformer_report, transformer_result = evaluate_neural(
        transformer_adapter, pulls, angles, truth, direction, neural_config
    )
    mlp_report, mlp_result = evaluate_neural(
        mlp, pulls, angles, truth, direction, neural_config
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
    prior_direction = np.asarray(priors["directions"], dtype=np.float64)
    exitflags = np.asarray(priors["exitflags"], dtype=np.int64).reshape(-1)
    if prior_state.shape != (len(pulls), 10, 3):
        raise ValueError(f"unexpected physical prior state shape {prior_state.shape}")
    if np.any(exitflags <= 0):
        raise RuntimeError(
            f"chain-rule prior failed for rows "
            f"{np.flatnonzero(exitflags <= 0).tolist()}"
        )

    with torch.no_grad():
        check_shape, check_direction = chain_rule_kinematics(
            torch.as_tensor(
                prior_state, dtype=torch.float64, device=transformer.device
            )
        )
    physical_config = InversionConfig(
        name="state_offset_20_per_m",
        max_state_offset_per_m=20.0,
        steps=500,
        learning_rate=0.05,
    )
    physical_result = invert_physical_state(
        prior_state,
        truth[:, -1],
        direction,
        physical_config,
        device=transformer.device,
    )
    physical_report = {
        "config": asdict(physical_config),
        "prior": summarize_prediction(
            prior_shape, prior_direction, truth, direction
        ),
        "estimated": summarize_prediction(
            np.asarray(physical_result["estimated_shape_cm"]),
            np.asarray(physical_result["estimated_direction"]),
            truth,
            direction,
        ),
        "prior_runtime_seconds": float(np.sum(priors["solve_times_s"])),
        "gradient_runtime_seconds": float(physical_result["runtime_seconds"]),
        "gradient_runtime_ms_per_case": float(
            1000.0 * physical_result["runtime_seconds"] / len(pulls)
        ),
        "implementation_validation": {
            "max_matlab_vs_pytorch_position_difference_mm": float(
                np.max(np.abs(check_shape.cpu().numpy() - prior_shape)) * 10.0
            ),
            "max_matlab_vs_pytorch_direction_difference_deg": float(
                np.max(
                    np.rad2deg(
                        np.arccos(
                            np.clip(
                                np.sum(
                                    check_direction.cpu().numpy()
                                    * prior_direction,
                                    axis=1,
                                ),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )
            ),
        },
    }

    method_results = {
        "1003 Transformer": transformer_result,
        "Parameter-matched MLP": mlp_result,
        "Chain-rule Physics": physical_result,
    }
    method_reports = {
        "1003 Transformer": transformer_report,
        "Parameter-matched MLP": mlp_report,
        "Chain-rule Physics": physical_report,
    }
    for method_name, result in method_results.items():
        method_reports[method_name]["per_case"] = per_case_metrics(
            names,
            np.asarray(result["estimated_shape_cm"]),
            np.asarray(result["estimated_direction"]),
            truth,
            direction,
        )
        method_reports[method_name]["by_family"] = {}
        for family_name in np.unique(data["family_labels"]):
            mask = data["family_labels"] == family_name
            method_reports[method_name]["by_family"][family_name] = {
                "count": int(np.sum(mask)),
                "estimated": summarize_prediction(
                    np.asarray(result["estimated_shape_cm"])[mask],
                    np.asarray(result["estimated_direction"])[mask],
                    truth[mask],
                    direction[mask],
                ),
            }

    report = {
        "protocol": {
            "dataset": str(args.dataset.resolve()),
            "sample_count": len(pulls),
            "ground_truth": "independent SoRoSim GVS static equilibrium",
            "nominal_inputs": "tendon pull and ten guide-disk rotations",
            "state_estimation_observations": (
                "exact SoRoSim terminal position and exact terminal axial direction"
            ),
            "scoring_only": "ten downstream SoRoSim disk centers",
            "external_tip_force_given_to_estimators": False,
            "sorosim_data_used_for_training": False,
            "transformer_checkpoint": str(args.transformer.resolve()),
            "mlp_checkpoint": str(args.mlp.resolve()),
            "neural_config_fixed_from_prior_experiments": asdict(neural_config),
            "physical_config_fixed_from_prior_experiments": asdict(
                physical_config
            ),
            "robot_axis_definition": "+Z points downward along the hanging arm",
            "pull_range_mm": [
                float(pulls.min() * 1000.0),
                float(pulls.max() * 1000.0),
            ],
            "angle_range_deg": [float(angles.min()), float(angles.max())],
            "two_rows_required_angle_reduction_for_sorosim_convergence": int(
                np.sum(data["angle_scale_applied"] < 1.0)
            ),
            "families": {
                name: int(np.sum(data["family_labels"] == name))
                for name in np.unique(data["family_labels"])
            },
        },
        "sorosim_quality": {
            "max_tendon_length_residual_mm": float(
                np.max(np.abs(data["length_residuals_m"])) * 1000.0
            ),
            "max_static_equilibrium_residual": float(
                np.max(data["equilibrium_residual_norms"])
            ),
            "mean_generation_runtime_s_per_case": float(
                np.mean(data["runtime_s"])
            ),
            "tension_n": {
                "mean": float(np.mean(data["tensions_n"])),
                "min": float(np.min(data["tensions_n"])),
                "max": float(np.max(data["tensions_n"])),
            },
        },
        "methods": method_reports,
    }

    report_path = args.output_dir / "state_estimation_report.json"
    arrays_path = args.output_dir / "state_estimation_arrays.npz"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        arrays_path,
        case_names=np.asarray(names),
        pulls_m=pulls,
        angles_deg=angles,
        tip_forces_robot_n=data["tip_forces_robot_n"],
        family_labels=data["family_labels"],
        truth_cm=truth,
        truth_direction=direction,
        transformer_prior_cm=transformer_result["prior_shape_cm"],
        transformer_prior_direction=transformer_result["prior_direction"],
        transformer_estimated_cm=transformer_result["estimated_shape_cm"],
        transformer_estimated_direction=transformer_result[
            "estimated_direction"
        ],
        mlp_prior_cm=mlp_result["prior_shape_cm"],
        mlp_prior_direction=mlp_result["prior_direction"],
        mlp_estimated_cm=mlp_result["estimated_shape_cm"],
        mlp_estimated_direction=mlp_result["estimated_direction"],
        physics_prior_cm=prior_shape,
        physics_prior_direction=prior_direction,
        physics_estimated_cm=physical_result["estimated_shape_cm"],
        physics_estimated_direction=physical_result["estimated_direction"],
    )

    for method_name, method_report in method_reports.items():
        estimated = method_report["estimated"]
        all_disk = estimated["shape"]["all_disks_error_mm"]
        tip = estimated["tip_position_error_mm"]
        orientation = estimated["orientation_error_deg"]
        print(
            f"{method_name}: RMSE={estimated['coordinate_rmse_mm']:.3f} mm; "
            f"all-disk mean/P90/max={all_disk['mean']:.3f}/"
            f"{all_disk['p90']:.3f}/{all_disk['max']:.3f} mm; "
            f"tip mean={tip['mean']:.3f} mm; "
            f"orientation mean={orientation['mean']:.3f} deg",
            flush=True,
        )
    print(f"Saved {report_path}")
    print(f"Saved {arrays_path}")


if __name__ == "__main__":
    main()
