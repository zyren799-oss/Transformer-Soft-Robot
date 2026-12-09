#!/usr/bin/env python3
"""Evaluate fixed 1003, matched MLP, and chain-rule state estimation.

The input is the 22-case externally loaded physical dataset released on
2026-10-04.  All disk rotations are fixed to zero.  Each estimator receives
only the nominal tendon pull plus the measured terminal position and measured
terminal axial direction.  Intermediate backbone points are scoring-only.
"""

from __future__ import annotations

import argparse
import json
import re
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
from estimate_state_from_tip_pose import EstimatorConfig, angular_error_deg
from evaluate_chain_rule_physical_state_inversion import (
    DEFAULT_LEGACY_MODEL_ROOT,
    DEFAULT_MATLAB,
    DEFAULT_MATLAB_DIR,
    InversionConfig,
    chain_rule_kinematics,
    generate_chain_rule_priors,
    invert_physical_state,
)
from evaluate_parameter_matched_mlp import MLPStateEstimator
from train_0930d_encoder_decoder import distribution


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/physical/loaded_state_base_20261004"
DEFAULT_TRANSFORMER = PROJECT_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_MLP = (
    PROJECT_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/loaded_state_base_20261004"
# The released frame has zero-rotation bending in YZ, while the 1003/chain-rule
# convention has zero-rotation bending in XZ.  This proper rotation maps the
# released +Y bend direction to model +X while preserving +Z and handedness.
RELEASED_TO_MODEL_ROTATION = np.asarray(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--transformer", type=Path, default=DEFAULT_TRANSFORMER)
    parser.add_argument("--mlp", type=Path, default=DEFAULT_MLP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--matlab", type=Path, default=DEFAULT_MATLAB)
    parser.add_argument("--matlab-dir", type=Path, default=DEFAULT_MATLAB_DIR)
    parser.add_argument(
        "--legacy-model-root", type=Path, default=DEFAULT_LEGACY_MODEL_ROOT
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--regenerate-priors", action="store_true")
    parser.add_argument("--run-neural-offset-diagnostic", action="store_true")
    return parser.parse_args()


def load_dataset(root: Path) -> dict[str, object]:
    base_path = root / "base_coordinates_and_annotations.json"
    index_path = root / "measurement_details/dataset_index.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    groups = base["groups"]
    if len(groups) != len(index):
        raise ValueError("base JSON and dataset index have different row counts")

    pulls_m: list[float] = []
    truth_cm: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    record_ids: list[int] = []
    group_names: list[str] = []
    load_counts: list[int] = []
    force_discs: list[list[int]] = []
    force_weights_g: list[list[int]] = []
    splits: list[str] = []
    for row, (group, entry) in enumerate(zip(groups, index), start=1):
        if group["index"] != entry["export_index"]:
            raise ValueError(f"export index mismatch at row {row}")
        if group["source_index"] != entry["original_group"]:
            raise ValueError(f"source index mismatch at row {row}")
        group_name = str(entry["group"])
        pull_match = re.search(r"(?:^|/)lact(\d+)(?:-|$)", group_name)
        if pull_match is None:
            raise ValueError(f"cannot parse tendon pull from {group_name}")
        loads = [
            (int(weight), int(disc))
            for weight, disc in re.findall(r"weight(\d+)-disc(\d+)", group_name)
        ]
        points_mm = np.asarray(group["points_3d"], dtype=np.float64)
        direction = np.asarray(group["tipDirection"], dtype=np.float64)
        if points_mm.shape != (11, 3):
            raise ValueError(f"row {row} does not contain 11 backbone points")
        if not np.allclose(points_mm[0], 0.0, atol=1e-9):
            raise ValueError(f"row {row} base point is not zero")
        if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-8):
            raise ValueError(f"row {row} tip direction is not unit length")

        pulls_m.append(float(pull_match.group(1)) / 100.0)
        truth_cm.append(points_mm[1:] / 10.0)
        directions.append(direction)
        record_ids.append(int(group["source_index"]))
        group_names.append(group_name)
        load_counts.append(len(loads))
        force_weights_g.append([weight for weight, _ in loads])
        force_discs.append([disc for _, disc in loads])
        splits.append(group_name.split("/", 1)[0])

    truth_released = np.stack(truth_cm)
    directions_released = np.stack(directions)
    truth = truth_released @ RELEASED_TO_MODEL_ROTATION.T
    directions_model = directions_released @ RELEASED_TO_MODEL_ROTATION.T
    segment_lengths_mm = np.linalg.norm(
        np.diff(
            np.concatenate(
                [np.zeros((len(truth), 1, 3)), truth * 10.0], axis=1
            ),
            axis=1,
        ),
        axis=2,
    )
    return {
        "pulls_m": np.asarray(pulls_m, dtype=np.float64).reshape(-1, 1),
        "angles_deg": np.zeros((len(groups), 10), dtype=np.float64),
        "truth_cm": truth,
        "directions": directions_model,
        "truth_released_cm": truth_released,
        "directions_released": directions_released,
        "record_ids": np.asarray(record_ids, dtype=np.int64),
        "group_names": np.asarray(group_names),
        "load_counts": np.asarray(load_counts, dtype=np.int64),
        "force_discs": force_discs,
        "force_weights_g": force_weights_g,
        "splits": np.asarray(splits),
        "segment_lengths_mm": segment_lengths_mm,
        "source_files": {
            "base_coordinates_and_annotations": str(base_path.resolve()),
            "dataset_index": str(index_path.resolve()),
        },
    }


def orientation_distribution(prediction: np.ndarray, target: np.ndarray) -> dict:
    error = angular_error_deg(
        torch.as_tensor(prediction, dtype=torch.float64),
        torch.as_tensor(target, dtype=torch.float64),
    ).numpy()
    return distribution(error)


def endpoint_distribution(shape_cm: np.ndarray, truth_cm: np.ndarray) -> dict:
    error_mm = np.linalg.norm(shape_cm[:, -1] - truth_cm[:, -1], axis=1) * 10.0
    return distribution(error_mm)


def summarize_prediction(
    shape_cm: np.ndarray,
    direction: np.ndarray,
    truth_cm: np.ndarray,
    truth_direction: np.ndarray,
) -> dict:
    shape = shape_metrics(shape_cm, truth_cm)
    return {
        "coordinate_rmse_mm": float(
            np.sqrt(np.mean((shape_cm - truth_cm) ** 2)) * 10.0
        ),
        "shape": shape,
        "all_disk_p90_percent_of_270mm": float(
            100.0 * shape["all_disks_error_mm"]["p90"] / 270.0
        ),
        "tip_position_error_mm": endpoint_distribution(shape_cm, truth_cm),
        "orientation_error_deg": orientation_distribution(
            direction, truth_direction
        ),
    }


def evaluate_neural(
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
    report = {
        "config": asdict(config),
        "prior": summarize_prediction(
            np.asarray(result["prior_shape_cm"]),
            np.asarray(result["prior_direction"]),
            truth,
            direction,
        ),
        "estimated": summarize_prediction(
            np.asarray(result["estimated_shape_cm"]),
            np.asarray(result["estimated_direction"]),
            truth,
            direction,
        ),
        "gradient_runtime_seconds": float(result["runtime_seconds"]),
        "gradient_runtime_ms_per_case": float(
            1000.0 * result["runtime_seconds"] / len(pulls)
        ),
    }
    return report, result


def subset_metrics(
    estimated_shape: np.ndarray,
    truth: np.ndarray,
    estimated_direction: np.ndarray,
    direction: np.ndarray,
    mask: np.ndarray,
) -> dict:
    return {
        "count": int(np.sum(mask)),
        **summarize_prediction(
            estimated_shape[mask],
            estimated_direction[mask],
            truth[mask],
            direction[mask],
        ),
    }


def observed_terminal_residual_score(result: dict, config) -> float:
    """Score only observations available to the online estimator."""
    tip_mm = np.asarray(result["tip_position_error_mm"], dtype=np.float64)
    angle_deg = np.asarray(
        result["estimated_direction_error_deg"], dtype=np.float64
    )
    chord = 2.0 * np.sin(np.deg2rad(angle_deg) / 2.0)
    chord_sigma = max(
        2.0 * np.sin(np.deg2rad(config.tip_orientation_sigma_deg) / 2.0),
        1e-8,
    )
    # config.tip_position_sigma_cm=0.1 cm is 1 mm.
    position_sigma_mm = 10.0 * config.tip_position_sigma_cm
    residual = (tip_mm / position_sigma_mm) ** 2 + (chord / chord_sigma) ** 2
    return float(np.mean(residual))


def main() -> None:
    args = parse_args()
    data = load_dataset(args.data_root)
    pulls = np.asarray(data["pulls_m"])
    angles = np.asarray(data["angles_deg"])
    truth = np.asarray(data["truth_cm"])
    direction = np.asarray(data["directions"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    neural_config = next(c for c in CONFIGS if c.name == "offset_0p20")
    transformer = LegacyTipPoseGradientStateEstimator(
        args.transformer,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    transformer_adapter = LegacyHiddenAdapter(transformer, latent_depth=0)
    transformer_report, transformer_result = evaluate_neural(
        transformer_adapter,
        pulls,
        angles,
        truth,
        direction,
        neural_config,
    )

    mlp = MLPStateEstimator(args.mlp, str(transformer.device))
    mlp_report, mlp_result = evaluate_neural(
        mlp,
        pulls,
        angles,
        truth,
        direction,
        neural_config,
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
            f"chain-rule solve failed for rows {np.flatnonzero(exitflags <= 0).tolist()}"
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
    prior_seconds = float(np.sum(np.asarray(priors["solve_times_s"])))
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
        "prior_runtime_seconds": prior_seconds,
        "gradient_runtime_seconds": float(physical_result["runtime_seconds"]),
        "total_runtime_seconds": prior_seconds
        + float(physical_result["runtime_seconds"]),
        "runtime_ms_per_case": 1000.0
        * (prior_seconds + float(physical_result["runtime_seconds"]))
        / len(pulls),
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
        "Physics Model": physical_result,
    }
    method_reports = {
        "1003 Transformer": transformer_report,
        "Parameter-matched MLP": mlp_report,
        "Physics Model": physical_report,
    }
    neural_offset_diagnostic = None
    diagnostic_selected_results: dict[str, dict] = {}
    if args.run_neural_offset_diagnostic:
        neural_offset_diagnostic = {
            "warning": (
                "Exploratory robustness diagnostic. Candidate selection uses "
                "only observed terminal residuals, not intermediate points, "
                "but it was not preregistered for this loaded dataset."
            ),
            "methods": {},
        }
        adapters_and_fixed = {
            "1003 Transformer": (transformer_adapter, transformer_result),
            "Parameter-matched MLP": (mlp, mlp_result),
        }
        for method_name, (adapter, fixed_result) in adapters_and_fixed.items():
            candidates = []
            raw_candidates = []
            for config in CONFIGS:
                result = (
                    fixed_result
                    if config.name == neural_config.name
                    else invert_hidden(
                        adapter,
                        pulls,
                        angles,
                        truth[:, -1],
                        direction,
                        config,
                    )
                )
                raw_candidates.append(result)
                candidates.append(
                    {
                        "config": asdict(config),
                        "observed_terminal_residual_score": (
                            observed_terminal_residual_score(result, config)
                        ),
                        "estimated": summarize_prediction(
                            np.asarray(result["estimated_shape_cm"]),
                            np.asarray(result["estimated_direction"]),
                            truth,
                            direction,
                        ),
                        "gradient_runtime_seconds": float(
                            result["runtime_seconds"]
                        ),
                    }
                )
            selected_index = int(
                np.argmin(
                    [
                        candidate["observed_terminal_residual_score"]
                        for candidate in candidates
                    ]
                )
            )
            neural_offset_diagnostic["methods"][method_name] = {
                "selection_rule": "minimum mean observed terminal residual score",
                "selected_config": candidates[selected_index]["config"],
                "selected_result": candidates[selected_index],
                "candidates": candidates,
            }
            diagnostic_selected_results[method_name] = raw_candidates[
                selected_index
            ]
    subsets: dict[str, dict[str, dict]] = {}
    masks = {
        "pull_30_mm": pulls[:, 0] == 0.03,
        "pull_40_mm": pulls[:, 0] == 0.04,
        "single_external_force": np.asarray(data["load_counts"]) == 1,
        "two_external_forces": np.asarray(data["load_counts"]) == 2,
        "released_train_partition": np.asarray(data["splits"]) == "train",
        "released_validation_partition": np.asarray(data["splits"])
        == "validation",
    }
    for subset_name, mask in masks.items():
        subsets[subset_name] = {}
        for method_name, result in method_results.items():
            subsets[subset_name][method_name] = subset_metrics(
                np.asarray(result["estimated_shape_cm"]),
                truth,
                np.asarray(result["estimated_direction"]),
                direction,
                mask,
            )

    report = {
        "protocol": {
            "dataset": str(args.data_root.resolve()),
            "num_cases": int(len(pulls)),
            "coordinate_frame": "released robot base frame",
            "evaluation_coordinate_frame": "1003/chain-rule model frame",
            "released_to_model_rotation": RELEASED_TO_MODEL_ROTATION.tolist(),
            "coordinate_alignment_rationale": (
                "zero disk rotation bends in the released YZ plane and in the "
                "model XZ plane; released +Y is mapped to model +X"
            ),
            "position_source_unit": "mm",
            "model_position_unit": "cm",
            "tendon_pull_interpretation": "lact3/lact4 interpreted as 30/40 mm",
            "disk_rotations_deg": [0.0] * 10,
            "observations_used_by_optimizer": [
                "measured terminal 3-D position",
                "manually annotated terminal axial unit direction",
            ],
            "intermediate_backbone_points_used_by_optimizer": False,
            "intermediate_backbone_points_used_for_scoring_only": True,
            "transformer_checkpoint": str(args.transformer.resolve()),
            "mlp_checkpoint": str(args.mlp.resolve()),
            "neural_state": "post-token-projection H0 [sample,11,192]",
            "neural_config_fixed_from_prior_experiments": asdict(neural_config),
            "physical_config_fixed_from_prior_experiments": asdict(
                physical_config
            ),
            "configuration_selection_on_this_dataset": False,
            "training_on_this_dataset": False,
            "tip_direction_measurement": (
                "manual proximal-to-distal stereo line annotation; clustered "
                "unit-vector mean; not electromagnetic sensing"
            ),
        },
        "data_quality": {
            "record_ids": np.asarray(data["record_ids"]).tolist(),
            "pull_m_values": sorted(np.unique(pulls[:, 0]).tolist()),
            "all_disk_rotations_exactly_zero": bool(np.all(angles == 0.0)),
            "base_origin_max_abs_mm": 0.0,
            "tip_direction_norm_min": float(
                np.linalg.norm(direction, axis=1).min()
            ),
            "tip_direction_norm_max": float(
                np.linalg.norm(direction, axis=1).max()
            ),
            "segment_length_mm": distribution(
                np.asarray(data["segment_lengths_mm"]).reshape(-1)
            ),
            "source_files": data["source_files"],
        },
        "methods": method_reports,
        "neural_offset_diagnostic": neural_offset_diagnostic,
        "subsets": subsets,
        "per_case_metadata": [
            {
                "record_id": int(record_id),
                "group": str(group),
                "pull_mm": float(pull * 1000.0),
                "force_discs": discs,
                "force_weights_g": weights,
            }
            for record_id, group, pull, discs, weights in zip(
                data["record_ids"],
                data["group_names"],
                pulls[:, 0],
                data["force_discs"],
                data["force_weights_g"],
            )
        ],
    }

    output = args.output_dir / "state_estimation_report.json"
    arrays_output = args.output_dir / "state_estimation_arrays.npz"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    arrays = {
        "record_ids": data["record_ids"],
        "group_names": data["group_names"],
        "pulls_m": pulls,
        "angles_deg": angles,
        "truth_cm": truth,
        "measured_direction": direction,
        "truth_released_cm": data["truth_released_cm"],
        "measured_direction_released": data["directions_released"],
        "released_to_model_rotation": RELEASED_TO_MODEL_ROTATION,
        "transformer_prior_cm": transformer_result["prior_shape_cm"],
        "transformer_prior_direction": transformer_result["prior_direction"],
        "transformer_estimated_cm": transformer_result["estimated_shape_cm"],
        "transformer_estimated_direction": transformer_result[
            "estimated_direction"
        ],
        "mlp_prior_cm": mlp_result["prior_shape_cm"],
        "mlp_prior_direction": mlp_result["prior_direction"],
        "mlp_estimated_cm": mlp_result["estimated_shape_cm"],
        "mlp_estimated_direction": mlp_result["estimated_direction"],
        "physics_prior_cm": prior_shape,
        "physics_prior_direction": prior_direction,
        "physics_estimated_cm": physical_result["estimated_shape_cm"],
        "physics_estimated_direction": physical_result["estimated_direction"],
    }
    if diagnostic_selected_results:
        arrays.update(
            transformer_diagnostic_estimated_cm=diagnostic_selected_results[
                "1003 Transformer"
            ]["estimated_shape_cm"],
            transformer_diagnostic_estimated_direction=diagnostic_selected_results[
                "1003 Transformer"
            ]["estimated_direction"],
            mlp_diagnostic_estimated_cm=diagnostic_selected_results[
                "Parameter-matched MLP"
            ]["estimated_shape_cm"],
            mlp_diagnostic_estimated_direction=diagnostic_selected_results[
                "Parameter-matched MLP"
            ]["estimated_direction"],
        )
    np.savez_compressed(arrays_output, **arrays)
    for name, values in method_reports.items():
        prior = values["prior"]["shape"]["all_disks_error_mm"]
        estimated = values["estimated"]["shape"]["all_disks_error_mm"]
        orientation = values["estimated"]["orientation_error_deg"]
        print(
            f"{name}: prior mean/P90={prior['mean']:.3f}/{prior['p90']:.3f} mm; "
            f"estimated mean/P90/max={estimated['mean']:.3f}/"
            f"{estimated['p90']:.3f}/{estimated['max']:.3f} mm; "
            f"orientation mean/P90={orientation['mean']:.3f}/"
            f"{orientation['p90']:.3f} deg",
            flush=True,
        )
    print(f"Saved {output}", flush=True)
    print(f"Saved {arrays_output}", flush=True)


if __name__ == "__main__":
    main()
