#!/usr/bin/env python3
"""Evaluate three frozen state estimators on the 2026-10-05 loaded dataset.

The nine test cases are exactly the folders ending in ``-1005-10``.  The four
unloaded ``small-parallel-*-1005`` folders are kept only for coordinate and
terminal-direction checks and are never included in the reported test errors.

Each estimator receives the nominal tendon pull and nominal disk rotations,
the stereo-reconstructed terminal-disk position, and the electromagnetic
terminal-axis direction.  Intermediate stereo points are scoring-only.
"""

from __future__ import annotations

import argparse
import json
import re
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
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/physical/loaded_tip_em_20261005"
DEFAULT_TRANSFORMER = PROJECT_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_MLP = (
    PROJECT_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/loaded_tip_em_20261005"

# Camera reconstruction (millimetres) -> robot base frame.  This is a proper
# rotation.  It makes +Z point downward along the hanging straight arm and is
# consistent with EM X = -Robot Y, EM Y = Robot X, EM Z = Robot Z.
CAMERA_TO_ROBOT = np.asarray(
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
EM_TO_ROBOT = np.asarray(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

TEST_NAME = re.compile(
    r"^small-(?P<configuration>parallel|(?:\d+-[-+]?\d+)(?:-\d+-[-+]?\d+)*)"
    r"-(?P<pull_cm>\d+)-1005-10$"
)
CALIBRATION_NAME = re.compile(r"^small-parallel-(?P<pull_cm>\d+)-1005$")
POINT_LINE = re.compile(
    r"^\s*Point\s+(?P<index>\d+):\s*\[\s*"
    r"(?P<x>[-+]?\d+(?:\.\d+)?)\s*,\s*"
    r"(?P<y>[-+]?\d+(?:\.\d+)?)\s*,\s*"
    r"(?P<z>[-+]?\d+(?:\.\d+)?)\s*\]\s*$"
)
SENSOR_LINE = re.compile(
    r"^\s*1\s+"
    + r"\s+".join([r"([-+]?\d+(?:\.\d+)?)"] * 6)
    + r"\s*$"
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
    return parser.parse_args()


def extract_point_blocks(text: str) -> list[np.ndarray]:
    blocks: list[np.ndarray] = []
    current: list[list[float]] | None = None
    for line in text.splitlines():
        if line.startswith("[Reconstructed Points"):
            current = []
            continue
        if current is not None and line.startswith("["):
            if len(current) == 11:
                blocks.append(np.asarray(current, dtype=np.float64))
            current = None
        if current is None:
            continue
        match = POINT_LINE.match(line)
        if match is not None:
            current.append(
                [
                    float(match.group("x")),
                    float(match.group("y")),
                    float(match.group("z")),
                ]
            )
    if current is not None and len(current) == 11:
        blocks.append(np.asarray(current, dtype=np.float64))
    if not blocks:
        raise ValueError("no complete 11-point reconstruction block found")
    return blocks


def extract_sensor_rows(text: str) -> np.ndarray:
    rows: list[list[float]] = []
    for line in text.splitlines():
        match = SENSOR_LINE.match(line)
        if match is not None:
            rows.append([float(match.group(i)) for i in range(1, 7)])
    if not rows:
        raise ValueError("no electromagnetic X/Y/Z/Az/El/Roll rows found")
    return np.asarray(rows, dtype=np.float64)


def euler_zyx_matrix(azimuth_deg: float, elevation_deg: float, roll_deg: float) -> np.ndarray:
    """Polhemus Az/El/Roll as Rz(Az) @ Ry(El) @ Rx(Roll)."""
    azimuth, elevation, roll = np.deg2rad(
        [azimuth_deg, elevation_deg, roll_deg]
    )
    cz, sz = np.cos(azimuth), np.sin(azimuth)
    cy, sy = np.cos(elevation), np.sin(elevation)
    cx, sx = np.cos(roll), np.sin(roll)
    rz = np.asarray([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return rz @ ry @ rx


def electromagnetic_terminal_direction(sensor_median: np.ndarray) -> np.ndarray:
    # The terminal axial line is the sensor local +X axis.  The sensor is
    # mounted in the opposite axial direction, so the robot direction is its
    # negative.  Transform the resulting EM-global vector to the robot frame.
    rotation_em_sensor = euler_zyx_matrix(*sensor_median[3:6])
    direction = -(EM_TO_ROBOT @ rotation_em_sensor[:, 0])
    return direction / np.linalg.norm(direction)


def folder_angles(configuration: str, sign: float) -> np.ndarray:
    """Return model inputs for physical disks 2..11.

    Folder disk IDs are one-based physical IDs.  Disk 1 is the fixed base, so
    physical disk d maps to the ten-angle model input at index d-2.
    """
    angles = np.zeros(10, dtype=np.float64)
    if configuration == "parallel":
        return angles
    tokens = configuration.split("-")
    if len(tokens) % 2:
        raise ValueError(f"bad disk-angle specification {configuration!r}")
    for offset in range(0, len(tokens), 2):
        disk_id = int(tokens[offset])
        angle_deg = float(tokens[offset + 1])
        if not 2 <= disk_id <= 11:
            raise ValueError(f"physical disk ID {disk_id} is outside 2..11")
        angles[disk_id - 2] = sign * angle_deg
    return angles


def load_record(folder: Path, *, angle_sign: float) -> dict[str, object]:
    test_match = TEST_NAME.match(folder.name)
    calibration_match = CALIBRATION_NAME.match(folder.name)
    if test_match is None and calibration_match is None:
        raise ValueError(f"unrecognized folder name {folder.name!r}")
    is_test = test_match is not None
    configuration = (
        test_match.group("configuration") if is_test else "parallel"
    )
    pull_cm = int(
        test_match.group("pull_cm")
        if is_test
        else calibration_match.group("pull_cm")
    )

    log_path = folder / "reconstruction_log.txt"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    point_blocks = extract_point_blocks(text)
    camera_points_mm = np.median(np.stack(point_blocks), axis=0)
    relative_camera_mm = camera_points_mm - camera_points_mm[0]
    robot_points_cm = (relative_camera_mm @ CAMERA_TO_ROBOT.T) / 10.0

    sensor_rows = extract_sensor_rows(text)
    sensor_median = np.median(sensor_rows, axis=0)
    direction = electromagnetic_terminal_direction(sensor_median)
    terminal_chord = robot_points_cm[-1] - robot_points_cm[-2]
    terminal_chord /= np.linalg.norm(terminal_chord)
    agreement_deg = float(
        np.rad2deg(
            np.arccos(np.clip(np.dot(direction, terminal_chord), -1.0, 1.0))
        )
    )
    return {
        "name": folder.name,
        "is_test": is_test,
        "configuration": configuration,
        "pull_cm": pull_cm,
        "pull_m": pull_cm / 100.0,
        "angles_deg": folder_angles(configuration, angle_sign),
        "truth_cm": robot_points_cm[1:],
        "full_truth_cm": robot_points_cm,
        "direction": direction,
        "terminal_chord": terminal_chord,
        "direction_chord_agreement_deg": agreement_deg,
        "sensor_median": sensor_median,
        "sensor_samples": int(len(sensor_rows)),
        "shape_frames": int(len(point_blocks)),
        "source": str(log_path.resolve()),
    }


def load_dataset(root: Path, *, angle_sign: float) -> dict[str, object]:
    folders = sorted(path for path in root.iterdir() if path.is_dir())
    records = [load_record(folder, angle_sign=angle_sign) for folder in folders]
    test_records = [record for record in records if record["is_test"]]
    calibration_records = [record for record in records if not record["is_test"]]
    if len(records) != 13:
        raise ValueError(f"expected 13 recognized groups, found {len(records)}")
    if len(test_records) != 9:
        raise ValueError(f"expected 9 loaded test groups, found {len(test_records)}")
    if len(calibration_records) != 4:
        raise ValueError(
            f"expected 4 unloaded parallel calibration groups, found {len(calibration_records)}"
        )
    return {
        "records": records,
        "test_records": test_records,
        "calibration_records": calibration_records,
        "pulls_m": np.asarray(
            [[record["pull_m"]] for record in test_records], dtype=np.float64
        ),
        "angles_deg": np.stack(
            [record["angles_deg"] for record in test_records]
        ),
        "truth_cm": np.stack([record["truth_cm"] for record in test_records]),
        "directions": np.stack(
            [record["direction"] for record in test_records]
        ),
    }


def orientation_distribution(prediction: np.ndarray, target: np.ndarray) -> dict:
    error = angular_error_deg(
        torch.as_tensor(prediction, dtype=torch.float64),
        torch.as_tensor(target, dtype=torch.float64),
    ).numpy()
    return distribution(error)


def summarize_prediction(
    shape_cm: np.ndarray,
    direction: np.ndarray,
    truth_cm: np.ndarray,
    truth_direction: np.ndarray,
) -> dict:
    shape = shape_metrics(shape_cm, truth_cm)
    tip_error_mm = np.linalg.norm(shape_cm[:, -1] - truth_cm[:, -1], axis=1) * 10.0
    return {
        "coordinate_rmse_mm": float(
            np.sqrt(np.mean((shape_cm - truth_cm) ** 2)) * 10.0
        ),
        "shape": shape,
        "tip_position_error_mm": distribution(tip_error_mm),
        "orientation_error_deg": orientation_distribution(
            direction, truth_direction
        ),
    }


def per_case_metrics(
    names: list[str],
    shape_cm: np.ndarray,
    direction: np.ndarray,
    truth_cm: np.ndarray,
    truth_direction: np.ndarray,
) -> list[dict[str, object]]:
    disk_error_mm = np.linalg.norm(shape_cm - truth_cm, axis=2) * 10.0
    tip_error_mm = disk_error_mm[:, -1]
    orientation_error = angular_error_deg(
        torch.as_tensor(direction, dtype=torch.float64),
        torch.as_tensor(truth_direction, dtype=torch.float64),
    ).numpy()
    return [
        {
            "group": name,
            "all_disk_mean_error_mm": float(row.mean()),
            "all_disk_p90_error_mm": float(np.quantile(row, 0.90)),
            "all_disk_max_error_mm": float(row.max()),
            "tip_position_error_mm": float(tip),
            "orientation_error_deg": float(angle),
            "per_disk_error_mm": row.tolist(),
        }
        for name, row, tip, angle in zip(
            names, disk_error_mm, tip_error_mm, orientation_error
        )
    ]


def evaluate_neural(adapter, pulls, angles, truth, direction, config) -> tuple[dict, dict]:
    result = invert_hidden(
        adapter,
        pulls,
        angles,
        truth[:, -1],
        direction,
        config,
    )
    return (
        {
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
        },
        result,
    )


def neural_prior(estimator, pulls: np.ndarray, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pull_t = torch.as_tensor(pulls, dtype=torch.float32, device=estimator.device)
    angle_t = torch.as_tensor(angles, dtype=torch.float32, device=estimator.device)
    with torch.no_grad():
        if isinstance(estimator, LegacyTipPoseGradientStateEstimator):
            shape, direction = estimator.forward(pull_t, angle_t)
        else:
            hidden = estimator.initial_hidden(pull_t, angle_t)
            shape, direction = estimator.decode(hidden)
    return shape.cpu().numpy(), direction.cpu().numpy()


def sign_audit(
    root: Path,
    transformer,
    mlp,
) -> dict[str, object]:
    audit: dict[str, object] = {
        "rule": (
            "Compare +90 and -90 model encodings using only observed terminal "
            "position and EM terminal direction; intermediate disks are not used."
        ),
        "candidates": {},
    }
    for sign in (1.0, -1.0):
        data = load_dataset(root, angle_sign=sign)
        pulls = np.asarray(data["pulls_m"])
        angles = np.asarray(data["angles_deg"])
        truth = np.asarray(data["truth_cm"])
        direction = np.asarray(data["directions"])
        label = "folder_angle_same_sign" if sign > 0 else "folder_angle_negated"
        audit["candidates"][label] = {}
        for name, estimator in (
            ("1003 Transformer", transformer),
            ("Parameter-matched MLP", mlp),
        ):
            shape, predicted_direction = neural_prior(estimator, pulls, angles)
            tip_mm = np.linalg.norm(shape[:, -1] - truth[:, -1], axis=1) * 10.0
            angle_deg = angular_error_deg(
                torch.as_tensor(predicted_direction, dtype=torch.float64),
                torch.as_tensor(direction, dtype=torch.float64),
            ).numpy()
            audit["candidates"][label][name] = {
                "tip_position_error_mm": distribution(tip_mm),
                "orientation_error_deg": distribution(angle_deg),
            }
    audit["selected"] = "folder_angle_negated"
    audit["mapping"] = (
        "A folder rotation of +90 degrees is passed to all three model "
        "implementations as -90 degrees."
    )
    return audit


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    transformer = LegacyTipPoseGradientStateEstimator(
        args.transformer,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    transformer_adapter = LegacyHiddenAdapter(transformer, latent_depth=0)
    mlp = MLPStateEstimator(args.mlp, str(transformer.device))

    rotation_sign_audit = sign_audit(args.data_root, transformer, mlp)
    data = load_dataset(args.data_root, angle_sign=-1.0)
    test_records = list(data["test_records"])
    calibration_records = list(data["calibration_records"])
    pulls = np.asarray(data["pulls_m"])
    angles = np.asarray(data["angles_deg"])
    truth = np.asarray(data["truth_cm"])
    direction = np.asarray(data["directions"])
    names = [str(record["name"]) for record in test_records]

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
        "prior_runtime_seconds": float(
            np.sum(np.asarray(priors["solve_times_s"]))
        ),
        "gradient_runtime_seconds": float(physical_result["runtime_seconds"]),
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
    for method_name, result in method_results.items():
        method_reports[method_name]["per_case"] = per_case_metrics(
            names,
            np.asarray(result["estimated_shape_cm"]),
            np.asarray(result["estimated_direction"]),
            truth,
            direction,
        )

    all_agreement = np.asarray(
        [record["direction_chord_agreement_deg"] for record in data["records"]]
    )
    test_agreement = np.asarray(
        [record["direction_chord_agreement_deg"] for record in test_records]
    )
    calibration_agreement = np.asarray(
        [record["direction_chord_agreement_deg"] for record in calibration_records]
    )
    report = {
        "protocol": {
            "dataset": str(args.data_root.resolve()),
            "directory_count": 13,
            "test_count": 9,
            "test_selection": "folder name ends with -1005-10",
            "calibration_only_count": 4,
            "calibration_only_groups": [
                str(record["name"]) for record in calibration_records
            ],
            "unloaded_parallel_groups_in_test_metrics": False,
            "robot_axis_definition": "+Z points downward along the hanging arm",
            "camera_to_robot_rotation": CAMERA_TO_ROBOT.tolist(),
            "electromagnetic_to_robot_rotation": EM_TO_ROBOT.tolist(),
            "electromagnetic_orientation_fields": [
                "Azimuth",
                "Elevation",
                "Roll",
            ],
            "electromagnetic_euler_rule": "Rz(Azimuth) @ Ry(Elevation) @ Rx(Roll)",
            "terminal_axis_rule": (
                "negative sensor local X axis because the sensor is mounted reversed"
            ),
            "terminal_position_observation": (
                "stereo-reconstructed terminal disk center in the robot frame"
            ),
            "terminal_direction_observation": (
                "electromagnetic sensor axis transformed to the robot frame"
            ),
            "electromagnetic_position_columns_used": False,
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_scoring_only": True,
            "physical_disk_numbering": (
                "one-based; disk 1 is the fixed base; physical disk d maps to "
                "model angle input index d-2"
            ),
            "folder_angle_to_model_angle_sign": -1.0,
            "neural_config_fixed_from_prior_experiments": asdict(neural_config),
            "physical_config_fixed_from_prior_experiments": asdict(
                physical_config
            ),
            "transformer_checkpoint": str(args.transformer.resolve()),
            "mlp_checkpoint": str(args.mlp.resolve()),
            "training_on_this_dataset": False,
        },
        "coordinate_and_orientation_checks": {
            "rotation_sign_audit": rotation_sign_audit,
            "em_direction_vs_visual_terminal_chord_deg": {
                "all_13_groups": distribution(all_agreement),
                "nine_loaded_test_groups": distribution(test_agreement),
                "four_unloaded_parallel_groups": distribution(
                    calibration_agreement
                ),
            },
        },
        "test_groups": [
            {
                "name": str(record["name"]),
                "pull_cm": int(record["pull_cm"]),
                "folder_configuration": str(record["configuration"]),
                "model_angles_deg_disks_2_to_11": np.asarray(
                    record["angles_deg"]
                ).tolist(),
                "sensor_samples": int(record["sensor_samples"]),
                "shape_frames": int(record["shape_frames"]),
                "em_direction_vs_visual_terminal_chord_deg": float(
                    record["direction_chord_agreement_deg"]
                ),
            }
            for record in test_records
        ],
        "methods": method_reports,
    }

    report_path = args.output_dir / "state_estimation_report.json"
    arrays_path = args.output_dir / "state_estimation_arrays.npz"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        arrays_path,
        group_names=np.asarray(names),
        pulls_m=pulls,
        angles_deg=angles,
        truth_cm=truth,
        measured_direction=direction,
        camera_to_robot=CAMERA_TO_ROBOT,
        em_to_robot=EM_TO_ROBOT,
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

    print(f"Loaded directories: {len(data['records'])}")
    print(f"Loaded test groups: {len(test_records)}")
    print("Test groups:")
    for name in names:
        print(f"  {name}")
    for method_name, method_report in method_reports.items():
        estimated = method_report["estimated"]["shape"]["all_disks_error_mm"]
        tip = method_report["estimated"]["tip_position_error_mm"]
        orientation = method_report["estimated"]["orientation_error_deg"]
        print(
            f"{method_name}: all-disk mean/P90/max="
            f"{estimated['mean']:.3f}/{estimated['p90']:.3f}/"
            f"{estimated['max']:.3f} mm; tip mean={tip['mean']:.3f} mm; "
            f"orientation mean={orientation['mean']:.3f} deg",
            flush=True,
        )
    print(f"Saved {report_path}")
    print(f"Saved {arrays_path}")


if __name__ == "__main__":
    main()
