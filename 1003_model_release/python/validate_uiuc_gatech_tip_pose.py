#!/usr/bin/env python3
"""Validate the tip-pose gradient estimator on the UIUC-to-Gatech release.

The release stores MATLAB structs rather than CSV.  This script parses the
active Lact, points, and tipDirection fields without requiring MATLAB.  The
primary state-estimation subset excludes the 123_90 group because that group
rotates physical Disk1, while the trained model only accepts Disk2..Disk11.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from estimate_state_from_tip_pose import (
    DEFAULT_CHECKPOINT,
    EstimatorConfig,
    TipPoseGradientStateEstimator,
    angular_error_deg,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = (
    PROJECT_ROOT
    / "data/physical/uiuc_to_gatech_3/uiuc_to_gatech/"
    "share_with_gatech_20260927/expData_newfolder.m"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "uiuc_gatech_tip_pose_validation.json"


@dataclass(frozen=True)
class Record:
    matlab_index: int
    group: str
    pull_m: float
    points_cm: np.ndarray
    tip_direction: np.ndarray

    @property
    def has_direction(self) -> bool:
        return bool(np.isfinite(self.tip_direction).all())


def parse_matlab_release(path: Path) -> list[Record]:
    text = path.read_text(encoding="utf-8")
    records: list[Record] = []
    for index in range(1, 21):
        pull_match = re.search(
            rf"expData\({index}\)\.Lact\s*=\s*([0-9.]+);", text
        )
        points_match = re.search(
            rf"expData\({index}\)\.points\s*=\s*\[\s*(.*?)\s*\];",
            text,
            flags=re.DOTALL,
        )
        direction_match = re.search(
            rf"expData\({index}\)\.tipDirection\s*=\s*\[(.*?)\];", text
        )
        if pull_match is None or points_match is None or direction_match is None:
            raise ValueError(f"could not parse expData({index}) from {path}")
        points = np.asarray(
            [
                [float(value) for value in line.rstrip(";").split()]
                for line in points_match.group(1).splitlines()
                if line.strip()
            ],
            dtype=np.float32,
        )
        direction = np.asarray(
            [
                float(value) if value.lower() != "nan" else np.nan
                for value in direction_match.group(1).split()
            ],
            dtype=np.float32,
        )
        if points.shape != (11, 3):
            raise ValueError(f"expData({index}) points shape is {points.shape}, expected (11, 3)")
        if direction.shape != (3,):
            raise ValueError(f"expData({index}) tipDirection shape is {direction.shape}")
        if index <= 5:
            group = "123_90"
        elif index <= 10:
            group = "567_90"
        elif index <= 15:
            group = "91011_90"
        else:
            group = "parallel"
        records.append(
            Record(index, group, float(pull_match.group(1)), points, direction)
        )
    return records


def model_angles(record: Record) -> np.ndarray:
    """Map documented physical disk numbers onto model Disk2..Disk11 inputs."""
    angles = np.zeros(10, dtype=np.float32)
    if record.group == "123_90":
        # Physical Disk1 is outside the model input. Disk2 and Disk3 are representable.
        angles[0:2] = 90.0
    elif record.group == "567_90":
        angles[3:6] = 90.0
    elif record.group == "91011_90":
        angles[7:10] = 90.0
    return angles


def summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def shape_metrics(predicted_cm: np.ndarray, truth_cm: np.ndarray) -> dict:
    error_mm = np.linalg.vector_norm(predicted_cm - truth_cm, axis=2) * 10.0
    return {
        "all_disks_error_mm": summary(error_mm.reshape(-1)),
        "hidden_disks_1_to_9_error_mm": summary(error_mm[:, :9].reshape(-1)),
        "tip_error_mm": summary(error_mm[:, -1]),
        "per_disk_mean_error_mm": error_mm.mean(axis=0).tolist(),
        "per_case_all_disk_mean_error_mm": error_mm.mean(axis=1).tolist(),
    }


def direction_chord_gap(records: list[Record]) -> np.ndarray:
    gaps = []
    for record in records:
        chord = record.points_cm[-1] - record.points_cm[-2]
        chord /= np.linalg.norm(chord)
        dot = float(np.clip(chord @ record.tip_direction, -1.0, 1.0))
        gaps.append(np.degrees(np.arccos(dot)))
    return np.asarray(gaps)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = parse_matlab_release(args.dataset)
    direction_records = [record for record in records if record.has_direction]
    primary_records = [
        record
        for record in direction_records
        if record.group in {"567_90", "91011_90"}
    ]
    position_compatible_records = [
        record for record in records if record.group != "123_90"
    ]
    if len(records) != 20 or len(direction_records) != 12 or len(primary_records) != 8:
        raise ValueError(
            "unexpected release contents: "
            f"records={len(records)}, directions={len(direction_records)}, "
            f"primary={len(primary_records)}"
        )

    config = EstimatorConfig(steps=args.steps)
    estimator = TipPoseGradientStateEstimator(
        args.checkpoint, device=args.device, config=config
    )

    def arrays(selected: list[Record]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pulls = np.asarray([[record.pull_m] for record in selected], dtype=np.float32)
        angles = np.stack([model_angles(record) for record in selected])
        truth = np.stack([record.points_cm[1:] for record in selected])
        return pulls, angles, truth

    all_pulls, all_angles, all_truth = arrays(position_compatible_records)
    with torch.no_grad():
        all_prior, _ = estimator.forward(
            torch.as_tensor(all_pulls, device=estimator.device),
            torch.as_tensor(all_angles, device=estimator.device),
        )

    pulls, angles, truth = arrays(primary_records)
    measured_direction = np.stack(
        [record.tip_direction for record in primary_records]
    )
    with torch.no_grad():
        prior, prior_direction = estimator.forward(
            torch.as_tensor(pulls, device=estimator.device),
            torch.as_tensor(angles, device=estimator.device),
        )
    estimated = estimator.estimate_batch(
        pulls, angles, truth[:, -1], measured_direction
    )
    prior_np = prior.cpu().numpy()
    estimated_np = estimated["shape_cm"].cpu().numpy()
    prior_direction_error = angular_error_deg(
        prior_direction,
        torch.as_tensor(measured_direction, device=estimator.device),
    ).cpu().numpy()
    estimated_direction_error = (
        estimated["tip_orientation_error_deg"].cpu().numpy()
    )
    prior_case_error = np.linalg.vector_norm(prior_np - truth, axis=2) * 10.0
    estimated_case_error = np.linalg.vector_norm(estimated_np - truth, axis=2) * 10.0
    direction_gap = direction_chord_gap(direction_records)

    per_case = []
    estimated_pulls = estimated["estimated_pull_m"].cpu().numpy()[:, 0]
    pull_corrections = estimated["pull_correction_m"].cpu().numpy()[:, 0] * 1000.0
    angle_corrections = estimated["angle_corrections_deg"].cpu().numpy()
    for row, record in enumerate(primary_records):
        per_case.append(
            {
                "matlab_index": record.matlab_index,
                "group": record.group,
                "pull_m": record.pull_m,
                "command_angles_deg_Disk2_to_Disk11": angles[row].tolist(),
                "prior_all_disk_mean_error_mm": float(prior_case_error[row].mean()),
                "estimated_all_disk_mean_error_mm": float(estimated_case_error[row].mean()),
                "prior_hidden_disk_mean_error_mm": float(prior_case_error[row, :9].mean()),
                "estimated_hidden_disk_mean_error_mm": float(estimated_case_error[row, :9].mean()),
                "prior_tip_error_mm": float(prior_case_error[row, -1]),
                "estimated_tip_error_mm": float(estimated_case_error[row, -1]),
                "prior_orientation_error_deg": float(prior_direction_error[row]),
                "estimated_orientation_error_deg": float(estimated_direction_error[row]),
                "estimated_pull_m": float(estimated_pulls[row]),
                "pull_correction_mm": float(pull_corrections[row]),
                "mean_absolute_angle_correction_deg": float(
                    np.abs(angle_corrections[row]).mean()
                ),
            }
        )

    report = {
        "protocol": {
            "dataset": str(args.dataset.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "device": str(estimator.device),
            "position_unit": "cm in source; errors reported in mm",
            "orientation": "proximal-to-distal terminal unit direction axis",
            "control_mapping": {
                "model_inputs": "Disk2..Disk11",
                "567_90": "Disk5,6,7 -> input indices 3,4,5",
                "91011_90": "Disk9,10,11 -> input indices 7,8,9",
                "123_90": "excluded from primary state-estimation metrics because physical Disk1 is outside the model input",
            },
            "estimator_config": asdict(config),
            "internal_disks_used_by_estimator": False,
            "internal_disks_used_for_offline_scoring_only": True,
        },
        "dataset_checks": {
            "position_records": len(records),
            "records_with_released_direction": len(direction_records),
            "strictly_input_compatible_pose_records": len(primary_records),
            "primary_matlab_indices": [record.matlab_index for record in primary_records],
            "excluded_123_with_direction_indices": [
                record.matlab_index
                for record in direction_records
                if record.group == "123_90"
            ],
            "direction_norm": summary(
                np.linalg.vector_norm(
                    np.stack([record.tip_direction for record in direction_records]),
                    axis=1,
                )
            ),
            "measured_direction_vs_terminal_chord_angle_deg": summary(direction_gap),
        },
        "forward_model_position_only_compatible_records_6_to_20": {
            "count": len(position_compatible_records),
            **shape_metrics(all_prior.cpu().numpy(), all_truth),
        },
        "primary_pose_subset": {
            "count": len(primary_records),
            "prior_shape": shape_metrics(prior_np, truth),
            "estimated_shape": shape_metrics(estimated_np, truth),
            "prior_orientation_error_deg": summary(prior_direction_error),
            "estimated_orientation_error_deg": summary(estimated_direction_error),
            "fraction_cases_hidden_shape_improved": float(
                np.mean(
                    estimated_case_error[:, :9].mean(axis=1)
                    < prior_case_error[:, :9].mean(axis=1)
                )
            ),
            "runtime": {
                "batch_seconds": float(estimated["runtime_seconds"]),
                "milliseconds_per_case": 1000.0
                * float(estimated["runtime_seconds"])
                / len(primary_records),
            },
        },
        "per_case": per_case,
        "limitations": [
            "Only eight released pose records are strictly compatible with the model input convention.",
            "The real robot differs from the synthetic Cosserat training domain, so optimized controls absorb model mismatch and are not unique physical control estimates.",
            "Tip position plus one direction axis gives five independent constraints for eleven control variables.",
            "Released tip directions are experimental estimates; the source documentation states repeatability is not absolute accuracy.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    core = report["primary_pose_subset"]
    print("UIUC-to-Gatech strict pose subset:", len(primary_records), "records")
    print(
        "All-disk mean error (mm):",
        f"{core['prior_shape']['all_disks_error_mm']['mean']:.3f}",
        "->",
        f"{core['estimated_shape']['all_disks_error_mm']['mean']:.3f}",
    )
    print(
        "Hidden-disk mean error (mm):",
        f"{core['prior_shape']['hidden_disks_1_to_9_error_mm']['mean']:.3f}",
        "->",
        f"{core['estimated_shape']['hidden_disks_1_to_9_error_mm']['mean']:.3f}",
    )
    print(
        "Tip mean error (mm):",
        f"{core['prior_shape']['tip_error_mm']['mean']:.3f}",
        "->",
        f"{core['estimated_shape']['tip_error_mm']['mean']:.3f}",
    )
    print(
        "Orientation mean error (deg):",
        f"{core['prior_orientation_error_deg']['mean']:.3f}",
        "->",
        f"{core['estimated_orientation_error_deg']['mean']:.3f}",
    )
    print("Report:", args.output.resolve())


if __name__ == "__main__":
    main()
