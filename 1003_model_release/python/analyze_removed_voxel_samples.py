#!/usr/bin/env python3
"""Analyze samples removed by 1 mm terminal-position voxel filtering.

The analysis distinguishes two questions:

1. Where the removed samples sit in control/shape/workspace space.
2. Whether a removed sample is genuinely similar to the retained first sample
   in its terminal-position voxel.

No source CSV is modified.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
FILTERED = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
OUTPUT = PROJECT_ROOT / "reports/removed_voxel_samples_analysis.json"

ANGLE_COLUMNS = [f"Disk{i}_deg" for i in range(2, 12)]
TIP_COLUMNS = ["Rot_EndX(cm)", "Rot_EndY(cm)", "Rot_EndZ(cm)"]
ORIENTATION_COLUMNS = [
    "Rot_EndDiskOriX",
    "Rot_EndDiskOriY",
    "Rot_EndDiskOriZ",
]
DISK_COLUMNS = [
    f"Rot_Disk{disk}_{axis}(cm)"
    for disk in range(11)
    for axis in ("X", "Y", "Z")
]


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_native(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def describe(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    levels = np.array([0.0, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0])
    q = np.quantile(values, levels)
    result = {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
    }
    result.update(
        {f"q{int(level * 100):02d}": float(number) for level, number in zip(levels, q)}
    )
    return result


def circular_abs_difference_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def safe_unit(vectors: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norm, 1e-12)


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dots = np.sum(safe_unit(a) * safe_unit(b), axis=-1)
    return np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))


def standardized_mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    pooled = np.sqrt((a.var(ddof=0) + b.var(ddof=0)) / 2.0)
    if pooled <= 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def quantile_bin_summary(
    values: np.ndarray, removed: np.ndarray, unit: str
) -> list[dict[str, float | int | str]]:
    edges = np.quantile(values, np.linspace(0.0, 1.0, 6))
    bins = np.searchsorted(edges[1:-1], values, side="right")
    result: list[dict[str, float | int | str]] = []
    for index in range(5):
        mask = bins == index
        raw_count = int(mask.sum())
        removed_count = int(np.sum(mask & removed))
        result.append(
            {
                "quintile": index + 1,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "unit": unit,
                "raw_count": raw_count,
                "removed_count": removed_count,
                "removed_share_of_all_deleted_pct": float(
                    100.0 * removed_count / max(int(removed.sum()), 1)
                ),
                "within_bin_removal_rate_pct": float(
                    100.0 * removed_count / max(raw_count, 1)
                ),
            }
        )
    return result


def main() -> None:
    usecols = (
        ["SampleID", "Lact(m)"]
        + ANGLE_COLUMNS
        + TIP_COLUMNS
        + DISK_COLUMNS
        + ORIENTATION_COLUMNS
    )
    raw = pd.read_csv(RAW, usecols=usecols)
    filtered_ids = set(
        pd.read_csv(FILTERED, usecols=["SampleID"])["SampleID"].astype(int).tolist()
    )

    sample_ids = raw["SampleID"].to_numpy(dtype=np.int64)
    pull_mm = raw["Lact(m)"].to_numpy(dtype=np.float64) * 1000.0
    angles_deg = raw[ANGLE_COLUMNS].to_numpy(dtype=np.float64)
    wrapped_angles_deg = (angles_deg + 180.0) % 360.0 - 180.0
    tip_cm = raw[TIP_COLUMNS].to_numpy(dtype=np.float64)
    orientation = raw[ORIENTATION_COLUMNS].to_numpy(dtype=np.float64)
    disks_cm = raw[DISK_COLUMNS].to_numpy(dtype=np.float64).reshape(-1, 11, 3)

    voxel = np.floor(tip_cm / 0.1).astype(np.int64)
    _, first_indices, inverse, counts = np.unique(
        voxel,
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    retained_index_for_row = first_indices[inverse]
    expected_removed = np.arange(len(raw)) != retained_index_for_row
    actual_removed = ~np.isin(sample_ids, np.fromiter(filtered_ids, dtype=np.int64))
    if not np.array_equal(expected_removed, actual_removed):
        raise RuntimeError("Filtered CSV does not match 1 mm first-in-voxel policy")
    removed = actual_removed
    retained = ~removed
    removed_indices = np.flatnonzero(removed)
    paired_retained_indices = retained_index_for_row[removed_indices]

    segment_cm = np.diff(disks_cm, axis=1)
    segment_length_cm = np.linalg.norm(segment_cm, axis=2)
    arc_length_mm = segment_length_cm.sum(axis=1) * 10.0
    chord_length_mm = np.linalg.norm(disks_cm[:, -1] - disks_cm[:, 0], axis=1) * 10.0
    straightness = chord_length_mm / np.maximum(arc_length_mm, 1e-12)
    turn_deg = angle_between_deg(segment_cm[:, :-1], segment_cm[:, 1:])
    total_bend_deg = turn_deg.sum(axis=1)
    max_turn_deg = turn_deg.max(axis=1)
    tip_radius_mm = np.linalg.norm(tip_cm[:, :2], axis=1) * 10.0
    tip_z_mm = tip_cm[:, 2] * 10.0
    tip_tilt_deg = angle_between_deg(
        orientation, np.broadcast_to(np.array([0.0, 0.0, 1.0]), orientation.shape)
    )
    mean_abs_angle_deg = np.abs(wrapped_angles_deg).mean(axis=1)
    rms_angle_deg = np.sqrt(np.mean(wrapped_angles_deg**2, axis=1))
    max_abs_angle_deg = np.abs(wrapped_angles_deg).max(axis=1)

    features = {
        "source_row_order_sample_id": sample_ids.astype(np.float64),
        "pull_length_mm": pull_mm,
        "mean_absolute_command_angle_deg": mean_abs_angle_deg,
        "rms_command_angle_deg": rms_angle_deg,
        "maximum_absolute_command_angle_deg": max_abs_angle_deg,
        "terminal_z_mm": tip_z_mm,
        "terminal_xy_radius_mm": tip_radius_mm,
        "terminal_orientation_tilt_from_positive_z_deg": tip_tilt_deg,
        "shape_arc_length_mm": arc_length_mm,
        "shape_chord_length_mm": chord_length_mm,
        "shape_straightness_chord_over_arc": straightness,
        "shape_total_turning_deg": total_bend_deg,
        "shape_max_local_turn_deg": max_turn_deg,
    }

    distributions: dict[str, dict[str, Any]] = {}
    for name, values in features.items():
        distributions[name] = {
            "raw": describe(values),
            "retained": describe(values[retained]),
            "removed": describe(values[removed]),
            "removed_minus_retained_standardized_mean_difference": (
                standardized_mean_difference(values[removed], values[retained])
            ),
        }

    per_disk_angle = []
    for disk_offset, column in enumerate(ANGLE_COLUMNS):
        values = np.abs(wrapped_angles_deg[:, disk_offset])
        per_disk_angle.append(
            {
                "command": column,
                "retained_mean_abs_deg": float(values[retained].mean()),
                "removed_mean_abs_deg": float(values[removed].mean()),
                "difference_deg": float(values[removed].mean() - values[retained].mean()),
                "standardized_mean_difference": standardized_mean_difference(
                    values[removed], values[retained]
                ),
            }
        )

    removed_tip = tip_cm[removed_indices]
    kept_tip = tip_cm[paired_retained_indices]
    pair_tip_distance_mm = np.linalg.norm(removed_tip - kept_tip, axis=1) * 10.0
    pair_pull_difference_mm = np.abs(
        pull_mm[removed_indices] - pull_mm[paired_retained_indices]
    )
    pair_angle_difference_deg = circular_abs_difference_deg(
        angles_deg[removed_indices], angles_deg[paired_retained_indices]
    )
    pair_orientation_difference_deg = angle_between_deg(
        orientation[removed_indices], orientation[paired_retained_indices]
    )
    pair_disk_distance_mm = (
        np.linalg.norm(
            disks_cm[removed_indices] - disks_cm[paired_retained_indices], axis=2
        )
        * 10.0
    )
    pair_shape_mean_mm = pair_disk_distance_mm.mean(axis=1)
    pair_shape_p90_mm = np.quantile(pair_disk_distance_mm, 0.90, axis=1)
    pair_shape_max_mm = pair_disk_distance_mm.max(axis=1)
    pair_sample_id_gap = sample_ids[removed_indices] - sample_ids[paired_retained_indices]

    pair_metrics = {
        "source_sample_id_gap_removed_minus_kept": pair_sample_id_gap,
        "terminal_position_distance_mm": pair_tip_distance_mm,
        "pull_length_absolute_difference_mm": pair_pull_difference_mm,
        "command_angle_mean_absolute_difference_deg": pair_angle_difference_deg.mean(
            axis=1
        ),
        "command_angle_maximum_absolute_difference_deg": pair_angle_difference_deg.max(
            axis=1
        ),
        "terminal_orientation_difference_deg": pair_orientation_difference_deg,
        "all_disk_mean_position_difference_mm": pair_shape_mean_mm,
        "all_disk_p90_position_difference_mm": pair_shape_p90_mm,
        "all_disk_maximum_position_difference_mm": pair_shape_max_mm,
    }

    pair_thresholds = {
        "pull_difference_gt_5_mm": pair_pull_difference_mm > 5.0,
        "mean_command_angle_difference_gt_30_deg": (
            pair_angle_difference_deg.mean(axis=1) > 30.0
        ),
        "terminal_orientation_difference_gt_5_deg": (
            pair_orientation_difference_deg > 5.0
        ),
        "mean_disk_shape_difference_gt_5_mm": pair_shape_mean_mm > 5.0,
        "maximum_disk_shape_difference_gt_10_mm": pair_shape_max_mm > 10.0,
    }

    top_order = np.argsort(pair_shape_mean_mm)[::-1][:12]
    top_examples = []
    for local_index in top_order:
        deleted_index = removed_indices[local_index]
        kept_index = paired_retained_indices[local_index]
        top_examples.append(
            {
                "removed_sample_id": int(sample_ids[deleted_index]),
                "retained_sample_id": int(sample_ids[kept_index]),
                "voxel_index": voxel[deleted_index].tolist(),
                "terminal_position_distance_mm": float(pair_tip_distance_mm[local_index]),
                "pull_length_difference_mm": float(pair_pull_difference_mm[local_index]),
                "mean_command_angle_difference_deg": float(
                    pair_angle_difference_deg[local_index].mean()
                ),
                "terminal_orientation_difference_deg": float(
                    pair_orientation_difference_deg[local_index]
                ),
                "all_disk_mean_position_difference_mm": float(
                    pair_shape_mean_mm[local_index]
                ),
                "all_disk_maximum_position_difference_mm": float(
                    pair_shape_max_mm[local_index]
                ),
            }
        )

    pair_summary = {name: describe(values) for name, values in pair_metrics.items()}
    threshold_summary = {
        name: {
            "count": int(mask.sum()),
            "share_of_removed_pct": float(100.0 * mask.mean()),
        }
        for name, mask in pair_thresholds.items()
    }

    removal_by_region = {
        "terminal_z_quintiles": quantile_bin_summary(tip_z_mm, removed, "mm"),
        "terminal_xy_radius_quintiles": quantile_bin_summary(
            tip_radius_mm, removed, "mm"
        ),
        "pull_length_quintiles": quantile_bin_summary(pull_mm, removed, "mm"),
        "shape_straightness_quintiles": quantile_bin_summary(
            straightness, removed, "ratio"
        ),
        "shape_total_turning_quintiles": quantile_bin_summary(
            total_bend_deg, removed, "deg"
        ),
    }

    multi_occupancy_values, multi_occupancy_counts = np.unique(
        counts[counts > 1], return_counts=True
    )
    report = {
        "sources": {
            "raw_csv": str(RAW),
            "filtered_csv": str(FILTERED),
        },
        "filter_identity": {
            "voxel_edge_mm": 1.0,
            "representative_policy": "first row in raw CSV",
            "raw_sample_count": int(len(raw)),
            "retained_sample_count": int(retained.sum()),
            "removed_sample_count": int(removed.sum()),
            "removed_share_pct": float(100.0 * removed.mean()),
            "occupied_voxel_count": int(len(counts)),
            "multi_sample_voxel_count": int(np.sum(counts > 1)),
            "maximum_voxel_occupancy": int(counts.max()),
            "multi_sample_voxel_histogram": {
                str(int(value)): int(frequency)
                for value, frequency in zip(
                    multi_occupancy_values, multi_occupancy_counts
                )
            },
            "matches_filtered_file_exactly": True,
        },
        "removed_vs_retained_distributions": distributions,
        "per_disk_command_angle_comparison": per_disk_angle,
        "removal_concentration_by_raw_quintile": removal_by_region,
        "removed_to_same_voxel_retained_pair": {
            "definition": (
                "Each removed row is compared with the first raw row retained in "
                "the same 1 mm terminal-position voxel."
            ),
            "metrics": pair_summary,
            "threshold_counts": threshold_summary,
            "largest_internal_shape_difference_examples": top_examples,
        },
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(to_native(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "removed": report["filter_identity"]["removed_sample_count"],
                "removed_share_pct": report["filter_identity"]["removed_share_pct"],
                "removed_terminal_z_mm": distributions["terminal_z_mm"]["removed"],
                "removed_terminal_xy_radius_mm": distributions[
                    "terminal_xy_radius_mm"
                ]["removed"],
                "removed_straightness": distributions[
                    "shape_straightness_chord_over_arc"
                ]["removed"],
                "pair_metrics": pair_summary,
                "pair_threshold_counts": threshold_summary,
                "saved": str(OUTPUT),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
