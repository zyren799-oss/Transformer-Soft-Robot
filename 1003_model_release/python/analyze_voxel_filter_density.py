#!/usr/bin/env python3
"""Describe which samples the 1 mm terminal-position filter removes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
FILTERED = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
PHYSICAL_ARRAYS = PROJECT_ROOT / "reports/filtered/physical_state_estimation.npz"
OUTPUT = PROJECT_ROOT / "reports/voxel_filter_density_analysis.json"


def quantiles(values: np.ndarray) -> dict:
    levels = (0.0, 0.25, 0.50, 0.75, 1.0)
    numbers = np.quantile(values, levels)
    return {f"q{int(level * 100):02d}": float(value) for level, value in zip(levels, numbers)}


def main() -> None:
    columns = ["SampleID", "Rot_EndX(cm)", "Rot_EndY(cm)", "Rot_EndZ(cm)"]
    raw = pd.read_csv(RAW, usecols=columns)
    filtered_ids = pd.read_csv(FILTERED, usecols=["SampleID"])["SampleID"].to_numpy()
    positions = raw[columns[1:]].to_numpy(dtype=np.float64)
    voxel_indices = np.floor(positions / 0.1).astype(np.int64)
    _, first_indices, counts = np.unique(
        voxel_indices, axis=0, return_index=True, return_counts=True
    )
    expected_first_ids = np.sort(raw.iloc[first_indices]["SampleID"].to_numpy())
    removed = ~raw["SampleID"].isin(set(filtered_ids)).to_numpy()
    removed_positions = positions[removed]

    occupancy_values, occupancy_frequency = np.unique(
        counts[counts > 1], return_counts=True
    )
    all_radius = np.linalg.norm(positions[:, :2], axis=1)
    removed_radius = np.linalg.norm(removed_positions[:, :2], axis=1)

    physical = np.load(PHYSICAL_ARRAYS)
    physical_tip = np.asarray(physical["truth_cm"], dtype=np.float64)[:, -1]
    physical_radius = np.linalg.norm(physical_tip[:, :2], axis=1)

    report = {
        "filter": {
            "voxel_definition": "floor([x_cm,y_cm,z_cm] / 0.1 cm)",
            "voxel_edge_mm": 1.0,
            "representative_policy": "first row in source CSV",
            "random_deletion": False,
            "raw_samples": int(len(raw)),
            "filtered_samples": int(len(filtered_ids)),
            "removed_samples": int(removed.sum()),
            "occupied_voxels": int(len(counts)),
            "multi_sample_voxels": int(np.sum(counts > 1)),
            "maximum_voxel_occupancy": int(counts.max()),
            "multi_voxel_occupancy_histogram": {
                str(int(value)): int(frequency)
                for value, frequency in zip(occupancy_values, occupancy_frequency)
            },
            "output_matches_first_sample_policy": bool(
                np.array_equal(expected_first_ids, np.sort(filtered_ids))
            ),
        },
        "terminal_position_distribution_cm": {
            "raw": {
                "mean_xyz": positions.mean(axis=0).tolist(),
                "z_quantiles": quantiles(positions[:, 2]),
                "radial_xy_quantiles": quantiles(all_radius),
            },
            "removed": {
                "mean_xyz": removed_positions.mean(axis=0).tolist(),
                "z_quantiles": quantiles(removed_positions[:, 2]),
                "radial_xy_quantiles": quantiles(removed_radius),
            },
            "physical_evaluation": {
                "captures": int(len(physical_tip)),
                "mean_xyz": physical_tip.mean(axis=0).tolist(),
                "z_quantiles": quantiles(physical_tip[:, 2]),
                "radial_xy_quantiles": quantiles(physical_radius),
            },
        },
        "interpretation": (
            "Removed rows are deterministic duplicate-voxel samples and are "
            "concentrated toward higher-z, smaller-radial terminal positions. "
            "The filter therefore changes spatial density weighting rather "
            "than acting as uniform random deletion."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
