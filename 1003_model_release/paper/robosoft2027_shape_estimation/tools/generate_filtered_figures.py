#!/usr/bin/env python3
"""Generate the matched publication figures for voxel-filtered training."""

from __future__ import annotations

from pathlib import Path

import generate_report1_figures as figures


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_ROOT = PROJECT_ROOT / "reports/filtered"


def main() -> None:
    figures.FIGURE_ROOT = figures.PAPER_ROOT / "figures/filtered"
    figures.TRAINING_CSV = Path(
        "/home/robot/undergraduation program/PCS & Cosserat 2/"
        "Data_random_Lact_rotations_100000_1/"
        "all_samples_20260314_045400_uniform_voxel_1mm_first_20260314_235048.csv"
    )
    figures.FORWARD_REPORT = REPORT_ROOT / "forward_benchmark.json"
    figures.REAL_STATE_REPORT = REPORT_ROOT / "physical_state_estimation.json"
    figures.REAL_STATE_ARRAYS = REPORT_ROOT / "physical_state_estimation.npz"
    figures.SIMULATION_STATE_REPORT = (
        REPORT_ROOT / "simulation_state_estimation.json"
    )
    figures.SIMULATION_STATE_ARRAYS = (
        REPORT_ROOT / "simulation_state_estimation.npz"
    )
    figures.main()


if __name__ == "__main__":
    main()
