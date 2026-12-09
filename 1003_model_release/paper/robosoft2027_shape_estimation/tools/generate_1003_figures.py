#!/usr/bin/env python3
"""Generate the standard publication figures for the 1003 model."""

from __future__ import annotations

from pathlib import Path

import generate_report1_figures as figures


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_ROOT = PROJECT_ROOT / "reports/unfiltered_from_filtered_best"


def main() -> None:
    figures.FIGURE_ROOT = figures.PAPER_ROOT / "figures/1003"
    figures.TRAINING_CSV = (
        PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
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
