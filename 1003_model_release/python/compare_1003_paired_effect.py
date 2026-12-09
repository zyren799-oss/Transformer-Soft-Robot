#!/usr/bin/env python3
"""Paired bootstrap comparison of the 1003 model against prior 2.3 M models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from compare_filtering_seed_effect import (
    bootstrap_forward_rmse_difference,
    bootstrap_state_difference,
    load_errors,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports"
OUTPUT = REPORT_ROOT / "1003_paired_model_comparison.json"

RUNS = {
    "filtered_best": {
        "forward": REPORT_ROOT / "filtered/forward_predictions.npz",
        "physical": REPORT_ROOT / "filtered/physical_state_estimation.npz",
        "simulation": REPORT_ROOT / "filtered/simulation_state_estimation.npz",
    },
    "report1": {
        "forward": REPORT_ROOT / "report1_forward_predictions.npz",
        "physical": REPORT_ROOT / "report1_real_state_estimation.npz",
        "simulation": REPORT_ROOT / "report1_mujoco_state_estimation.npz",
    },
    "model1003": {
        "forward": REPORT_ROOT
        / "unfiltered_from_filtered_best/forward_predictions.npz",
        "physical": REPORT_ROOT
        / "unfiltered_from_filtered_best/physical_state_estimation.npz",
        "simulation": REPORT_ROOT
        / "unfiltered_from_filtered_best/simulation_state_estimation.npz",
    },
}


def validate_pairing(reference: str, population: str) -> None:
    new = np.load(RUNS["model1003"][population])
    old = np.load(RUNS[reference][population])
    identifier_key = "record_ids" if population == "physical" else "sample_ids"
    if not np.array_equal(new[identifier_key].astype(str), old[identifier_key].astype(str)):
        raise ValueError(f"{population} identifiers differ for {reference}")
    if not np.allclose(new["truth_cm"], old["truth_cm"], atol=1e-7):
        raise ValueError(f"{population} truth differs for {reference}")


def main() -> None:
    comparisons = {}
    for offset, reference in enumerate(("filtered_best", "report1")):
        validate_pairing(reference, "physical")
        validate_pairing(reference, "simulation")
        forward = bootstrap_forward_rmse_difference(
            RUNS["model1003"]["forward"],
            RUNS[reference]["forward"],
            seed=1003 + offset,
            repetitions=20_000,
        )
        physical = bootstrap_state_difference(
            load_errors(RUNS["model1003"]["physical"]),
            load_errors(RUNS[reference]["physical"]),
            seed=1103 + offset,
            repetitions=20_000,
        )
        simulation = bootstrap_state_difference(
            load_errors(RUNS["model1003"]["simulation"]),
            load_errors(RUNS[reference]["simulation"]),
            seed=1203 + offset,
            repetitions=20_000,
        )
        for values in (forward, physical, simulation):
            values["difference_definition"] = (
                f"1003 minus {reference}; negative favors 1003"
            )
        for values in (physical, simulation):
            values["fraction_of_cases_with_lower_model1003_mean_error"] = (
                values.pop("fraction_of_cases_with_lower_filtered_mean_error")
            )
        comparisons[f"model1003_vs_{reference}"] = {
            "forward": forward,
            "physical": physical,
            "simulation": simulation,
        }

    report = {
        "protocol": {
            "comparison": "paired fixed samples/cases",
            "bootstrap_unit": "complete robot shape",
            "bootstrap_repetitions": 20_000,
            "physical_cases": 35,
            "simulation_cases": 128,
            "forward_samples": 14_909,
            "training_data_used_in_evaluation": False,
        },
        "comparisons": comparisons,
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
