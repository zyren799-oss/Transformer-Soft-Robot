#!/usr/bin/env python3
"""Paired bootstrap: MuJoCo-trained 1003 versus original 1003."""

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
REPORT_ROOT = PROJECT_ROOT / "reports/mujoco100k_1003"


def relabel(values: dict) -> dict:
    values["difference_definition"] = (
        "MuJoCo-trained 1003 minus original 1003; negative favors MuJoCo training"
    )
    if "fraction_of_cases_with_lower_filtered_mean_error" in values:
        values["fraction_of_cases_with_lower_mujoco_trained_mean_error"] = (
            values.pop("fraction_of_cases_with_lower_filtered_mean_error")
        )
    return values


def mismatch_errors(path: Path, condition: str) -> np.ndarray:
    arrays = np.load(path)
    level = condition.split("_", 1)[0]
    truth = np.asarray(arrays[f"{level}_truth_cm"], dtype=np.float64)
    estimate = np.asarray(
        arrays[f"{condition}_transformer_estimated_cm"], dtype=np.float64
    )
    return np.linalg.norm(estimate - truth, axis=2) * 10.0


def validate_state_pair(new_path: Path, old_path: Path) -> None:
    new = np.load(new_path)
    old = np.load(old_path)
    identifier = "record_ids" if "record_ids" in new.files else "sample_ids"
    if not np.array_equal(new[identifier].astype(str), old[identifier].astype(str)):
        raise ValueError(f"identifier mismatch: {new_path} versus {old_path}")
    if not np.allclose(new["truth_cm"], old["truth_cm"], atol=1e-7):
        raise ValueError(f"truth mismatch: {new_path} versus {old_path}")


def main() -> None:
    new_forward = REPORT_ROOT / "forward_predictions.npz"
    old_forward = REPORT_ROOT / "original_1003_on_mujoco_forward_predictions.npz"
    new_physical = REPORT_ROOT / "physical_state_estimation.npz"
    old_physical = (
        PROJECT_ROOT
        / "reports/unfiltered_from_filtered_best/physical_state_estimation.npz"
    )
    new_simulation = REPORT_ROOT / "simulation_state_estimation_128.npz"
    old_simulation = (
        PROJECT_ROOT
        / "reports/unfiltered_from_filtered_best/simulation_state_estimation.npz"
    )
    new_mismatch = REPORT_ROOT / "mismatch_d2_d3/state_estimation_arrays.npz"
    old_mismatch = (
        REPORT_ROOT
        / "original_1003_mismatch_d2_d3/state_estimation_arrays.npz"
    )

    validate_state_pair(new_physical, old_physical)
    validate_state_pair(new_simulation, old_simulation)
    new_mm = np.load(new_mismatch)
    old_mm = np.load(old_mismatch)
    if not np.array_equal(new_mm["sample_ids"], old_mm["sample_ids"]):
        raise ValueError("D2/D3 sample identifiers differ")
    for level in ("D2", "D3"):
        if not np.allclose(
            new_mm[f"{level}_truth_cm"],
            old_mm[f"{level}_truth_cm"],
            atol=1e-7,
        ):
            raise ValueError(f"{level} truth differs")

    report = {
        "protocol": {
            "comparison": "paired fixed samples/cases",
            "bootstrap_unit": "complete robot shape",
            "bootstrap_repetitions": 20_000,
            "forward_samples": 14_849,
            "independent_nominal_mujoco_cases": 128,
            "physical_cases": 35,
            "cases_per_D2_D3_condition": 50,
            "optimizer_retuned_between_models": False,
        },
        "forward_on_mujoco": relabel(
            bootstrap_forward_rmse_difference(
                new_forward,
                old_forward,
                seed=20261006,
                repetitions=20_000,
            )
        ),
        "nominal_mujoco_state_estimation": relabel(
            bootstrap_state_difference(
                load_errors(new_simulation),
                load_errors(old_simulation),
                seed=20261007,
                repetitions=20_000,
            )
        ),
        "physical_state_estimation": relabel(
            bootstrap_state_difference(
                load_errors(new_physical),
                load_errors(old_physical),
                seed=20261008,
                repetitions=20_000,
            )
        ),
        "mismatch_state_estimation": {},
    }
    for offset, condition in enumerate(
        ("D2_N0", "D2_N1", "D2_N2", "D3_N0", "D3_N1", "D3_N2")
    ):
        report["mismatch_state_estimation"][condition] = relabel(
            bootstrap_state_difference(
                mismatch_errors(new_mismatch, condition),
                mismatch_errors(old_mismatch, condition),
                seed=20261100 + offset,
                repetitions=20_000,
            )
        )

    output = REPORT_ROOT / "paired_comparison_vs_original_1003.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
