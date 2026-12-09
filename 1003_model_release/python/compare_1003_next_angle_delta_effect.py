#!/usr/bin/env python3
"""Paired comparison of 1003 and its forward-angle-difference token variant."""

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
BASELINE = REPORT_ROOT / "unfiltered_from_filtered_best"
VARIANT = REPORT_ROOT / "1003_next_angle_delta_unfiltered_direct"
OUTPUT = REPORT_ROOT / "1003_next_angle_delta_paired_comparison.json"


def validate_pairing(population: str) -> None:
    filename = f"{population}_state_estimation.npz"
    baseline = np.load(BASELINE / filename)
    variant = np.load(VARIANT / filename)
    key = "record_ids" if population == "physical" else "sample_ids"
    if not np.array_equal(baseline[key].astype(str), variant[key].astype(str)):
        raise ValueError(f"{population} identifiers differ")
    if not np.allclose(baseline["truth_cm"], variant["truth_cm"], atol=1e-7):
        raise ValueError(f"{population} truth differs")


def bootstrap_scalar_difference(
    variant: np.ndarray,
    baseline: np.ndarray,
    *,
    seed: int,
    repetitions: int = 20_000,
) -> dict:
    variant = np.asarray(variant, dtype=np.float64).reshape(-1)
    baseline = np.asarray(baseline, dtype=np.float64).reshape(-1)
    if variant.shape != baseline.shape:
        raise ValueError("paired scalar arrays differ")
    paired = variant - baseline
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(paired), size=(repetitions, len(paired)))
    boot_mean = paired[indices].mean(axis=1)
    boot_p90 = (
        np.quantile(variant[indices], 0.90, axis=1)
        - np.quantile(baseline[indices], 0.90, axis=1)
    )
    return {
        "mean_difference": float(variant.mean() - baseline.mean()),
        "mean_difference_95ci": np.quantile(boot_mean, [0.025, 0.975]).tolist(),
        "p90_difference": float(
            np.quantile(variant, 0.90) - np.quantile(baseline, 0.90)
        ),
        "p90_difference_95ci": np.quantile(boot_p90, [0.025, 0.975]).tolist(),
        "fraction_with_lower_variant_value": float(np.mean(variant < baseline)),
    }


def load_direction_errors(root: Path, population: str) -> np.ndarray:
    arrays = np.load(root / f"{population}_state_estimation.npz")
    return np.asarray(arrays["transformer_estimated_direction_error_deg"])


def main() -> None:
    validate_pairing("physical")
    validate_pairing("simulation")

    forward = bootstrap_forward_rmse_difference(
        VARIANT / "forward_predictions.npz",
        BASELINE / "forward_predictions.npz",
        seed=1004,
        repetitions=20_000,
    )
    physical = bootstrap_state_difference(
        load_errors(VARIANT / "physical_state_estimation.npz"),
        load_errors(BASELINE / "physical_state_estimation.npz"),
        seed=1005,
        repetitions=20_000,
    )
    simulation = bootstrap_state_difference(
        load_errors(VARIANT / "simulation_state_estimation.npz"),
        load_errors(BASELINE / "simulation_state_estimation.npz"),
        seed=1006,
        repetitions=20_000,
    )
    difference_definition = "next-angle token minus 1003; negative favors variant"
    for values in (forward, physical, simulation):
        values["difference_definition"] = difference_definition
    for values in (physical, simulation):
        values["fraction_of_cases_with_lower_variant_mean_error"] = values.pop(
            "fraction_of_cases_with_lower_filtered_mean_error"
        )

    report = {
        "protocol": {
            "comparison": "paired fixed samples/cases",
            "bootstrap_repetitions": 20_000,
            "difference_definition": difference_definition,
            "forward_samples": 14_909,
            "physical_cases": 35,
            "simulation_cases": 128,
            "baseline_parameters": 2_305_734,
            "variant_parameters": 2_305_734,
        },
        "forward": forward,
        "physical_shape": physical,
        "simulation_shape": simulation,
        "physical_direction_deg": bootstrap_scalar_difference(
            load_direction_errors(VARIANT, "physical"),
            load_direction_errors(BASELINE, "physical"),
            seed=1007,
        ),
        "simulation_direction_deg": bootstrap_scalar_difference(
            load_direction_errors(VARIANT, "simulation"),
            load_direction_errors(BASELINE, "simulation"),
            seed=1008,
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
