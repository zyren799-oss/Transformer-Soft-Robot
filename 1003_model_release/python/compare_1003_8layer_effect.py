#!/usr/bin/env python3
"""Paired comparison of the six- and eight-layer 1003 models."""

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
SIX = REPORT_ROOT / "unfiltered_from_filtered_best"
EIGHT = REPORT_ROOT / "1003_8layer"
OUTPUT = REPORT_ROOT / "1003_8layer_paired_comparison.json"


def validate_pairing(population: str) -> None:
    filename = f"{population}_state_estimation.npz"
    six = np.load(SIX / filename)
    eight = np.load(EIGHT / filename)
    key = "record_ids" if population == "physical" else "sample_ids"
    if not np.array_equal(six[key].astype(str), eight[key].astype(str)):
        raise ValueError(f"{population} identifiers differ")
    if not np.allclose(six["truth_cm"], eight["truth_cm"], atol=1e-7):
        raise ValueError(f"{population} truth differs")


def bootstrap_scalar_difference(
    eight: np.ndarray,
    six: np.ndarray,
    *,
    seed: int,
    repetitions: int = 20_000,
) -> dict:
    eight = np.asarray(eight, dtype=np.float64).reshape(-1)
    six = np.asarray(six, dtype=np.float64).reshape(-1)
    if eight.shape != six.shape:
        raise ValueError("paired scalar arrays differ")
    paired = eight - six
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(paired), size=(repetitions, len(paired)))
    boot_mean = paired[indices].mean(axis=1)
    boot_p90 = (
        np.quantile(eight[indices], 0.90, axis=1)
        - np.quantile(six[indices], 0.90, axis=1)
    )
    return {
        "mean_difference": float(eight.mean() - six.mean()),
        "mean_difference_95ci": np.quantile(boot_mean, [0.025, 0.975]).tolist(),
        "p90_difference": float(np.quantile(eight, 0.90) - np.quantile(six, 0.90)),
        "p90_difference_95ci": np.quantile(boot_p90, [0.025, 0.975]).tolist(),
        "fraction_with_lower_8layer_value": float(np.mean(eight < six)),
    }


def load_direction_errors(root: Path, population: str) -> np.ndarray:
    arrays = np.load(root / f"{population}_state_estimation.npz")
    return np.asarray(arrays["transformer_estimated_direction_error_deg"])


def main() -> None:
    validate_pairing("physical")
    validate_pairing("simulation")

    forward = bootstrap_forward_rmse_difference(
        EIGHT / "forward_predictions.npz",
        SIX / "forward_predictions.npz",
        seed=1803,
        repetitions=20_000,
    )
    physical = bootstrap_state_difference(
        load_errors(EIGHT / "physical_state_estimation.npz"),
        load_errors(SIX / "physical_state_estimation.npz"),
        seed=1804,
        repetitions=20_000,
    )
    simulation = bootstrap_state_difference(
        load_errors(EIGHT / "simulation_state_estimation.npz"),
        load_errors(SIX / "simulation_state_estimation.npz"),
        seed=1805,
        repetitions=20_000,
    )
    for values in (forward, physical, simulation):
        values["difference_definition"] = "8-layer minus 6-layer; negative favors 8-layer"
    for values in (physical, simulation):
        values["fraction_of_cases_with_lower_8layer_mean_error"] = values.pop(
            "fraction_of_cases_with_lower_filtered_mean_error"
        )

    report = {
        "protocol": {
            "comparison": "paired fixed samples/cases",
            "bootstrap_repetitions": 20_000,
            "difference_definition": "8-layer minus 6-layer",
            "forward_samples": 14_909,
            "physical_cases": 35,
            "simulation_cases": 128,
            "six_layer_parameters": 2_305_734,
            "eight_layer_parameters": 3_047_622,
        },
        "forward": forward,
        "physical_shape": physical,
        "simulation_shape": simulation,
        "physical_direction_deg": bootstrap_scalar_difference(
            load_direction_errors(EIGHT, "physical"),
            load_direction_errors(SIX, "physical"),
            seed=1806,
        ),
        "simulation_direction_deg": bootstrap_scalar_difference(
            load_direction_errors(EIGHT, "simulation"),
            load_direction_errors(SIX, "simulation"),
            seed=1807,
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
