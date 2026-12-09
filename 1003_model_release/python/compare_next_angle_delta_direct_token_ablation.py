#!/usr/bin/env python3
"""Paired token ablation under matched direct-unfiltered training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from compare_1003_next_angle_delta_effect import bootstrap_scalar_difference
from compare_filtering_seed_effect import (
    bootstrap_forward_rmse_difference,
    bootstrap_state_difference,
    load_errors,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
VARIANT = REPORTS / "1003_next_angle_delta_unfiltered_direct"
OUTPUT = REPORTS / "1003_next_angle_delta_direct_token_ablation.json"

BASELINE_FORWARD = REPORTS / "report1_forward_predictions.npz"
BASELINE_PHYSICAL = REPORTS / "report1_real_state_estimation.npz"
BASELINE_SIMULATION = REPORTS / "report1_mujoco_state_estimation.npz"
VARIANT_FORWARD = VARIANT / "forward_predictions.npz"
VARIANT_PHYSICAL = VARIANT / "physical_state_estimation.npz"
VARIANT_SIMULATION = VARIANT / "simulation_state_estimation.npz"


def validate_pairing(baseline_path: Path, variant_path: Path, key: str) -> None:
    baseline = np.load(baseline_path)
    variant = np.load(variant_path)
    if not np.array_equal(baseline[key].astype(str), variant[key].astype(str)):
        raise ValueError(f"identifiers differ for {variant_path.name}")
    if not np.allclose(baseline["truth_cm"], variant["truth_cm"], atol=1e-7):
        raise ValueError(f"truth differs for {variant_path.name}")


def direction(path: Path) -> np.ndarray:
    return np.asarray(
        np.load(path)["transformer_estimated_direction_error_deg"],
        dtype=np.float64,
    )


def main() -> None:
    validate_pairing(BASELINE_FORWARD, VARIANT_FORWARD, "sample_ids")
    validate_pairing(BASELINE_PHYSICAL, VARIANT_PHYSICAL, "record_ids")
    validate_pairing(BASELINE_SIMULATION, VARIANT_SIMULATION, "sample_ids")

    forward = bootstrap_forward_rmse_difference(
        VARIANT_FORWARD, BASELINE_FORWARD, seed=1014, repetitions=20_000
    )
    physical = bootstrap_state_difference(
        load_errors(VARIANT_PHYSICAL),
        load_errors(BASELINE_PHYSICAL),
        seed=1015,
        repetitions=20_000,
    )
    simulation = bootstrap_state_difference(
        load_errors(VARIANT_SIMULATION),
        load_errors(BASELINE_SIMULATION),
        seed=1016,
        repetitions=20_000,
    )
    definition = "next-angle token minus zero-feature token; negative favors next-angle"
    for values in (forward, physical, simulation):
        values["difference_definition"] = definition
    for values in (physical, simulation):
        values["fraction_of_cases_with_lower_variant_mean_error"] = values.pop(
            "fraction_of_cases_with_lower_filtered_mean_error"
        )

    report = {
        "protocol": {
            "comparison": "paired token ablation",
            "training": "both models directly trained on the same unfiltered 100k simulation dataset",
            "architecture": "matched 6-layer d192 h8 ff576 Transformer",
            "split_seed": 42,
            "bootstrap_repetitions": 20_000,
            "difference_definition": definition,
            "forward_samples": 14_909,
            "physical_cases": 35,
            "simulation_cases": 128,
        },
        "forward": forward,
        "physical_shape": physical,
        "simulation_shape": simulation,
        "physical_direction_deg": bootstrap_scalar_difference(
            direction(VARIANT_PHYSICAL), direction(BASELINE_PHYSICAL), seed=1017
        ),
        "simulation_direction_deg": bootstrap_scalar_difference(
            direction(VARIANT_SIMULATION), direction(BASELINE_SIMULATION), seed=1018
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
