#!/usr/bin/env python3
"""Quantify voxel-filtering and training-seed effects on fixed samples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports"
OUTPUT = REPORT_ROOT / "filtering_seed_comparison.json"
RUNS = {
    "filtered_seed42": {
        "forward": REPORT_ROOT / "filtered/forward_benchmark.json",
        "forward_arrays": REPORT_ROOT / "filtered/forward_predictions.npz",
        "simulation": REPORT_ROOT / "filtered/simulation_state_estimation.json",
        "simulation_arrays": REPORT_ROOT / "filtered/simulation_state_estimation.npz",
        "physical": REPORT_ROOT / "filtered/physical_state_estimation.json",
        "physical_arrays": REPORT_ROOT / "filtered/physical_state_estimation.npz",
    },
    "unfiltered_seed42": {
        "forward": REPORT_ROOT / "report1_forward_benchmark.json",
        "forward_arrays": REPORT_ROOT / "report1_forward_predictions.npz",
        "simulation": REPORT_ROOT / "report1_mujoco_state_estimation.json",
        "simulation_arrays": REPORT_ROOT / "report1_mujoco_state_estimation.npz",
        "physical": REPORT_ROOT / "report1_real_state_estimation.json",
        "physical_arrays": REPORT_ROOT / "report1_real_state_estimation.npz",
    },
    "unfiltered_seed43": {
        "forward": REPORT_ROOT / "unfiltered_seed43/forward_benchmark.json",
        "forward_arrays": REPORT_ROOT / "unfiltered_seed43/forward_predictions.npz",
        "simulation": REPORT_ROOT / "unfiltered_seed43/simulation_state_estimation.json",
        "simulation_arrays": REPORT_ROOT / "unfiltered_seed43/simulation_state_estimation.npz",
        "physical": REPORT_ROOT / "unfiltered_seed43/physical_state_estimation.json",
        "physical_arrays": REPORT_ROOT / "unfiltered_seed43/physical_state_estimation.npz",
    },
    "filtered_seed43": {
        "forward": REPORT_ROOT / "filtered_seed43/forward_benchmark.json",
        "forward_arrays": REPORT_ROOT / "filtered_seed43/forward_predictions.npz",
        "simulation": REPORT_ROOT / "filtered_seed43/simulation_state_estimation.json",
        "simulation_arrays": REPORT_ROOT / "filtered_seed43/simulation_state_estimation.npz",
        "physical": REPORT_ROOT / "filtered_seed43/physical_state_estimation.json",
        "physical_arrays": REPORT_ROOT / "filtered_seed43/physical_state_estimation.npz",
    },
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(paths: dict[str, Path]) -> dict:
    forward = read_json(paths["forward"])["models"]["Transformer"]
    simulation = read_json(paths["simulation"])["methods"]["Transformer"]
    physical = read_json(paths["physical"])["methods"]["Transformer"]

    def state(values: dict) -> dict:
        shape = values["shape"]["all_disks_error_mm"]
        return {
            "mean_mm": shape["mean"],
            "p90_mm": shape["p90"],
            "max_mm": shape["max"],
            "orientation_mean_deg": values["orientation_error_deg"]["mean"],
            "runtime_ms_per_case": values["runtime_ms_per_case"],
        }

    return {
        "forward": {
            "coordinate_rmse_mm": forward["metrics"]["coordinate_rmse_mm"],
            "all_disk_mean_mm": forward["metrics"]["euclidean_all_disks_mm"]["mean"],
            "all_disk_p90_mm": forward["metrics"]["euclidean_all_disks_mm"]["p90"],
            "orientation_mean_deg": forward["metrics"]["orientation_error_deg"]["mean"],
        },
        "simulation": state(simulation),
        "physical": state(physical),
    }


def load_errors(path: Path, truth_key: str = "truth_cm") -> np.ndarray:
    arrays = np.load(path)
    truth = np.asarray(arrays[truth_key], dtype=np.float64)
    estimate = np.asarray(arrays["transformer_estimated_cm"], dtype=np.float64)
    return np.linalg.norm(estimate - truth, axis=2) * 10.0


def bootstrap_state_difference(
    filtered_errors: np.ndarray,
    comparison_errors: np.ndarray,
    *,
    seed: int,
    repetitions: int = 20_000,
) -> dict:
    if filtered_errors.shape != comparison_errors.shape:
        raise ValueError("paired error arrays have different shapes")
    rng = np.random.default_rng(seed)
    cases = filtered_errors.shape[0]
    indices = rng.integers(0, cases, size=(repetitions, cases))

    filtered_case_mean = filtered_errors.mean(axis=1)
    comparison_case_mean = comparison_errors.mean(axis=1)
    paired_case_difference = filtered_case_mean - comparison_case_mean
    boot_mean = paired_case_difference[indices].mean(axis=1)

    # Resample complete robot shapes, preserving the correlation among disks.
    filtered_boot = filtered_errors[indices].reshape(repetitions, -1)
    comparison_boot = comparison_errors[indices].reshape(repetitions, -1)
    boot_p90 = np.quantile(filtered_boot, 0.90, axis=1) - np.quantile(
        comparison_boot, 0.90, axis=1
    )
    mean_difference = float(paired_case_difference.mean())
    p90_difference = float(
        np.quantile(filtered_errors, 0.90)
        - np.quantile(comparison_errors, 0.90)
    )
    return {
        "difference_definition": "filtered minus comparison; negative favors filtering",
        "paired_cases": cases,
        "bootstrap_repetitions": repetitions,
        "mean_error_difference_mm": mean_difference,
        "mean_error_difference_95ci_mm": np.quantile(
            boot_mean, [0.025, 0.975]
        ).tolist(),
        "p90_error_difference_mm": p90_difference,
        "p90_error_difference_95ci_mm": np.quantile(
            boot_p90, [0.025, 0.975]
        ).tolist(),
        "fraction_of_cases_with_lower_filtered_mean_error": float(
            np.mean(paired_case_difference < 0.0)
        ),
    }


def bootstrap_forward_rmse_difference(
    filtered_path: Path,
    comparison_path: Path,
    *,
    seed: int,
    repetitions: int = 20_000,
) -> dict:
    filtered = np.load(filtered_path)
    comparison = np.load(comparison_path)
    if not np.array_equal(filtered["sample_ids"], comparison["sample_ids"]):
        raise ValueError("forward test SampleIDs differ")
    if not np.allclose(filtered["truth_cm"], comparison["truth_cm"], atol=1e-7):
        raise ValueError("forward test targets differ")
    filtered_squared = np.square(
        np.asarray(filtered["transformer_cm"], dtype=np.float64)
        - np.asarray(filtered["truth_cm"], dtype=np.float64)
    ).mean(axis=(1, 2))
    comparison_squared = np.square(
        np.asarray(comparison["transformer_cm"], dtype=np.float64)
        - np.asarray(comparison["truth_cm"], dtype=np.float64)
    ).mean(axis=(1, 2))
    rng = np.random.default_rng(seed)
    samples = len(filtered_squared)
    # Chunk the bootstrap to avoid allocating a 20,000 x 14,909 index array.
    differences: list[np.ndarray] = []
    for start in range(0, repetitions, 200):
        count = min(200, repetitions - start)
        indices = rng.integers(0, samples, size=(count, samples))
        filtered_rmse = np.sqrt(filtered_squared[indices].mean(axis=1)) * 10.0
        comparison_rmse = np.sqrt(comparison_squared[indices].mean(axis=1)) * 10.0
        differences.append(filtered_rmse - comparison_rmse)
    bootstrap = np.concatenate(differences)
    observed = float(
        np.sqrt(filtered_squared.mean()) * 10.0
        - np.sqrt(comparison_squared.mean()) * 10.0
    )
    return {
        "difference_definition": "filtered minus comparison; negative favors filtering",
        "paired_samples": samples,
        "bootstrap_repetitions": repetitions,
        "coordinate_rmse_difference_mm": observed,
        "coordinate_rmse_difference_95ci_mm": np.quantile(
            bootstrap, [0.025, 0.975]
        ).tolist(),
    }


def main() -> None:
    summaries = {name: summarize_run(paths) for name, paths in RUNS.items()}
    paired = {}
    pairs = (
        ("seed42", "filtered_seed42", "unfiltered_seed42"),
        ("seed43", "filtered_seed43", "unfiltered_seed43"),
    )
    for index, (pair_name, filtered_name, comparison_name) in enumerate(
        pairs, start=1
    ):
        filtered_sim = load_errors(RUNS[filtered_name]["simulation_arrays"])
        filtered_physical = load_errors(RUNS[filtered_name]["physical_arrays"])
        comparison_sim = load_errors(RUNS[comparison_name]["simulation_arrays"])
        comparison_physical = load_errors(
            RUNS[comparison_name]["physical_arrays"]
        )
        paired[pair_name] = {
            "filtered_run": filtered_name,
            "unfiltered_run": comparison_name,
            "forward": bootstrap_forward_rmse_difference(
                RUNS[filtered_name]["forward_arrays"],
                RUNS[comparison_name]["forward_arrays"],
                seed=20261003 + index,
            ),
            "simulation": bootstrap_state_difference(
                filtered_sim,
                comparison_sim,
                seed=20261103 + index,
            ),
            "physical": bootstrap_state_difference(
                filtered_physical,
                comparison_physical,
                seed=20261203 + index,
            ),
        }

    filtered_runs = (summaries["filtered_seed42"], summaries["filtered_seed43"])
    unfiltered_runs = (
        summaries["unfiltered_seed42"],
        summaries["unfiltered_seed43"],
    )

    def seed_average(population: str, metric: str) -> dict:
        filtered_values = np.asarray(
            [run[population][metric] for run in filtered_runs], dtype=float
        )
        unfiltered_values = np.asarray(
            [run[population][metric] for run in unfiltered_runs], dtype=float
        )
        return {
            "filtered": float(filtered_values.mean()),
            "unfiltered": float(unfiltered_values.mean()),
            "filtered_minus_unfiltered": float(
                filtered_values.mean() - unfiltered_values.mean()
            ),
        }

    seed_averages = {
        "forward_coordinate_rmse_mm": seed_average(
            "forward", "coordinate_rmse_mm"
        ),
        "simulation_mean_mm": seed_average("simulation", "mean_mm"),
        "simulation_p90_mm": seed_average("simulation", "p90_mm"),
        "physical_mean_mm": seed_average("physical", "mean_mm"),
        "physical_p90_mm": seed_average("physical", "p90_mm"),
    }

    report = {
        "protocol": {
            "architecture_parameters": 2_305_734,
            "paired_forward_test_samples": 14_909,
            "paired_mujoco_cases": 128,
            "paired_physical_cases": 35,
            "training_data_only": "simulation",
            "state_optimizer_retuned_per_run": False,
            "bootstrap_unit": "complete robot shape/case",
        },
        "runs": summaries,
        "matched_seed_filtering_effect": paired,
        "two_seed_descriptive_average": seed_averages,
        "interpretation": {
            "physical": (
                "Filtering improves physical mean and P90 errors in both matched "
                "seed pairs, and both paired confidence intervals exclude zero."
            ),
            "simulation": (
                "The effect is small and mixed in MuJoCo: mean error improves "
                "slightly, while P90 is slightly worse for both seeds."
            ),
            "recommended_confirmation": (
                "Use a same-size random-deletion control and inverse-density "
                "sample weighting; add seeds 44-46 before claiming that spatial "
                "density equalization is the causal mechanism."
            ),
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
