#!/usr/bin/env python3
"""Select hidden-state inversion settings on simulation, then freeze and test.

The forward network is never updated here.  Candidate inversion settings are
ranked using only simulated full-shape labels: an in-domain validation split
from the new Cosserat data and a second simulated physics dataset.  The chosen
setting is then frozen before the synthetic test split and the two real-data
evaluations are opened.  Real intermediate-disk positions are used only for
final scoring, never for selection or optimization.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_post_input_latent_inversion_uiuc_gatech import (
    CONFIGS,
    NewHiddenAdapter,
    evaluate,
)
from estimate_state_from_tip_pose import EstimatorConfig, TipPoseGradientStateEstimator
from evaluate_large_transformer_real_datasets import load_0429, load_uiuc
from train_static_shape_transformer import DatasetArrays, load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)
from validate_uiuc_gatech_tip_pose import DEFAULT_DATASET


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "static_shape_transformer_large_voxel1mm"
DEFAULT_TRAINING_CSV = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv"
)
DEFAULT_ROBUST_SIM_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "voxel1mm_sim_selected_state_estimation.json"
TARGET_MM = 5.4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_MODEL_DIR / "static_shape_transformer.pt",
    )
    parser.add_argument("--training-csv", type=Path, default=DEFAULT_TRAINING_CSV)
    parser.add_argument(
        "--split-indices", type=Path, default=DEFAULT_MODEL_DIR / "split_indices.npz"
    )
    parser.add_argument("--robust-sim-csv", type=Path, default=DEFAULT_ROBUST_SIM_CSV)
    parser.add_argument("--selection-samples", type=int, default=512)
    parser.add_argument("--robust-selection-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--latent-depth", type=int, default=2)
    parser.add_argument("--uiuc-dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def choose_indices(
    available: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    available = np.asarray(available, dtype=np.int64)
    if count <= 0 or count >= len(available):
        return available.copy()
    return np.sort(rng.choice(available, size=count, replace=False))


def arrays_from_dataset(data: DatasetArrays, indices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "pulls": data.lact_m[indices],
        "angles": data.angles_deg[indices],
        "truth": data.positions_cm[indices],
        "directions": data.orientations[indices],
    }


def run_evaluation(adapter: NewHiddenAdapter, arrays: dict, config) -> dict:
    return evaluate(
        adapter,
        arrays["pulls"],
        arrays["angles"],
        arrays["truth"],
        arrays["directions"],
        config,
    )


def p90(block: dict, key: str = "estimated_shape") -> float:
    return float(block[key]["all_disks_error_mm"]["p90"])


def direct_and_estimated(block: dict) -> dict:
    return {
        "direct_forward": {
            "shape": block["prior_shape"],
            "orientation_error_deg": block["prior_orientation_error_deg"],
        },
        "inverse_gradient": {
            "config": block["config"],
            "shape": block["estimated_shape"],
            "orientation_error_deg": block["estimated_orientation_error_deg"],
            "hidden_correction": block["hidden_correction"],
            "runtime_seconds": block["runtime_seconds"],
        },
    }


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    split = np.load(args.split_indices)
    training_data = load_dataset(args.training_csv)
    validation_indices = choose_indices(
        split["validation_indices"], args.selection_samples, rng
    )
    test_indices = choose_indices(split["test_indices"], args.test_samples, rng)
    in_domain_selection = arrays_from_dataset(training_data, validation_indices)
    synthetic_test = arrays_from_dataset(training_data, test_indices)

    robust_data = load_dataset(args.robust_sim_csv)
    robust_indices = choose_indices(
        np.arange(len(robust_data.lact_m), dtype=np.int64),
        args.robust_selection_samples,
        rng,
    )
    robust_selection = arrays_from_dataset(robust_data, robust_indices)

    estimator = TipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = NewHiddenAdapter(estimator, latent_depth=args.latent_depth)

    candidates = []
    for config in CONFIGS:
        in_domain = run_evaluation(adapter, in_domain_selection, config)
        robust = run_evaluation(adapter, robust_selection, config)
        ratios = [
            p90(in_domain) / max(p90(in_domain, "prior_shape"), 1e-9),
            p90(robust) / max(p90(robust, "prior_shape"), 1e-9),
        ]
        selection_score = max(ratios)
        candidates.append(
            {
                "config": in_domain["config"],
                "selection_score_max_p90_ratio": float(selection_score),
                "mean_p90_ratio": float(math.sqrt(ratios[0] * ratios[1])),
                "in_domain_meets_5p4mm_p90": p90(in_domain) <= TARGET_MM,
                "cross_physics_p90_mm": p90(robust),
                "in_domain_validation": direct_and_estimated(in_domain),
                "cross_physics_simulation": direct_and_estimated(robust),
            }
        )
        print(
            f"select {config.name}: max_ratio={selection_score:.4f}, "
            f"new_sim={p90(in_domain):.3f} mm, old_sim={p90(robust):.3f} mm",
            flush=True,
        )

    eligible_indices = [
        index
        for index, candidate in enumerate(candidates)
        if candidate["in_domain_meets_5p4mm_p90"]
    ]
    selection_pool = eligible_indices or list(range(len(candidates)))
    best_index = min(
        selection_pool,
        key=lambda index: (
            candidates[index]["cross_physics_p90_mm"],
            p90(
                candidates[index]["in_domain_validation"]["inverse_gradient"],
                "shape",
            ),
        ),
    )
    selected_config = CONFIGS[best_index]
    synthetic_test_result = run_evaluation(adapter, synthetic_test, selected_config)

    uiuc_arrays = load_uiuc(args.uiuc_dataset)
    uiuc_result = run_evaluation(adapter, uiuc_arrays, selected_config)
    data_0429_arrays = load_0429(args.data_0429_root, args.orientation_utils)
    data_0429_result = run_evaluation(adapter, data_0429_arrays, selected_config)

    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "training_csv": str(args.training_csv.resolve()),
            "training_labels": "simulation only",
            "candidate_selection_labels": "simulation only",
            "real_data_used_for_training_or_configuration_selection": False,
            "real_observations_available_to_optimizer": [
                "terminal position",
                "terminal unit direction",
            ],
            "real_intermediate_disks_used_by_optimizer": False,
            "real_intermediate_disks_used_for_final_scoring_only": True,
            "method": (
                "per-sample hidden-state inverse-gradient optimization after "
                f"encoder block {args.latent_depth}"
            ),
            "physical_controls_held_fixed": True,
            "gradient_reaches_physical_controls": False,
            "selection_rule": (
                "retain candidates whose new-physics validation P90 is at most 5.4 mm, "
                "then minimize P90 on the separate old-physics simulation set; if no "
                "candidate meets 5.4 mm, minimize new-physics validation P90"
            ),
            "seed": args.seed,
            "selection_samples": int(len(validation_indices)),
            "cross_physics_selection_samples": int(len(robust_indices)),
            "synthetic_test_samples": int(len(test_indices)),
            "latent_depth": args.latent_depth,
        },
        "selection": {
            "selected_config_name": selected_config.name,
            "selected_config": candidates[best_index]["config"],
            "candidates": candidates,
        },
        "frozen_evaluation": {
            "new_physics_synthetic_test": direct_and_estimated(synthetic_test_result),
            "uiuc_gatech_real": {
                "num_cases": len(uiuc_arrays["pulls"]),
                "record_ids": uiuc_arrays["record_ids"],
                **direct_and_estimated(uiuc_result),
            },
            "0429_real": {
                "num_cases": len(data_0429_arrays["pulls"]),
                "record_ids": data_0429_arrays["record_ids"],
                **direct_and_estimated(data_0429_result),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Selected on simulation only: {selected_config.name}")
    for label, result in (
        ("New-physics synthetic test", synthetic_test_result),
        ("UIUC/Gatech real final test", uiuc_result),
        ("0429 real final test", data_0429_result),
    ):
        direct = p90(result, "prior_shape")
        estimated = p90(result)
        maximum = result["estimated_shape"]["all_disks_error_mm"]["max"]
        fraction = result["estimated_shape"]["all_disks_error_mm"][
            "fraction_le_target"
        ]
        print(
            f"{label}: direct P90={direct:.3f} mm, inverse P90={estimated:.3f} mm, "
            f"max={maximum:.3f} mm, <=5.4mm={fraction:.3f}"
        )
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
