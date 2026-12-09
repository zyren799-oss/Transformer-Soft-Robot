#!/usr/bin/env python3
"""Select legacy Encoder-2 pose inversion settings using simulation only.

The legacy absolute-position Transformer is frozen.  Pull length and all ten
disk rotations are held fixed, while a bounded correction to the hidden tokens
after encoder block 2 is optimized from terminal position and direction.  Old-
physics and new-physics simulation labels select the correction bound.  Real
0429 intermediate-disk positions are opened only for final scoring.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
)
from compare_post_input_latent_inversion_uiuc_gatech import (
    LatentConfig,
    LegacyHiddenAdapter,
    evaluate,
)
from estimate_state_from_tip_pose import EstimatorConfig
from evaluate_legacy_position_only_hidden_inversion import (
    DEFAULT_CSV as DEFAULT_OLD_SIM_CSV,
    recreate_splits,
    select_subset,
)
from evaluate_large_transformer_real_datasets import load_0429
from train_static_shape_transformer import DatasetArrays, load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NEW_SIM_CSV = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv"
)
DEFAULT_NEW_SIM_SPLIT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer_large_voxel1mm"
    / "split_indices.npz"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "legacy_sim_selected_pose_inversion.json"
)
TARGET_MM = 5.4


CONFIGS = tuple(
    LatentConfig(
        name=name,
        steps=300,
        learning_rate=0.05,
        max_hidden_offset=offset,
        latent_weight=0.10,
        chain_smoothness_weight=0.10,
        output_prior_weight=0.02,
        tip_position_sigma_cm=0.10,
        tip_orientation_sigma_deg=3.0,
    )
    for name, offset in (
        ("offset_0p01", 0.01),
        ("offset_0p02", 0.02),
        ("offset_0p05", 0.05),
        ("offset_0p10", 0.10),
        ("offset_0p15", 0.15),
        ("offset_0p20", 0.20),
        ("offset_0p25", 0.25),
        ("offset_0p50", 0.50),
        ("offset_1p00", 1.00),
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_LEGACY_POSITION_CHECKPOINT
    )
    parser.add_argument("--old-sim-csv", type=Path, default=DEFAULT_OLD_SIM_CSV)
    parser.add_argument("--new-sim-csv", type=Path, default=DEFAULT_NEW_SIM_CSV)
    parser.add_argument("--new-sim-split", type=Path, default=DEFAULT_NEW_SIM_SPLIT)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--selection-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--latent-depth", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reuse-selection-candidates",
        action="store_true",
        help="reuse candidate summaries already stored in --output",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def arrays_from_dataset(data: DatasetArrays, indices: np.ndarray) -> dict:
    return {
        "pulls": data.lact_m[indices],
        "angles": data.angles_deg[indices],
        "truth": data.positions_cm[indices],
        "directions": data.orientations[indices],
    }


def run(adapter: LegacyHiddenAdapter, sample_arrays: dict, config: LatentConfig) -> dict:
    return evaluate(
        adapter,
        sample_arrays["pulls"],
        sample_arrays["angles"],
        sample_arrays["truth"],
        sample_arrays["directions"],
        config,
    )


def p90(result: dict, stage: str = "estimated_shape") -> float:
    return float(result[stage]["all_disks_error_mm"]["p90"])


def compact(result: dict) -> dict:
    return {
        "direct_forward": {
            "shape": result["prior_shape"],
            "orientation_error_deg": result["prior_orientation_error_deg"],
        },
        "inverse_gradient": {
            "config": result["config"],
            "shape": result["estimated_shape"],
            "orientation_error_deg": result["estimated_orientation_error_deg"],
            "hidden_correction": result["hidden_correction"],
            "runtime_seconds": result["runtime_seconds"],
        },
    }


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    old_data = load_dataset(args.old_sim_csv)
    _, old_validation_indices, old_test_indices = recreate_splits(
        len(old_data.lact_m), seed=42
    )
    old_selection_indices = select_subset(
        old_validation_indices, args.selection_samples, rng
    )
    old_frozen_test_indices = select_subset(
        old_test_indices, args.test_samples, rng
    )
    old_selection = arrays_from_dataset(old_data, old_selection_indices)
    old_test = arrays_from_dataset(old_data, old_frozen_test_indices)

    new_data = load_dataset(args.new_sim_csv)
    new_split = np.load(args.new_sim_split)
    new_selection_indices = select_subset(
        new_split["validation_indices"], args.selection_samples, rng
    )
    new_test_indices = select_subset(
        new_split["test_indices"], args.test_samples, rng
    )
    new_selection = arrays_from_dataset(new_data, new_selection_indices)
    new_test = arrays_from_dataset(new_data, new_test_indices)

    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=args.latent_depth)

    if args.reuse_selection_candidates:
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        candidates = previous["selection"]["candidates"]
        if [item["config"]["name"] for item in candidates] != [
            config.name for config in CONFIGS
        ]:
            raise ValueError("stored candidate list does not match current CONFIGS")
    else:
        candidates = []
        for config in CONFIGS:
            old_result = run(adapter, old_selection, config)
            new_result = run(adapter, new_selection, config)
            candidates.append(
                {
                    "config": asdict(config),
                    "old_physics_in_domain": compact(old_result),
                    "new_physics_cross_domain": compact(new_result),
                    "old_physics_p90_mm": p90(old_result),
                    "new_physics_p90_mm": p90(new_result),
                    "old_physics_meets_5p4mm": p90(old_result) <= TARGET_MM,
                }
            )
            print(
                f"select {config.name}: old P90={p90(old_result):.3f} mm, "
                f"new P90={p90(new_result):.3f} mm",
                flush=True,
            )

    best_index = min(
        range(len(candidates)),
        key=lambda index: (
            candidates[index]["new_physics_p90_mm"],
            candidates[index]["old_physics_p90_mm"],
        ),
    )
    selected_config = CONFIGS[best_index]

    old_test_result = run(adapter, old_test, selected_config)
    new_test_result = run(adapter, new_test, selected_config)
    real_arrays = load_0429(args.data_0429_root, args.orientation_utils)
    real_result = run(adapter, real_arrays, selected_config)

    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "model_training_data": "old-physics simulation only",
            "candidate_selection_labels": "simulation only",
            "real_data_used_for_training_or_configuration_selection": False,
            "old_simulation_dataset": str(args.old_sim_csv.resolve()),
            "new_simulation_dataset": str(args.new_sim_csv.resolve()),
            "real_dataset": str(args.data_0429_root.resolve()),
            "method": (
                "per-sample hidden-state inverse-gradient optimization after "
                f"encoder block {args.latent_depth}"
            ),
            "observations_available_to_optimizer": [
                "terminal 3-D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_final_scoring_only": True,
            "physical_controls_held_fixed": True,
            "gradient_reaches_physical_controls": False,
            "selection_rule": (
                "minimize P90 on the new-physics simulation validation subset; "
                "ties use old-physics validation P90"
            ),
            "seed": args.seed,
            "old_selection_samples": len(old_selection_indices),
            "new_selection_samples": len(new_selection_indices),
            "old_test_samples": len(old_frozen_test_indices),
            "new_test_samples": len(new_test_indices),
            "real_cases": len(real_arrays["pulls"]),
            "latent_depth": args.latent_depth,
        },
        "selection": {
            "selected_config_name": selected_config.name,
            "selected_config": asdict(selected_config),
            "candidates": candidates,
        },
        "frozen_evaluation": {
            "old_physics_simulation_test": compact(old_test_result),
            "new_physics_simulation_test": compact(new_test_result),
            "0429_real": {
                "num_cases": len(real_arrays["pulls"]),
                "record_ids": real_arrays["record_ids"],
                **compact(real_result),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Selected on simulation only: {selected_config.name}")
    for label, result in (
        ("Old-physics simulation test", old_test_result),
        ("New-physics simulation test", new_test_result),
        ("0429 real final test", real_result),
    ):
        direct = result["prior_shape"]["all_disks_error_mm"]
        inverse = result["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{label}: mean {direct['mean']:.3f}->{inverse['mean']:.3f} mm, "
            f"P90 {direct['p90']:.3f}->{inverse['p90']:.3f} mm, "
            f"max {direct['max']:.3f}->{inverse['max']:.3f} mm",
            flush=True,
        )
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
