#!/usr/bin/env python3
"""Optimize the second-encoder-layer hidden state for every 0429 sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from compare_post_input_latent_inversion_uiuc_gatech import (
    CONFIGS,
    LegacyHiddenAdapter,
    NewHiddenAdapter,
    invert_hidden,
)
from estimate_state_from_tip_pose import (
    DEFAULT_CHECKPOINT as DEFAULT_NEW_CHECKPOINT,
    EstimatorConfig,
    TipPoseGradientStateEstimator,
)
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
    load_records,
    metrics_from_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "encoder2_latent_inversion_0429.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS)
    parser.add_argument("--new-checkpoint", type=Path, default=DEFAULT_NEW_CHECKPOINT)
    parser.add_argument(
        "--legacy-position-checkpoint",
        type=Path,
        default=DEFAULT_LEGACY_POSITION_CHECKPOINT,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.data_root, args.orientation_utils)
    if len(records) != 35:
        raise ValueError(f"expected 35 usable 0429 records, got {len(records)}")
    pulls = np.asarray([[record["pull_m"]] for record in records], dtype=np.float32)
    angles = np.stack([record["angles_deg"] for record in records])
    truth = np.stack([record["measured_disks_cm"] for record in records])
    measured_tip = truth[:, -1]
    measured_direction = np.stack([record["tip_direction"] for record in records])

    estimator_config = EstimatorConfig(steps=1)
    adapters = {
        "new_cosserat_transformer": NewHiddenAdapter(
            TipPoseGradientStateEstimator(
                args.new_checkpoint, device=args.device, config=estimator_config
            ),
            latent_depth=2,
        ),
        "legacy_position_only_transformer_with_terminal_chord": LegacyHiddenAdapter(
            LegacyTipPoseGradientStateEstimator(
                args.legacy_position_checkpoint,
                device=args.device,
                config=estimator_config,
            ),
            latent_depth=2,
        ),
    }

    models: dict[str, dict] = {}
    for model_name, adapter in adapters.items():
        candidates = []
        for config in CONFIGS:
            result = invert_hidden(
                adapter,
                pulls,
                angles,
                measured_tip,
                measured_direction,
                config,
            )
            metrics = metrics_from_result(result, truth)
            candidates.append({"config": config.__dict__, "metrics": metrics})
        best_index = int(
            np.argmin(
                [
                    item["metrics"]["estimated_shape"]["all_disks_error_mm"]["p90"]
                    for item in candidates
                ]
            )
        )
        best = candidates[best_index]
        models[model_name] = {
            "every_sample_optimized_from_its_own_tip_observation": True,
            "offline_best_uses_internal_disks_for_final_comparison_only": True,
            "best_config_name": best["config"]["name"],
            "best": best,
            "candidates": candidates,
        }
        score = best["metrics"]["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{model_name}: config={best['config']['name']}, "
            f"mean={score['mean']:.3f} mm, P90={score['p90']:.3f} mm, "
            f"max={score['max']:.3f} mm, <=5.4mm={score['fraction_le_target']:.3f}, "
            f"pass={score['p90_target_pass']}"
        )

    report = {
        "protocol": {
            "dataset": str(args.data_root.resolve()),
            "num_cases": len(records),
            "method": "per-sample hidden-token inversion after Transformer encoder block 2",
            "latent_depth": 2,
            "each_0429_sample_uses_its_own_measured_tip_position": True,
            "each_0429_sample_uses_its_own_measured_tip_direction": True,
            "hidden_state_transferred_from_uiuc": False,
            "gradient_reaches_physical_controls": False,
            "physical_controls_used_only_to_initialize_hidden_state": True,
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_offline_scoring": True,
            "alignment": "none",
            "angles_negated_by_fixed_actuator_convention": True,
            "target": "pooled moving-disk 3D position error P90 <= 5.4 mm",
            "candidate_selection_warning": (
                "best configuration is identified using 0429 internal-disk ground truth "
                "after all per-sample endpoint optimizations; it is exploratory, not held-out"
            ),
        },
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
