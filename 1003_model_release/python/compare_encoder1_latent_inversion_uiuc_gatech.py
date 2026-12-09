#!/usr/bin/env python3
"""Compare inversion after Transformer encoder block 1 on real tip-pose data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
)
from compare_post_input_latent_inversion_uiuc_gatech import (
    CONFIGS,
    LegacyHiddenAdapter,
    NewHiddenAdapter,
    evaluate,
)
from estimate_state_from_tip_pose import (
    DEFAULT_CHECKPOINT as DEFAULT_NEW_CHECKPOINT,
    EstimatorConfig,
    TipPoseGradientStateEstimator,
)
from validate_uiuc_gatech_tip_pose import (
    DEFAULT_DATASET,
    model_angles,
    parse_matlab_release,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "encoder1_latent_inversion_uiuc_gatech.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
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
    records = parse_matlab_release(args.dataset)
    selected = [
        record
        for record in records
        if record.has_direction and record.group in {"567_90", "91011_90"}
    ]
    if len(selected) != 8:
        raise ValueError(f"expected 8 strictly compatible pose records, got {len(selected)}")
    pulls = np.asarray([[record.pull_m] for record in selected], dtype=np.float32)
    angles = np.stack([model_angles(record) for record in selected])
    truth = np.stack([record.points_cm[1:] for record in selected])
    measured_direction = np.stack([record.tip_direction for record in selected])

    base_config = EstimatorConfig(steps=1)
    new_estimator = TipPoseGradientStateEstimator(
        args.new_checkpoint, device=args.device, config=base_config
    )
    legacy_estimator = LegacyTipPoseGradientStateEstimator(
        args.legacy_position_checkpoint,
        device=args.device,
        config=base_config,
    )
    adapters = {
        "new_cosserat_transformer": NewHiddenAdapter(
            new_estimator, latent_depth=1
        ),
        "legacy_position_only_transformer_with_terminal_chord": LegacyHiddenAdapter(
            legacy_estimator, latent_depth=1
        ),
    }

    models: dict[str, dict] = {}
    for model_name, adapter in adapters.items():
        candidates = [
            evaluate(adapter, pulls, angles, truth, measured_direction, config)
            for config in CONFIGS
        ]
        best_index = int(
            np.argmin(
                [
                    item["estimated_shape"]["all_disks_error_mm"]["p90"]
                    for item in candidates
                ]
            )
        )
        best = candidates[best_index]
        models[model_name] = {
            "selection_note": (
                "exploratory best P90 on the same eight real records; "
                "not an unbiased held-out model selection"
            ),
            "best_config_name": best["config"]["name"],
            "best": best,
            "candidates": candidates,
        }
        metric = best["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{model_name}: config={best['config']['name']}, "
            f"mean={metric['mean']:.3f} mm, P90={metric['p90']:.3f} mm, "
            f"max={metric['max']:.3f} mm, <=5.4mm={metric['fraction_le_target']:.3f}"
        )

    report = {
        "protocol": {
            "dataset": str(args.dataset.resolve()),
            "method": "hidden-token inversion after Transformer encoder block 1",
            "latent_depth": 1,
            "gradient_reaches_physical_controls": False,
            "physical_controls_held_fixed": True,
            "observations": ["terminal position", "terminal unit direction axis"],
            "intermediate_disks_used_by_optimizer": False,
            "strict_pose_records": 8,
            "strict_pose_matlab_indices": [r.matlab_index for r in selected],
            "target": "pooled moving-disk 3D position error P90 <= 5.4 mm",
            "candidate_selection_is_exploratory_on_evaluation_data": True,
        },
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
