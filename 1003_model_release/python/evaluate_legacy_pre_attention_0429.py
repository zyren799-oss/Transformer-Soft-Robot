#!/usr/bin/env python3
"""Evaluate old-model inversion at H0, before the first self-attention layer.

The trained surrogate is frozen.  For each 0429 sample, only a bounded
correction to the post-input-projection tensor [11, 320] is optimized from that
sample's measured terminal position and terminal direction.  Intermediate disk
positions are used only after optimization for reporting errors.
"""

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
    LatentConfig,
    LegacyHiddenAdapter,
    invert_hidden,
)
from estimate_state_from_tip_pose import EstimatorConfig
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
    load_records,
    metrics_from_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "legacy_pre_attention_h0_0429.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_LEGACY_POSITION_CHECKPOINT
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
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

    # Match the frozen settings used by the reported Encoder-2 experiment;
    # the only changed variable is the inversion depth (2 -> 0).
    config = LatentConfig(
        name="offset_0p20",
        steps=300,
        learning_rate=0.05,
        max_hidden_offset=0.20,
        latent_weight=0.10,
        chain_smoothness_weight=0.10,
        output_prior_weight=0.02,
        tip_position_sigma_cm=0.10,
        tip_orientation_sigma_deg=3.0,
    )
    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=0)
    result = invert_hidden(
        adapter,
        pulls,
        angles,
        measured_tip,
        measured_direction,
        config,
    )
    metrics = metrics_from_result(result, truth)

    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "dataset": str(args.data_root.resolve()),
            "num_cases": len(records),
            "trained_weights_updated": False,
            "network_weights_frozen": True,
            "physical_controls_updated": False,
            "optimized_variable": (
                "bounded correction to H0 [sample, 11, 320] after input "
                "projection and before the first self-attention layer"
            ),
            "latent_depth": 0,
            "observations_used_by_gradient": [
                "measured terminal 3-D position",
                "measured terminal unit direction",
            ],
            "intermediate_disks_used_by_gradient": False,
            "intermediate_disks_used_for_final_scoring_only": True,
            "configuration": config.__dict__,
            "comparison_note": (
                "same optimizer settings as the reported latent_depth=2 result; "
                "only the optimized hidden location changes"
            ),
        },
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    direct = metrics["prior_shape"]["all_disks_error_mm"]
    inverse = metrics["estimated_shape"]["all_disks_error_mm"]
    direct_ori = metrics["prior_orientation_error_deg"]
    inverse_ori = metrics["estimated_orientation_error_deg"]
    print(
        f"shape mean: {direct['mean']:.4f} -> {inverse['mean']:.4f} mm\n"
        f"shape P90:  {direct['p90']:.4f} -> {inverse['p90']:.4f} mm\n"
        f"shape max:  {direct['max']:.4f} -> {inverse['max']:.4f} mm\n"
        f"<=5.4 mm:   {direct['fraction_le_target']:.4f} -> "
        f"{inverse['fraction_le_target']:.4f}\n"
        f"orientation mean: {direct_ori['mean']:.4f} -> "
        f"{inverse_ori['mean']:.4f} deg\n"
        f"orientation P90:  {direct_ori['p90']:.4f} -> "
        f"{inverse_ori['p90']:.4f} deg\n"
        f"report: {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
