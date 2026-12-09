#!/usr/bin/env python3
"""Evaluate the large geometry-aware Transformer on both real datasets.

The report contains the uncorrected forward prediction and per-sample hidden
state inversion after encoder block 2.  Each inversion uses only that sample's
measured terminal position and terminal direction; intermediate disks are used
only for offline scoring and exploratory configuration comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_post_input_latent_inversion_uiuc_gatech import (
    CONFIGS,
    NewHiddenAdapter,
    evaluate,
)
from estimate_state_from_tip_pose import EstimatorConfig, TipPoseGradientStateEstimator
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
    load_records,
)
from validate_uiuc_gatech_tip_pose import (
    DEFAULT_DATASET,
    model_angles,
    parse_matlab_release,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer_large"
    / "static_shape_transformer.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "large_transformer_real_datasets.json"
TARGET_MM = 5.4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--uiuc-dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--latent-depth", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def load_uiuc(path: Path) -> dict[str, np.ndarray | list[int]]:
    selected = [
        record
        for record in parse_matlab_release(path)
        if record.has_direction and record.group in {"567_90", "91011_90"}
    ]
    if len(selected) != 8:
        raise ValueError(f"expected 8 compatible UIUC records, got {len(selected)}")
    return {
        "pulls": np.asarray([[r.pull_m] for r in selected], dtype=np.float32),
        "angles": np.stack([model_angles(r) for r in selected]),
        "truth": np.stack([r.points_cm[1:] for r in selected]),
        "directions": np.stack([r.tip_direction for r in selected]),
        "record_ids": [r.matlab_index for r in selected],
    }


def load_0429(root: Path, orientation_utils: Path) -> dict[str, np.ndarray | list[str]]:
    records = load_records(root, orientation_utils)
    if len(records) != 35:
        raise ValueError(f"expected 35 usable 0429 records, got {len(records)}")
    return {
        "pulls": np.asarray([[r["pull_m"]] for r in records], dtype=np.float32),
        "angles": np.stack([r["angles_deg"] for r in records]),
        "truth": np.stack([r["measured_disks_cm"] for r in records]),
        "directions": np.stack([r["tip_direction"] for r in records]),
        "record_ids": [f"{r['dataset']}/{r['capture']}" for r in records],
    }


def evaluate_dataset(adapter: NewHiddenAdapter, arrays: dict) -> dict:
    pulls = arrays["pulls"]
    angles = arrays["angles"]
    truth = arrays["truth"]
    directions = arrays["directions"]
    assert isinstance(pulls, np.ndarray)
    assert isinstance(angles, np.ndarray)
    assert isinstance(truth, np.ndarray)
    assert isinstance(directions, np.ndarray)

    candidates = [
        evaluate(adapter, pulls, angles, truth, directions, config)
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
    return {
        "num_cases": int(len(pulls)),
        "record_ids": arrays["record_ids"],
        "direct_forward": {
            "shape": candidates[0]["prior_shape"],
            "orientation_error_deg": candidates[0]["prior_orientation_error_deg"],
        },
        "exploratory_best_config_name": best["config"]["name"],
        "exploratory_best": best,
        "candidates": candidates,
    }


def compact_line(label: str, block: dict) -> str:
    metric = block["estimated_shape"]["all_disks_error_mm"]
    return (
        f"{label}: config={block['config']['name']}, mean={metric['mean']:.3f} mm, "
        f"P90={metric['p90']:.3f} mm, max={metric['max']:.3f} mm, "
        f"<=5.4mm={metric['fraction_le_target']:.3f}"
    )


def main() -> None:
    args = parse_args()
    estimator = TipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = NewHiddenAdapter(estimator, latent_depth=args.latent_depth)

    uiuc = evaluate_dataset(adapter, load_uiuc(args.uiuc_dataset))
    data_0429 = evaluate_dataset(
        adapter, load_0429(args.data_0429_root, args.orientation_utils)
    )

    uiuc_selected_name = uiuc["exploratory_best_config_name"]
    frozen_0429 = next(
        item
        for item in data_0429["candidates"]
        if item["config"]["name"] == uiuc_selected_name
    )
    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "model": "large geometry-aware Cosserat Transformer",
            "model_config": {
                "d_model": int(estimator.model.input_projection[0].out_features),
                "nhead": int(estimator.model.encoder.layers[0].self_attn.num_heads),
                "num_layers": int(len(estimator.model.encoder.layers)),
                "ff_dim": int(estimator.model.encoder.layers[0].linear1.out_features),
            },
            "latent_depth": args.latent_depth,
            "method": (
                "per-sample hidden-state inversion after encoder block "
                f"{args.latent_depth}"
            ),
            "observations": ["measured terminal position", "measured terminal direction"],
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_offline_scoring": True,
            "gradient_reaches_physical_controls": False,
            "target": f"pooled moving-disk 3D position error P90 <= {TARGET_MM} mm",
            "selection_warning": (
                "per-dataset best configurations use internal-disk ground truth and are "
                "exploratory; the UIUC-selected configuration is also reported frozen on 0429"
            ),
        },
        "datasets": {
            "uiuc_gatech": uiuc,
            "0429": data_0429,
        },
        "cross_dataset": {
            "selection_dataset": "uiuc_gatech",
            "selected_config_name": uiuc_selected_name,
            "frozen_0429_result": frozen_0429,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for label, result in (("UIUC/Gatech", uiuc), ("0429", data_0429)):
        direct = result["direct_forward"]["shape"]["all_disks_error_mm"]
        print(
            f"{label} direct: mean={direct['mean']:.3f} mm, "
            f"P90={direct['p90']:.3f} mm, max={direct['max']:.3f} mm"
        )
        print(compact_line(f"{label} exploratory", result["exploratory_best"]))
    print(compact_line("0429 frozen from UIUC", frozen_0429))
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
