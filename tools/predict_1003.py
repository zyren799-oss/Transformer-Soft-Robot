#!/usr/bin/env python3
"""Run one forward-shape prediction with the frozen 1003 Transformer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = PACKAGE_ROOT / "1003_model_release"
PYTHON_ROOT = RELEASE_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from compare_legacy_transformer_uiuc_gatech import (  # noqa: E402
    LegacyTipPoseGradientStateEstimator,
)
from estimate_state_from_tip_pose import EstimatorConfig  # noqa: E402


DEFAULT_CHECKPOINT = RELEASE_ROOT / "models/1003/1003_transformer.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the ten moving-disk centers and terminal axis."
    )
    parser.add_argument("--pull-mm", type=float, required=True)
    parser.add_argument(
        "--angles-deg",
        type=float,
        nargs=10,
        metavar=("A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.pull_mm <= 40.0:
        raise ValueError("pull length must be within the trained 0--40 mm range")
    if np.any(np.abs(np.asarray(args.angles_deg)) > 180.0):
        raise ValueError("each disk angle must be within -180--180 degrees")

    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    pull_m = torch.tensor([[args.pull_mm / 1000.0]], device=estimator.device)
    angles = torch.tensor([args.angles_deg], device=estimator.device)
    with torch.inference_mode():
        moving_cm, terminal_axis = estimator.forward(pull_m, angles)

    moving_cm_np = moving_cm[0].cpu().numpy()
    all_cm = np.concatenate([np.zeros((1, 3)), moving_cm_np], axis=0)
    payload = {
        "model": "1003 Transformer",
        "pull_mm": float(args.pull_mm),
        "angles_deg_disk2_to_disk11": [float(value) for value in args.angles_deg],
        "disk_positions_cm_disk0_to_disk10": all_cm.tolist(),
        "disk_positions_mm_disk0_to_disk10": (all_cm * 10.0).tolist(),
        "terminal_axis_unit_vector": terminal_axis[0].cpu().tolist(),
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
