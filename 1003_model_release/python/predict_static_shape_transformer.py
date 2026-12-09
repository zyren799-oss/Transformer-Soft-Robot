#!/usr/bin/env python3
"""Run one static-shape Transformer prediction from pull and disk angles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_static_shape_transformer import (  # noqa: E402
    StaticShapeTransformer,
    build_input_tokens,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer"
    / "static_shape_transformer.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Disk0..Disk10 positions using the trained static surrogate."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pull-mm", type=float, required=True)
    parser.add_argument("--angles-deg", type=float, nargs=10, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.pull_mm <= 50.0:
        raise ValueError("--pull-mm must lie in the trained 0..50 mm range")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        args.device if args.device != "auto" else "cpu"
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = StaticShapeTransformer(
        **checkpoint["model_config"],
        segment_mean_cm=checkpoint["segment_mean_cm"],
        segment_std_cm=checkpoint["segment_std_cm"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    lact_m = np.asarray([[args.pull_mm / 1000.0]], dtype=np.float32)
    angles_deg = np.asarray([args.angles_deg], dtype=np.float32)
    tokens = build_input_tokens(lact_m, angles_deg)
    tokens = (
        (tokens - checkpoint["input_mean"][None, None, :])
        / checkpoint["input_std"][None, None, :]
    ).astype(np.float32)
    with torch.inference_mode():
        positions, _, orientation = model(torch.from_numpy(tokens).to(device))
    moving_positions = positions[0].cpu().numpy()
    all_positions = np.concatenate(
        [np.zeros((1, 3), dtype=np.float32), moving_positions], axis=0
    )
    result = {
        "pull_mm": args.pull_mm,
        "angles_deg_Disk2_to_Disk11": args.angles_deg,
        "positions_cm_Disk0_to_Disk10": all_positions.tolist(),
        "end_orientation_unit_vector": orientation[0].cpu().numpy().tolist(),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
    }
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(args.output.resolve())
    else:
        print(serialized)


if __name__ == "__main__":
    main()
