#!/usr/bin/env python3
"""Estimate the full shape by optimizing the frozen 1003 pre-attention H0 state."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = PACKAGE_ROOT / "1003_model_release"
PYTHON_ROOT = RELEASE_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from compare_legacy_transformer_uiuc_gatech import (  # noqa: E402
    LegacyTipPoseGradientStateEstimator,
)
from compare_post_input_latent_inversion_uiuc_gatech import (  # noqa: E402
    CONFIGS,
    LegacyHiddenAdapter,
    invert_hidden,
)
from estimate_state_from_tip_pose import EstimatorConfig  # noqa: E402


DEFAULT_CHECKPOINT = RELEASE_ROOT / "models/1003/1003_transformer.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate all disk centers from nominal actuation plus the measured "
            "terminal position and axial direction."
        )
    )
    parser.add_argument("--pull-mm", type=float, required=True)
    parser.add_argument("--angles-deg", type=float, nargs=10, required=True)
    parser.add_argument("--tip-position-mm", type=float, nargs=3, required=True)
    parser.add_argument("--tip-direction", type=float, nargs=3, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--config", default="offset_0p20", choices=[item.name for item in CONFIGS])
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.pull_mm <= 40.0:
        raise ValueError("pull length must be within the trained 0--40 mm range")
    if np.any(np.abs(np.asarray(args.angles_deg)) > 180.0):
        raise ValueError("each disk angle must be within -180--180 degrees")
    direction = np.asarray(args.tip_direction, dtype=np.float32)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        raise ValueError("tip direction must be non-zero")
    direction /= norm

    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=0)
    config = next(item for item in CONFIGS if item.name == args.config)
    result = invert_hidden(
        adapter,
        np.asarray([[args.pull_mm / 1000.0]], dtype=np.float32),
        np.asarray([args.angles_deg], dtype=np.float32),
        np.asarray([args.tip_position_mm], dtype=np.float32) / 10.0,
        direction.reshape(1, 3),
        config,
    )
    moving_cm = result["estimated_shape_cm"][0]
    all_cm = np.concatenate([np.zeros((1, 3)), moving_cm], axis=0)
    payload = {
        "model": "1003 Transformer",
        "optimized_variable": "pre-attention H0 [11, 192]",
        "config": asdict(config),
        "disk_positions_cm_disk0_to_disk10": all_cm.tolist(),
        "disk_positions_mm_disk0_to_disk10": (all_cm * 10.0).tolist(),
        "estimated_terminal_axis": result["estimated_direction"][0].tolist(),
        "terminal_position_residual_mm": float(result["tip_position_error_mm"][0]),
        "terminal_direction_residual_deg": float(result["estimated_direction_error_deg"][0]),
        "runtime_seconds": float(result["runtime_seconds"]),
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
