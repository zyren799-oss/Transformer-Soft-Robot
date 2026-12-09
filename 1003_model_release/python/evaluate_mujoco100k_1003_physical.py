#!/usr/bin/env python3
"""Evaluate the MuJoCo-trained 1003 model on the fixed physical captures."""

from __future__ import annotations

import argparse
from pathlib import Path

import evaluate_report1_real_state_estimation as physical


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models/mujoco100k_1003/compact_0930_transformer.pt"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/mujoco100k_1003"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    physical.TRANSFORMER_CHECKPOINT = args.checkpoint
    physical.OUTPUT = args.output_dir / "physical_state_estimation.json"
    physical.ARRAYS = args.output_dir / "physical_state_estimation.npz"
    physical.main()


if __name__ == "__main__":
    main()
