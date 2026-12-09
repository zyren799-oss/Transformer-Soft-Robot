#!/usr/bin/env python3
"""Evaluate the voxel-filtered Transformer and matched MLP consistently.

This driver intentionally reuses the Report 1 evaluation implementations and
only redirects their model, dataset, split, and output paths.  Consequently,
the filtered and unfiltered experiment sets use identical timing, MuJoCo, and
physical-capture protocols.
"""

from __future__ import annotations

from pathlib import Path

import benchmark_report1_forward as forward
import evaluate_report1_mujoco_state_estimation as mujoco
import evaluate_report1_real_state_estimation as physical


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FILTERED_DATASET = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
TRANSFORMER_CHECKPOINT = (
    PROJECT_ROOT
    / "models/compact_0930_d192_l6_ff576/compact_0930_transformer.pt"
)
MLP_CHECKPOINT = (
    PROJECT_ROOT
    / "models/compact_parameter_matched_mlp_2305k/parameter_matched_mlp.pt"
)
SPLIT = PROJECT_ROOT / "models/compact_0930_d192_l6_ff576/split_indices.npz"
REPORT_ROOT = PROJECT_ROOT / "reports/filtered"


def configure_forward() -> None:
    forward.DATASET = FILTERED_DATASET
    forward.TRANSFORMER_CHECKPOINT = TRANSFORMER_CHECKPOINT
    forward.MLP_CHECKPOINT = MLP_CHECKPOINT
    forward.SPLIT = SPLIT
    forward.REPORT = REPORT_ROOT / "forward_benchmark.json"
    forward.PREDICTIONS = REPORT_ROOT / "forward_predictions.npz"


def configure_mujoco() -> None:
    mujoco.TRANSFORMER_CHECKPOINT = TRANSFORMER_CHECKPOINT
    mujoco.MLP_CHECKPOINT = MLP_CHECKPOINT
    mujoco.OUTPUT = REPORT_ROOT / "simulation_state_estimation.json"
    mujoco.ARRAYS = REPORT_ROOT / "simulation_state_estimation.npz"


def configure_physical() -> None:
    physical.TRANSFORMER_CHECKPOINT = TRANSFORMER_CHECKPOINT
    physical.MLP_CHECKPOINT = MLP_CHECKPOINT
    physical.OUTPUT = REPORT_ROOT / "physical_state_estimation.json"
    physical.ARRAYS = REPORT_ROOT / "physical_state_estimation.npz"


def main() -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    print("[1/3] Forward surrogate accuracy and single-sample speed", flush=True)
    configure_forward()
    forward.main()

    print("[2/3] State estimation on 128 fixed MuJoCo cases", flush=True)
    configure_mujoco()
    mujoco.main()

    print("[3/3] State estimation on 35 fixed physical captures", flush=True)
    configure_physical()
    physical.main()

    print(f"All filtered-model reports saved under {REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
