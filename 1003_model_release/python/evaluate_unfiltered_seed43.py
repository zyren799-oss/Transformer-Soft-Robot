#!/usr/bin/env python3
"""Evaluate the second unfiltered 2.3 M-parameter Transformer run.

The model differs from the original unfiltered run only in its training seed.
All test samples, state-estimation observations, and optimizer settings are
reused without retuning.
"""

from __future__ import annotations

from pathlib import Path

import benchmark_report1_forward as forward
import evaluate_report1_mujoco_state_estimation as mujoco
import evaluate_report1_real_state_estimation as physical


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
TRANSFORMER_CHECKPOINT = (
    PROJECT_ROOT
    / "models/compact_0930_d192_l6_ff576_unfiltered_seed43/"
    "compact_0930_transformer.pt"
)
SPLIT = (
    PROJECT_ROOT
    / "models/compact_0930_d192_l6_ff576_unfiltered_seed43/split_indices.npz"
)
MLP_CHECKPOINT = PROJECT_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
REPORT_ROOT = PROJECT_ROOT / "reports/unfiltered_seed43"


def main() -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    print("[1/3] Forward surrogate test", flush=True)
    forward.DATASET = DATASET
    forward.TRANSFORMER_CHECKPOINT = TRANSFORMER_CHECKPOINT
    forward.MLP_CHECKPOINT = MLP_CHECKPOINT
    forward.SPLIT = SPLIT
    forward.REPORT = REPORT_ROOT / "forward_benchmark.json"
    forward.PREDICTIONS = REPORT_ROOT / "forward_predictions.npz"
    forward.main()

    print("[2/3] State estimation on 128 fixed MuJoCo cases", flush=True)
    mujoco.TRANSFORMER_CHECKPOINT = TRANSFORMER_CHECKPOINT
    mujoco.MLP_CHECKPOINT = MLP_CHECKPOINT
    mujoco.OUTPUT = REPORT_ROOT / "simulation_state_estimation.json"
    mujoco.ARRAYS = REPORT_ROOT / "simulation_state_estimation.npz"
    mujoco.main()

    print("[3/3] State estimation on 35 fixed physical captures", flush=True)
    physical.TRANSFORMER_CHECKPOINT = TRANSFORMER_CHECKPOINT
    physical.MLP_CHECKPOINT = MLP_CHECKPOINT
    physical.OUTPUT = REPORT_ROOT / "physical_state_estimation.json"
    physical.ARRAYS = REPORT_ROOT / "physical_state_estimation.npz"
    physical.main()

    print(f"Saved all reports under {REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
