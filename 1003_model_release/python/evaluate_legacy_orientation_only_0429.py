#!/usr/bin/env python3
"""Evaluate legacy hidden-state inversion using terminal orientation only.

The physical pull and disk-angle commands are held fixed.  The optimized
variable is the hidden-token correction after Transformer encoder block 2.
Only the measured terminal direction enters the data term: neither terminal
position nor intermediate disk positions are used by the optimizer.

The hidden-offset bound is selected on the old simulated validation split,
then frozen for the 0429 real-data evaluation.  A separate real-label sweep is
reported only as an exploratory ceiling and is never presented as blind test.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from compare_post_input_latent_inversion_uiuc_gatech import LegacyHiddenAdapter
from estimate_state_from_tip_pose import EstimatorConfig, angular_error_deg
from evaluate_legacy_position_only_hidden_inversion import (
    DEFAULT_CSV,
    arrays,
    recreate_splits,
    select_subset,
    summary,
)
from train_static_shape_transformer import load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
    load_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "legacy_orientation_only_hidden_inversion_0429.json"
)


@dataclass(frozen=True)
class OrientationOnlyConfig:
    name: str
    steps: int
    learning_rate: float
    max_hidden_offset: float
    latent_weight: float = 0.10
    chain_smoothness_weight: float = 0.10
    output_prior_weight: float = 0.02
    tip_orientation_sigma_deg: float = 3.0


CONFIGS = tuple(
    OrientationOnlyConfig(
        name=name,
        steps=300,
        learning_rate=0.05,
        max_hidden_offset=offset,
    )
    for name, offset in (
        ("offset_0p01", 0.01),
        ("offset_0p02", 0.02),
        ("offset_0p05", 0.05),
        ("offset_0p10", 0.10),
        ("offset_0p20", 0.20),
        ("offset_0p50", 0.50),
        ("offset_1p00", 1.00),
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_LEGACY_POSITION_CHECKPOINT
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--latent-depth", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--sample-seed", type=int, default=20260928)
    parser.add_argument("--selection-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def invert_orientation_only(
    adapter: LegacyHiddenAdapter,
    sample_arrays: dict[str, np.ndarray],
    config: OrientationOnlyConfig,
) -> dict[str, np.ndarray | float]:
    device = adapter.device
    pulls = torch.as_tensor(sample_arrays["pulls"], dtype=torch.float32, device=device)
    angles = torch.as_tensor(sample_arrays["angles"], dtype=torch.float32, device=device)
    target_direction = F.normalize(
        torch.as_tensor(
            sample_arrays["directions"], dtype=torch.float32, device=device
        ),
        dim=1,
    )

    with torch.no_grad():
        initial = adapter.initial_hidden(pulls, angles)
        prior_shape, prior_direction = adapter.decode(initial)
    initial = initial.detach()
    raw_delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([raw_delta], lr=config.learning_rate)
    best_loss = torch.full((len(pulls),), float("inf"), device=device)
    best_raw_delta = torch.zeros_like(raw_delta)
    chord_sigma = max(
        2.0 * math.sin(math.radians(config.tip_orientation_sigma_deg) / 2.0),
        1e-6,
    )

    start = time.perf_counter()
    for _ in range(config.steps):
        correction = config.max_hidden_offset * torch.tanh(raw_delta)
        shape, direction = adapter.decode(initial + correction)
        dot = (direction * target_direction).sum(dim=1).clamp(-1.0, 1.0)
        orientation_loss = 2.0 * (1.0 - dot) / (chord_sigma * chord_sigma)
        latent_loss = config.latent_weight * (
            correction / config.max_hidden_offset
        ).square().mean(dim=(1, 2))
        chain_smoothness = config.chain_smoothness_weight * (
            (correction[:, 1:] - correction[:, :-1])
            / config.max_hidden_offset
        ).square().mean(dim=(1, 2))
        output_prior = config.output_prior_weight * (
            shape - prior_shape
        ).square().mean(dim=(1, 2))
        loss = orientation_loss + latent_loss + chain_smoothness + output_prior

        with torch.no_grad():
            improved = loss < best_loss
            best_loss = torch.where(improved, loss, best_loss)
            best_raw_delta[improved] = raw_delta[improved]
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_([raw_delta], 10.0)
        optimizer.step()

    runtime = time.perf_counter() - start
    with torch.no_grad():
        correction = config.max_hidden_offset * torch.tanh(best_raw_delta)
        estimated_shape, estimated_direction = adapter.decode(initial + correction)
        normalized_correction = (correction / config.max_hidden_offset).abs()
    return {
        "prior_shape_cm": prior_shape.cpu().numpy(),
        "estimated_shape_cm": estimated_shape.cpu().numpy(),
        "prior_orientation_error_deg": angular_error_deg(
            prior_direction, target_direction
        ).cpu().numpy(),
        "estimated_orientation_error_deg": angular_error_deg(
            estimated_direction, target_direction
        ).cpu().numpy(),
        "normalized_abs_correction": normalized_correction.cpu().numpy(),
        "runtime_seconds": runtime,
    }


def evaluate(
    adapter: LegacyHiddenAdapter,
    sample_arrays: dict[str, np.ndarray],
    config: OrientationOnlyConfig,
) -> dict:
    result = invert_orientation_only(adapter, sample_arrays, config)
    truth = sample_arrays["truth"]
    correction = np.asarray(result["normalized_abs_correction"])
    return {
        "config": asdict(config),
        "direct_forward": shape_metrics(
            np.asarray(result["prior_shape_cm"]), truth
        ),
        "inverse_orientation_only": shape_metrics(
            np.asarray(result["estimated_shape_cm"]), truth
        ),
        "orientation_error_deg": {
            "direct_forward": summary(
                np.asarray(result["prior_orientation_error_deg"])
            ),
            "inverse_orientation_only": summary(
                np.asarray(result["estimated_orientation_error_deg"])
            ),
        },
        "hidden_correction": {
            "absolute_normalized": summary(correction),
            "fraction_at_99pct_bound": float(np.mean(correction >= 0.99)),
        },
        "runtime_seconds": float(result["runtime_seconds"]),
    }


def print_result(label: str, result: dict) -> None:
    direct = result["direct_forward"]["all_disks_error_mm"]
    inverse = result["inverse_orientation_only"]["all_disks_error_mm"]
    direct_tip = result["direct_forward"]["tip_error_mm"]
    inverse_tip = result["inverse_orientation_only"]["tip_error_mm"]
    direct_ori = result["orientation_error_deg"]["direct_forward"]
    inverse_ori = result["orientation_error_deg"]["inverse_orientation_only"]
    print(
        f"{label} all disks: mean {direct['mean']:.3f} -> {inverse['mean']:.3f} mm, "
        f"P90 {direct['p90']:.3f} -> {inverse['p90']:.3f} mm, "
        f"max {direct['max']:.3f} -> {inverse['max']:.3f} mm",
        flush=True,
    )
    print(
        f"{label} tip position (scoring only): mean {direct_tip['mean']:.3f} -> "
        f"{inverse_tip['mean']:.3f} mm, P90 {direct_tip['p90']:.3f} -> "
        f"{inverse_tip['p90']:.3f} mm",
        flush=True,
    )
    print(
        f"{label} observed orientation: mean {direct_ori['mean']:.3f} -> "
        f"{inverse_ori['mean']:.3f} deg, P90 {direct_ori['p90']:.3f} -> "
        f"{inverse_ori['p90']:.3f} deg",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    simulation = load_dataset(args.csv)
    train_indices, validation_indices, test_indices = recreate_splits(
        len(simulation.lact_m), args.split_seed
    )
    rng = np.random.default_rng(args.sample_seed)
    selection_indices = select_subset(
        validation_indices, args.selection_samples, rng
    )
    frozen_test_indices = select_subset(test_indices, args.test_samples, rng)
    simulation_selection = arrays(simulation, selection_indices)
    simulation_selection["directions"] = simulation.orientations[selection_indices]
    simulation_test = arrays(simulation, frozen_test_indices)
    simulation_test["directions"] = simulation.orientations[frozen_test_indices]

    records = load_records(args.data_root, args.orientation_utils)
    if len(records) != 35:
        raise ValueError(f"expected 35 usable 0429 records, got {len(records)}")
    real_arrays = {
        "pulls": np.asarray(
            [[record["pull_m"]] for record in records], dtype=np.float32
        ),
        "angles": np.stack([record["angles_deg"] for record in records]),
        "truth": np.stack([record["measured_disks_cm"] for record in records]),
        "directions": np.stack([record["tip_direction"] for record in records]),
        "sample_ids": np.asarray(
            [f"{record['dataset']}/{record['capture']}" for record in records]
        ),
    }

    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=args.latent_depth)

    simulation_candidates = []
    for config in CONFIGS:
        result = evaluate(adapter, simulation_selection, config)
        simulation_candidates.append(result)
        metric = result["inverse_orientation_only"]["all_disks_error_mm"]
        orientation = result["orientation_error_deg"]["inverse_orientation_only"]
        print(
            f"simulation select {config.name}: shape P90={metric['p90']:.3f} mm, "
            f"orientation P90={orientation['p90']:.3f} deg",
            flush=True,
        )
    best_simulation_index = min(
        range(len(CONFIGS)),
        key=lambda index: (
            simulation_candidates[index]["inverse_orientation_only"]
            ["all_disks_error_mm"]["p90"],
            simulation_candidates[index]["inverse_orientation_only"]
            ["all_disks_error_mm"]["mean"],
        ),
    )
    frozen_config = CONFIGS[best_simulation_index]
    frozen_simulation = evaluate(adapter, simulation_test, frozen_config)
    frozen_real = evaluate(adapter, real_arrays, frozen_config)

    exploratory_candidates = []
    for config in CONFIGS:
        result = evaluate(adapter, real_arrays, config)
        exploratory_candidates.append(result)
        metric = result["inverse_orientation_only"]["all_disks_error_mm"]
        orientation = result["orientation_error_deg"]["inverse_orientation_only"]
        print(
            f"0429 exploratory {config.name}: shape P90={metric['p90']:.3f} mm, "
            f"orientation P90={orientation['p90']:.3f} deg",
            flush=True,
        )
    best_real_index = min(
        range(len(CONFIGS)),
        key=lambda index: (
            exploratory_candidates[index]["inverse_orientation_only"]
            ["all_disks_error_mm"]["p90"],
            exploratory_candidates[index]["inverse_orientation_only"]
            ["all_disks_error_mm"]["mean"],
        ),
    )

    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "simulation_dataset": str(args.csv.resolve()),
            "real_dataset": str(args.data_root.resolve()),
            "model": "legacy absolute-position Transformer with terminal chord direction",
            "latent_depth": args.latent_depth,
            "optimized_variable": (
                "hidden tokens after encoder block 2; physical pull and disk-angle "
                "commands held fixed"
            ),
            "measured_observation_in_objective": ["terminal direction unit vector"],
            "terminal_position_used_by_optimizer": False,
            "intermediate_disk_positions_used_by_optimizer": False,
            "positions_used_for_final_scoring_only": True,
            "simulation_selection_samples": len(selection_indices),
            "simulation_test_samples": len(frozen_test_indices),
            "real_cases": len(records),
            "configuration_selection": (
                "minimum all-disk P90 on old-simulation validation subset"
            ),
            "regularization": [
                "bounded hidden correction",
                "hidden magnitude prior",
                "token-to-token correction smoothness",
                "frozen forward-output prior",
            ],
        },
        "simulation_selection": {
            "selected_config_name": frozen_config.name,
            "selected_config": asdict(frozen_config),
            "candidates": simulation_candidates,
        },
        "frozen_simulation_test": frozen_simulation,
        "frozen_0429_evaluation": frozen_real,
        "exploratory_0429_sweep": {
            "warning": (
                "Exploratory only: best configuration selected using 0429 real "
                "intermediate-disk ground truth; not a blind/frozen result."
            ),
            "best_config_name": CONFIGS[best_real_index].name,
            "best": exploratory_candidates[best_real_index],
            "candidates": exploratory_candidates,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Selected from simulation: {frozen_config.name}")
    print_result("Frozen simulation test", frozen_simulation)
    print_result("Frozen 0429", frozen_real)
    print(
        f"Exploratory 0429 best: {CONFIGS[best_real_index].name}", flush=True
    )
    print_result("Exploratory 0429", exploratory_candidates[best_real_index])
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
