#!/usr/bin/env python3
"""Evaluate legacy hidden-state inversion using terminal position only.

The legacy position-only Transformer and its original simulated dataset are
used throughout.  Pull length and disk angles are encoded once and held fixed.
Optimization starts after a chosen Transformer encoder block and observes only
the terminal 3-D position.  No terminal orientation is used.

Candidate hidden-offset bounds are selected on the recreated simulation
validation split.  The selected configuration is then frozen and evaluated on
a disjoint simulation test subset.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from compare_post_input_latent_inversion_uiuc_gatech import LegacyHiddenAdapter
from estimate_state_from_tip_pose import EstimatorConfig
from train_static_shape_transformer import DatasetArrays, load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "legacy_old_sim_position_only_hidden_inversion.json"
)


@dataclass(frozen=True)
class PositionOnlyConfig:
    name: str
    steps: int
    learning_rate: float
    max_hidden_offset: float
    latent_weight: float = 0.10
    chain_smoothness_weight: float = 0.10
    output_prior_weight: float = 0.02
    tip_position_sigma_cm: float = 0.10


CONFIGS = tuple(
    PositionOnlyConfig(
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
    parser.add_argument("--latent-depth", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--sample-seed", type=int, default=20260928)
    parser.add_argument("--selection-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def recreate_splits(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Exact ShuffleSplit behavior used by sklearn train_test_split in the
    # original training script: RandomState permutation, test rows first,
    # and ceil(test_fraction * row_count).
    indices = np.arange(count, dtype=np.int64)

    def shuffled_split(
        source: np.ndarray, test_fraction: float
    ) -> tuple[np.ndarray, np.ndarray]:
        permutation = np.random.RandomState(seed).permutation(len(source))
        test_count = int(np.ceil(test_fraction * len(source)))
        test_indices = source[permutation[:test_count]]
        train_indices = source[permutation[test_count:]]
        return train_indices, test_indices

    train_indices, temporary_indices = shuffled_split(indices, 0.30)
    validation_indices, test_indices = shuffled_split(temporary_indices, 0.50)
    return train_indices, validation_indices, test_indices


def select_subset(
    indices: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    if count <= 0 or count >= len(indices):
        return np.asarray(indices, dtype=np.int64)
    return np.sort(rng.choice(indices, size=count, replace=False))


def arrays(data: DatasetArrays, indices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "pulls": data.lact_m[indices],
        "angles": data.angles_deg[indices],
        "truth": data.positions_cm[indices],
        "sample_ids": data.sample_ids[indices],
    }


def invert_position_only(
    adapter: LegacyHiddenAdapter,
    sample_arrays: dict[str, np.ndarray],
    config: PositionOnlyConfig,
) -> dict[str, np.ndarray | float]:
    device = adapter.device
    pulls = torch.as_tensor(sample_arrays["pulls"], dtype=torch.float32, device=device)
    angles = torch.as_tensor(sample_arrays["angles"], dtype=torch.float32, device=device)
    target_tip = torch.as_tensor(
        sample_arrays["truth"][:, -1], dtype=torch.float32, device=device
    )

    with torch.no_grad():
        initial = adapter.initial_hidden(pulls, angles)
        prior_shape, _ = adapter.decode(initial)
    initial = initial.detach()
    raw_delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([raw_delta], lr=config.learning_rate)
    best_loss = torch.full((len(pulls),), float("inf"), device=device)
    best_raw_delta = torch.zeros_like(raw_delta)

    start = time.perf_counter()
    for _ in range(config.steps):
        correction = config.max_hidden_offset * torch.tanh(raw_delta)
        shape, _ = adapter.decode(initial + correction)
        position_loss = (
            (shape[:, -1] - target_tip) / config.tip_position_sigma_cm
        ).square().sum(dim=1)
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
        loss = position_loss + latent_loss + chain_smoothness + output_prior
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
        estimated_shape, _ = adapter.decode(initial + correction)
        normalized_correction = (correction / config.max_hidden_offset).abs()
        tip_error_mm = torch.linalg.vector_norm(
            estimated_shape[:, -1] - target_tip, dim=1
        ) * 10.0
    return {
        "prior_shape_cm": prior_shape.cpu().numpy(),
        "estimated_shape_cm": estimated_shape.cpu().numpy(),
        "tip_error_mm": tip_error_mm.cpu().numpy(),
        "normalized_abs_correction": normalized_correction.cpu().numpy(),
        "runtime_seconds": runtime,
    }


def summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def evaluate(
    adapter: LegacyHiddenAdapter,
    sample_arrays: dict[str, np.ndarray],
    config: PositionOnlyConfig,
) -> dict:
    result = invert_position_only(adapter, sample_arrays, config)
    truth = sample_arrays["truth"]
    correction = np.asarray(result["normalized_abs_correction"])
    return {
        "config": asdict(config),
        "direct_forward": shape_metrics(np.asarray(result["prior_shape_cm"]), truth),
        "inverse_position_only": shape_metrics(
            np.asarray(result["estimated_shape_cm"]), truth
        ),
        "observed_tip_position_residual_mm": summary(
            np.asarray(result["tip_error_mm"])
        ),
        "hidden_correction": {
            "absolute_normalized": summary(correction),
            "fraction_at_99pct_bound": float(np.mean(correction >= 0.99)),
        },
        "runtime_seconds": float(result["runtime_seconds"]),
    }


def main() -> None:
    args = parse_args()
    data = load_dataset(args.csv)
    train_indices, validation_indices, test_indices = recreate_splits(
        len(data.lact_m), args.split_seed
    )
    rng = np.random.default_rng(args.sample_seed)
    selection_indices = select_subset(
        validation_indices, args.selection_samples, rng
    )
    frozen_test_indices = select_subset(test_indices, args.test_samples, rng)
    selection_arrays = arrays(data, selection_indices)
    test_arrays = arrays(data, frozen_test_indices)

    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=args.latent_depth)

    candidates = []
    for config in CONFIGS:
        result = evaluate(adapter, selection_arrays, config)
        candidates.append(result)
        metric = result["inverse_position_only"]["all_disks_error_mm"]
        tip = result["inverse_position_only"]["tip_error_mm"]
        print(
            f"select {config.name}: all P90={metric['p90']:.4f} mm, "
            f"tip P90={tip['p90']:.4f} mm, max={metric['max']:.4f} mm",
            flush=True,
        )

    best_index = min(
        range(len(candidates)),
        key=lambda index: (
            candidates[index]["inverse_position_only"]["all_disks_error_mm"]["p90"],
            candidates[index]["inverse_position_only"]["all_disks_error_mm"]["mean"],
        ),
    )
    selected_config = CONFIGS[best_index]
    frozen_test = evaluate(adapter, test_arrays, selected_config)
    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "dataset": str(args.csv.resolve()),
            "dataset_type": "simulation only",
            "model": "legacy absolute-position Transformer",
            "split_recreation": (
                "exact sklearn ShuffleSplit-compatible 70/30 then 50/50 "
                f"validation/test recreation, RandomState={args.split_seed}"
            ),
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
            "test_rows": int(len(test_indices)),
            "selection_samples": int(len(selection_indices)),
            "frozen_test_samples": int(len(frozen_test_indices)),
            "selection_sample_ids": selection_arrays["sample_ids"].tolist(),
            "test_sample_ids": test_arrays["sample_ids"].tolist(),
            "latent_depth": args.latent_depth,
            "optimized_variable": (
                "hidden tokens after the selected encoder block; physical pull and "
                "disk-angle commands are held fixed"
            ),
            "measured_observation_in_objective": ["terminal 3-D position"],
            "terminal_orientation_used": False,
            "intermediate_disk_positions_used_by_optimizer": False,
            "regularization": [
                "bounded hidden correction",
                "hidden magnitude prior",
                "token-to-token correction smoothness",
                "frozen forward-output prior",
            ],
            "configuration_selection": (
                "minimum all-disk P90 on the simulation validation subset"
            ),
        },
        "selection": {
            "selected_config_name": selected_config.name,
            "selected_config": asdict(selected_config),
            "candidates": candidates,
        },
        "frozen_simulation_test": frozen_test,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    direct = frozen_test["direct_forward"]["all_disks_error_mm"]
    inverse = frozen_test["inverse_position_only"]["all_disks_error_mm"]
    direct_tip = frozen_test["direct_forward"]["tip_error_mm"]
    inverse_tip = frozen_test["inverse_position_only"]["tip_error_mm"]
    print(f"Selected on simulation validation: {selected_config.name}")
    print(
        f"Frozen test all disks: mean {direct['mean']:.4f} -> {inverse['mean']:.4f} mm, "
        f"P90 {direct['p90']:.4f} -> {inverse['p90']:.4f} mm, "
        f"max {direct['max']:.4f} -> {inverse['max']:.4f} mm"
    )
    print(
        f"Frozen test tip: mean {direct_tip['mean']:.4f} -> {inverse_tip['mean']:.4f} mm, "
        f"P90 {direct_tip['p90']:.4f} -> {inverse_tip['p90']:.4f} mm, "
        f"max {direct_tip['max']:.4f} -> {inverse_tip['max']:.4f} mm"
    )
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
