#!/usr/bin/env python3
"""Evaluate 0930-D and invert its pre-decoder query state.

Configuration selection uses only the old-physics simulation validation split.
The selected setting is frozen before evaluating a disjoint simulation subset
and the 0429 physical records.  Inversion observes only terminal position and
terminal direction; intermediate disks are scoring targets, never inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare_legacy_transformer_uiuc_gatech import shape_metrics
from compare_post_input_latent_inversion_uiuc_gatech import CONFIGS, LatentConfig
from encoder_decoder_transformer import EncoderDecoderDiskTransformer
from evaluate_large_transformer_real_datasets import load_0429
from evaluate_legacy_position_only_hidden_inversion import recreate_splits, select_subset
from estimate_state_from_tip_pose import angular_error_deg, resolve_device
from train_static_shape_transformer import load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)
from validate_uiuc_gatech_tip_pose import summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "0930d_encoder_decoder" / "0930d_model.pt"
DEFAULT_SIM_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "0930d_query_inversion.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sim-csv", type=Path, default=DEFAULT_SIM_CSV)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS)
    parser.add_argument("--selection-samples", type=int, default=128)
    parser.add_argument("--simulation-test-samples", type=int, default=512)
    parser.add_argument("--sample-seed", type=int, default=20260930)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


class DecoderQueryEstimator:
    def __init__(self, checkpoint_path: Path, device: str) -> None:
        self.device = resolve_device(device)
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        self.model = EncoderDecoderDiskTransformer(
            **checkpoint["model_config"]
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval().requires_grad_(False)
        self.x_mean = torch.as_tensor(
            checkpoint["x_scaler_mean"], dtype=torch.float32, device=self.device
        ).view(1, 1, 7)
        self.x_std = torch.as_tensor(
            checkpoint["x_scaler_std"], dtype=torch.float32, device=self.device
        ).view(1, 1, 7)
        self.y_mean = torch.as_tensor(
            checkpoint["y_scaler_mean"], dtype=torch.float32, device=self.device
        ).view(1, 1, 3)
        self.y_std = torch.as_tensor(
            checkpoint["y_scaler_std"], dtype=torch.float32, device=self.device
        ).view(1, 1, 3)
        self.orientation_mean = torch.as_tensor(
            checkpoint["ori_scaler_mean"], dtype=torch.float32, device=self.device
        ).view(1, 3)
        self.orientation_std = torch.as_tensor(
            checkpoint["ori_scaler_std"], dtype=torch.float32, device=self.device
        ).view(1, 3)

    def build_tokens(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        count = len(pull_m)
        pull_m = pull_m.reshape(count, 1)
        zero = torch.zeros((count, 1), dtype=torch.float32, device=self.device)
        full_angles = torch.cat([zero, angles_deg], dim=1)
        previous = torch.cat([zero, full_angles[:, :-1]], dim=1)
        radians = torch.deg2rad(full_angles)
        tokens = torch.zeros((count, 11, 7), dtype=torch.float32, device=self.device)
        tokens[:, :, 1] = pull_m
        tokens[:, :, 2] = torch.sin(radians)
        tokens[:, :, 3] = torch.cos(radians)
        tokens[:, :, 4] = (full_angles - previous) / 180.0
        tokens[:, :, 5] = torch.linspace(0.0, 1.0, 11, device=self.device)
        tokens[:, 0, 6] = 1.0
        return (tokens - self.x_mean) / self.x_std

    def initial_state(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        memory = self.model.encode(self.build_tokens(pull_m, angles_deg))
        queries = self.model.make_initial_queries(memory)
        return memory, queries

    def decode(
        self, queries: torch.Tensor, memory: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized_disks, normalized_orientation, _ = self.model.decode_queries(
            queries, memory
        )
        disks = normalized_disks * self.y_std + self.y_mean
        orientation = (
            normalized_orientation * self.orientation_std + self.orientation_mean
        )
        return disks, F.normalize(orientation, dim=1)

    def forward(
        self, pulls: np.ndarray, angles: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pull_t = torch.as_tensor(pulls, dtype=torch.float32, device=self.device)
        angle_t = torch.as_tensor(angles, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            memory, queries = self.initial_state(pull_t, angle_t)
            shape, direction = self.decode(queries, memory)
        return shape.cpu().numpy(), direction.cpu().numpy()


def invert_queries(
    estimator: DecoderQueryEstimator,
    pulls: np.ndarray,
    angles: np.ndarray,
    measured_tip_cm: np.ndarray,
    measured_direction: np.ndarray,
    config: LatentConfig,
) -> dict[str, np.ndarray | float]:
    device = estimator.device
    pull_t = torch.as_tensor(pulls, dtype=torch.float32, device=device)
    angle_t = torch.as_tensor(angles, dtype=torch.float32, device=device)
    tip_t = torch.as_tensor(measured_tip_cm, dtype=torch.float32, device=device)
    direction_t = F.normalize(
        torch.as_tensor(measured_direction, dtype=torch.float32, device=device), dim=1
    )
    with torch.no_grad():
        memory, initial_queries = estimator.initial_state(pull_t, angle_t)
        prior_shape, prior_direction = estimator.decode(initial_queries, memory)
    memory = memory.detach()
    initial_queries = initial_queries.detach()
    raw_delta = torch.zeros_like(initial_queries, requires_grad=True)
    optimizer = torch.optim.Adam([raw_delta], lr=config.learning_rate)
    best_loss = torch.full((len(pulls),), float("inf"), device=device)
    best_raw_delta = torch.zeros_like(raw_delta)
    orientation_chord_sigma = max(
        2.0 * math.sin(math.radians(config.tip_orientation_sigma_deg) / 2.0),
        1e-6,
    )
    start = time.perf_counter()
    for _ in range(config.steps):
        correction = config.max_hidden_offset * torch.tanh(raw_delta)
        shape, direction = estimator.decode(initial_queries + correction, memory)
        position_loss = ((shape[:, -1] - tip_t) / config.tip_position_sigma_cm).square().sum(1)
        dot = (direction * direction_t).sum(1).clamp(-1.0, 1.0)
        orientation_loss = 2.0 * (1.0 - dot) / orientation_chord_sigma**2
        latent_loss = config.latent_weight * (
            correction / config.max_hidden_offset
        ).square().mean((1, 2))
        smoothness_loss = config.chain_smoothness_weight * (
            (correction[:, 1:] - correction[:, :-1]) / config.max_hidden_offset
        ).square().mean((1, 2))
        output_prior_loss = config.output_prior_weight * (
            shape - prior_shape
        ).square().mean((1, 2))
        loss = (
            position_loss
            + orientation_loss
            + latent_loss
            + smoothness_loss
            + output_prior_loss
        )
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
        estimated_shape, estimated_direction = estimator.decode(
            initial_queries + correction, memory
        )
        normalized_correction = (correction / config.max_hidden_offset).abs()
    return {
        "prior_shape_cm": prior_shape.cpu().numpy(),
        "prior_direction_error_deg": angular_error_deg(
            prior_direction, direction_t
        ).cpu().numpy(),
        "estimated_shape_cm": estimated_shape.cpu().numpy(),
        "estimated_direction_error_deg": angular_error_deg(
            estimated_direction, direction_t
        ).cpu().numpy(),
        "tip_position_residual_mm": (
            torch.linalg.vector_norm(estimated_shape[:, -1] - tip_t, dim=1) * 10.0
        ).cpu().numpy(),
        "normalized_abs_correction": normalized_correction.cpu().numpy(),
        "runtime_seconds": runtime,
    }


def metrics(result: dict, truth: np.ndarray) -> dict:
    correction = np.asarray(result["normalized_abs_correction"])
    return {
        "direct_forward_shape": shape_metrics(
            np.asarray(result["prior_shape_cm"]), truth
        ),
        "estimated_shape": shape_metrics(
            np.asarray(result["estimated_shape_cm"]), truth
        ),
        "direct_forward_orientation_error_deg": summary(
            np.asarray(result["prior_direction_error_deg"])
        ),
        "estimated_orientation_residual_deg": summary(
            np.asarray(result["estimated_direction_error_deg"])
        ),
        "tip_position_residual_mm": summary(
            np.asarray(result["tip_position_residual_mm"])
        ),
        "query_correction": {
            "normalized_absolute": summary(correction.reshape(-1)),
            "fraction_at_99pct_bound": float(np.mean(correction >= 0.99)),
        },
        "runtime_seconds": float(result["runtime_seconds"]),
    }


def simulation_arrays(data, indices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "pulls": data.lact_m[indices],
        "angles": data.angles_deg[indices],
        "truth": data.positions_cm[indices],
        "directions": data.orientations[indices],
    }


def run_dataset(
    estimator: DecoderQueryEstimator,
    arrays: dict[str, np.ndarray],
    config: LatentConfig,
) -> tuple[dict, dict]:
    result = invert_queries(
        estimator,
        arrays["pulls"],
        arrays["angles"],
        arrays["truth"][:, -1],
        arrays["directions"],
        config,
    )
    return result, metrics(result, arrays["truth"])


def main() -> None:
    args = parse_args()
    estimator = DecoderQueryEstimator(args.checkpoint, args.device)
    simulation = load_dataset(args.sim_csv)
    _, validation_indices, test_indices = recreate_splits(len(simulation.lact_m), 42)
    rng = np.random.default_rng(args.sample_seed)
    selected_validation = select_subset(
        validation_indices, args.selection_samples, rng
    )
    selected_test = select_subset(
        test_indices, args.simulation_test_samples, rng
    )
    validation = simulation_arrays(simulation, selected_validation)

    selection_results: list[dict] = []
    print("Selecting query bound on simulation validation only...", flush=True)
    for config in CONFIGS:
        _, candidate_metrics = run_dataset(estimator, validation, config)
        score = candidate_metrics["estimated_shape"]["all_disks_error_mm"]["p90"]
        selection_results.append(
            {"config": asdict(config), "metrics": candidate_metrics}
        )
        print(f"  {config.name}: P90={score:.4f} mm", flush=True)
    chosen_index = int(
        np.argmin(
            [
                item["metrics"]["estimated_shape"]["all_disks_error_mm"]["p90"]
                for item in selection_results
            ]
        )
    )
    chosen = CONFIGS[chosen_index]
    print(f"Frozen configuration: {chosen.name}", flush=True)

    simulation_test = simulation_arrays(simulation, selected_test)
    simulation_result, simulation_metrics = run_dataset(
        estimator, simulation_test, chosen
    )
    physical_raw = load_0429(args.data_0429_root, args.orientation_utils)
    physical = {
        "pulls": np.asarray(physical_raw["pulls"]),
        "angles": np.asarray(physical_raw["angles"]),
        "truth": np.asarray(physical_raw["truth"]),
        "directions": np.asarray(physical_raw["directions"]),
    }
    physical_result, physical_metrics = run_dataset(estimator, physical, chosen)

    report = {
        "protocol": {
            "model": "0930-D non-causal encoder-decoder Transformer",
            "checkpoint": str(args.checkpoint.resolve()),
            "training_data": "simulation only",
            "optimized_state": "10x320 actuation-conditioned queries before decoder",
            "fixed_during_inversion": [
                "pull length",
                "ten commanded angles",
                "encoder memory",
                "all network weights",
            ],
            "observations": [
                "measured terminal 3D position",
                "measured terminal unit direction",
            ],
            "intermediate_disk_measurements_used_by_optimizer": False,
            "configuration_selection": (
                "P90 all-disk position error on simulation validation subset only"
            ),
            "selected_config": asdict(chosen),
        },
        "simulation_validation_selection": {
            "sample_count": len(selected_validation),
            "sample_indices": selected_validation.tolist(),
            "candidates": selection_results,
        },
        "simulation_test": {
            "sample_count": len(selected_test),
            "sample_indices": selected_test.tolist(),
            "metrics": simulation_metrics,
        },
        "physical_0429": {
            "sample_count": len(physical["pulls"]),
            "record_ids": physical_raw["record_ids"],
            "metrics": physical_metrics,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        simulation_truth_cm=simulation_test["truth"],
        simulation_prior_cm=simulation_result["prior_shape_cm"],
        simulation_estimated_cm=simulation_result["estimated_shape_cm"],
        physical_truth_cm=physical["truth"],
        physical_prior_cm=physical_result["prior_shape_cm"],
        physical_estimated_cm=physical_result["estimated_shape_cm"],
        physical_record_ids=np.asarray(physical_raw["record_ids"]),
    )
    for label, block in (
        ("simulation", simulation_metrics),
        ("0429", physical_metrics),
    ):
        score = block["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{label}: mean={score['mean']:.4f} mm, P90={score['p90']:.4f} mm, "
            f"max={score['max']:.4f} mm, <=5.4={score['fraction_le_target']:.4f}",
            flush=True,
        )
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
