#!/usr/bin/env python3
"""Evaluate the parameter-matched MLP and its 11x320 state inversion."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare_legacy_transformer_uiuc_gatech import (
    LegacyTipPoseGradientStateEstimator,
)
from compare_post_input_latent_inversion_uiuc_gatech import CONFIGS, evaluate
from evaluate_large_transformer_real_datasets import load_0429
from evaluate_legacy_position_only_hidden_inversion import recreate_splits, select_subset
from estimate_state_from_tip_pose import EstimatorConfig, resolve_device
from parameter_matched_mlp import DeepParameterMatchedMLP, ParameterMatchedMLP
from train_static_shape_transformer import load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "models" / "parameter_matched_mlp_0930" / "parameter_matched_mlp.pt"
)
DEFAULT_0930_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "0930_legacy_transformer_orientation"
    / "forward_all_disks_orientation_transformer.pt"
)
DEFAULT_0930_REPORT = PROJECT_ROOT / "reports" / "0930_full_h0_adam_0429.json"
DEFAULT_SIM_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "parameter_matched_mlp_comparison.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--checkpoint-0930", type=Path, default=DEFAULT_0930_CHECKPOINT)
    parser.add_argument("--report-0930", type=Path, default=DEFAULT_0930_REPORT)
    parser.add_argument("--sim-csv", type=Path, default=DEFAULT_SIM_CSV)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS)
    parser.add_argument("--selection-samples", type=int, default=128)
    parser.add_argument("--simulation-test-samples", type=int, default=512)
    parser.add_argument("--sample-seed", type=int, default=20261002)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


class MLPStateEstimator:
    def __init__(self, checkpoint_path: Path, device: str) -> None:
        self.device = resolve_device(device)
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        model_class = (
            DeepParameterMatchedMLP
            if checkpoint.get("model_variant") == "deep_parameter_matched_resmlp_0930"
            else ParameterMatchedMLP
        )
        self.model = model_class(**checkpoint["model_config"]).to(self.device)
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

    def initial_hidden(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        return self.model.encode_state(self.build_tokens(pull_m, angles_deg))

    def decode(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized_disks, normalized_orientation = self.model.decode_state(hidden)
        disks = normalized_disks * self.y_std + self.y_mean
        orientation = (
            normalized_orientation * self.orientation_std + self.orientation_mean
        )
        return disks, F.normalize(orientation, dim=1)


def fixed_config(name: str):
    return next(config for config in CONFIGS if config.name == name)


def compact_score(result: dict) -> float:
    return float(result["estimated_shape"]["all_disks_error_mm"]["p90"])


def benchmark(callable_forward, device: torch.device, iterations: int = 1000) -> dict:
    with torch.no_grad():
        for _ in range(100):
            callable_forward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(iterations):
            callable_forward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return {
        "iterations": iterations,
        "total_seconds": elapsed,
        "milliseconds_per_sample": 1000.0 * elapsed / iterations,
        "frequency_hz": iterations / elapsed,
    }


def main() -> None:
    args = parse_args()
    estimator = MLPStateEstimator(args.checkpoint, args.device)
    simulation = load_dataset(args.sim_csv)
    _, validation_indices, test_indices = recreate_splits(len(simulation.lact_m), 42)
    rng = np.random.default_rng(args.sample_seed)
    validation_indices = select_subset(
        validation_indices, args.selection_samples, rng
    )
    test_indices = select_subset(
        test_indices, args.simulation_test_samples, rng
    )

    def sim_arrays(indices: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "pulls": simulation.lact_m[indices],
            "angles": simulation.angles_deg[indices],
            "truth": simulation.positions_cm[indices],
            "directions": simulation.orientations[indices],
        }

    validation = sim_arrays(validation_indices)
    simulation_candidates = [
        {
            "config": asdict(config),
            "metrics": evaluate(
                estimator,
                validation["pulls"],
                validation["angles"],
                validation["truth"],
                validation["directions"],
                config,
            ),
        }
        for config in CONFIGS
    ]
    simulation_selected = min(
        simulation_candidates, key=lambda item: compact_score(item["metrics"])
    )
    selected_config = fixed_config(simulation_selected["config"]["name"])
    test = sim_arrays(test_indices)
    simulation_test = evaluate(
        estimator,
        test["pulls"],
        test["angles"],
        test["truth"],
        test["directions"],
        selected_config,
    )

    physical_raw = load_0429(args.data_0429_root, args.orientation_utils)
    physical = {
        key: np.asarray(physical_raw[key])
        for key in ("pulls", "angles", "truth", "directions")
    }
    physical_candidates = [
        {
            "config": asdict(config),
            "metrics": evaluate(
                estimator,
                physical["pulls"],
                physical["angles"],
                physical["truth"],
                physical["directions"],
                config,
            ),
        }
        for config in CONFIGS
    ]
    fixed_same_as_0930 = next(
        item for item in physical_candidates if item["config"]["name"] == "offset_0p20"
    )
    frozen_sim_selected = next(
        item
        for item in physical_candidates
        if item["config"]["name"] == selected_config.name
    )
    exploratory_best = min(
        physical_candidates, key=lambda item: compact_score(item["metrics"])
    )

    single_pull = torch.tensor([[0.02]], dtype=torch.float32, device=estimator.device)
    single_angles = torch.zeros((1, 10), dtype=torch.float32, device=estimator.device)
    mlp_tokens = estimator.build_tokens(single_pull, single_angles)
    mlp_speed = benchmark(lambda: estimator.model(mlp_tokens), estimator.device)
    transformer = LegacyTipPoseGradientStateEstimator(
        args.checkpoint_0930,
        device=str(estimator.device),
        config=EstimatorConfig(steps=1),
    )
    transformer_tokens = transformer.build_tokens(single_pull, single_angles)
    transformer_speed = benchmark(
        lambda: transformer.model(transformer_tokens), transformer.device
    )

    forward_metrics = json.loads(
        (args.checkpoint.parent / "test_metrics.json").read_text(encoding="utf-8")
    )
    baseline = json.loads(args.report_0930.read_text(encoding="utf-8"))
    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "training": "simulation only",
            "parameter_matching": {
                "mlp": forward_metrics["parameter_count"],
                "0930": forward_metrics["reference_0930_parameter_count"],
                "difference_fraction": forward_metrics["parameter_difference_fraction"],
            },
            "same_input_features_scalers_split_outputs_and_losses_as_0930": True,
            "optimized_state": "post-token-projection H0 [sample,11,320]",
            "observations": ["terminal 3D position", "terminal unit direction"],
            "intermediate_disks_used_by_gradient": False,
        },
        "simulation_forward_test": forward_metrics["test"],
        "single_sample_forward_benchmark": {
            "device": str(estimator.device),
            "mlp": mlp_speed,
            "transformer_0930": transformer_speed,
        },
        "simulation_state_selection": {
            "validation_sample_count": len(validation_indices),
            "selected_config": asdict(selected_config),
            "candidates": simulation_candidates,
            "test_sample_count": len(test_indices),
            "selected_config_test_metrics": simulation_test,
        },
        "physical_0429": {
            "sample_count": len(physical["pulls"]),
            "same_config_as_reported_0930": fixed_same_as_0930,
            "simulation_selected_config": frozen_sim_selected,
            "exploratory_best_not_independent_validation": exploratory_best,
            "all_candidates": physical_candidates,
        },
        "reported_0930_baseline": baseline,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for label, block in (
        ("same-config", fixed_same_as_0930),
        ("sim-selected", frozen_sim_selected),
        ("exploratory", exploratory_best),
    ):
        score = block["metrics"]["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{label}: config={block['config']['name']} mean={score['mean']:.4f} "
            f"P90={score['p90']:.4f} max={score['max']:.4f} "
            f"<=5.4={score['fraction_le_target']:.4f}",
            flush=True,
        )
    print(
        f"speed: MLP={mlp_speed['frequency_hz']:.1f} Hz; "
        f"0930={transformer_speed['frequency_hz']:.1f} Hz",
        flush=True,
    )
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
