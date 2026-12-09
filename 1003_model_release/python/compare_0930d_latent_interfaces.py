#!/usr/bin/env python3
"""Compare 0930-D state-inversion interfaces on simulation and 0429.

The 0429 sweeps are explicitly diagnostic (not independent model selection).
The report separately freezes an Encoder-2 configuration selected using a
deterministically perturbed simulation validation subset.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare_post_input_latent_inversion_uiuc_gatech import CONFIGS, evaluate
from evaluate_0930d_query_inversion import (
    DEFAULT_CHECKPOINT,
    DEFAULT_SIM_CSV,
    DecoderQueryEstimator,
    run_dataset,
)
from evaluate_large_transformer_real_datasets import load_0429
from evaluate_legacy_position_only_hidden_inversion import recreate_splits, select_subset
from train_static_shape_transformer import load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "0930d_latent_interface_comparison.json"
DEFAULT_BASELINE = PROJECT_ROOT / "reports" / "0930_full_h0_adam_0429.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sim-csv", type=Path, default=DEFAULT_SIM_CSV)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


class EncoderStateAdapter:
    def __init__(
        self, estimator: DecoderQueryEstimator, *, depth: int, label: str
    ) -> None:
        self.estimator = estimator
        self.device = estimator.device
        self.depth = depth
        self.label = label

    def initial_hidden(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        model = self.estimator.model
        tokens = self.estimator.build_tokens(pull_m, angles_deg)
        hidden = model.in_proj(tokens) + model.pos_embed[:, : tokens.shape[1]]
        for layer in model.encoder.layers[: self.depth]:
            hidden = layer(hidden)
        return hidden

    def decode(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        estimator = self.estimator
        model = estimator.model
        memory = hidden
        for layer in model.encoder.layers[self.depth :]:
            memory = layer(memory)
        if model.encoder.norm is not None:
            memory = model.encoder.norm(memory)
        queries = model.make_initial_queries(memory)
        normalized_disks, normalized_orientation, _ = model.decode_queries(
            queries, memory
        )
        disks = normalized_disks * estimator.y_std + estimator.y_mean
        orientation = (
            normalized_orientation * estimator.orientation_std
            + estimator.orientation_mean
        )
        return disks, F.normalize(orientation, dim=1)


class MemoryStateAdapter:
    def __init__(self, estimator: DecoderQueryEstimator) -> None:
        self.estimator = estimator
        self.device = estimator.device

    def initial_hidden(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        return self.estimator.model.encode(
            self.estimator.build_tokens(pull_m, angles_deg)
        )

    def decode(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        estimator = self.estimator
        model = estimator.model
        queries = model.make_initial_queries(memory)
        normalized_disks, normalized_orientation, _ = model.decode_queries(
            queries, memory
        )
        disks = normalized_disks * estimator.y_std + estimator.y_mean
        orientation = (
            normalized_orientation * estimator.orientation_std
            + estimator.orientation_mean
        )
        return disks, F.normalize(orientation, dim=1)


def score(block: dict) -> float:
    return float(block["estimated_shape"]["all_disks_error_mm"]["p90"])


def compact_candidate(config, result: dict) -> dict:
    return {"config": asdict(config), "metrics": result}


def best_candidate(candidates: list[dict]) -> dict:
    return min(candidates, key=lambda item: score(item["metrics"]))


def main() -> None:
    args = parse_args()
    estimator = DecoderQueryEstimator(args.checkpoint, args.device)
    physical_raw = load_0429(args.data_0429_root, args.orientation_utils)
    physical = {
        key: np.asarray(physical_raw[key])
        for key in ("pulls", "angles", "truth", "directions")
    }

    interfaces: dict[str, dict] = {}
    adapters = {
        "encoder_input_h0_11x320": EncoderStateAdapter(
            estimator, depth=0, label="H0"
        ),
        "after_encoder_layer2_11x320": EncoderStateAdapter(
            estimator, depth=2, label="Encoder-2"
        ),
        "encoder_memory_before_decoder_11x320": MemoryStateAdapter(estimator),
    }
    for name, adapter in adapters.items():
        candidates = [
            compact_candidate(
                config,
                evaluate(
                    adapter,
                    physical["pulls"],
                    physical["angles"],
                    physical["truth"],
                    physical["directions"],
                    config,
                ),
            )
            for config in CONFIGS
        ]
        interfaces[name] = {
            "0429_sensitivity_is_not_independent_validation": True,
            "exploratory_best": best_candidate(candidates),
            "candidates": candidates,
        }
        print(
            name,
            interfaces[name]["exploratory_best"]["config"]["name"],
            score(interfaces[name]["exploratory_best"]["metrics"]),
            flush=True,
        )

    query_candidates: list[dict] = []
    for config in CONFIGS:
        _, result = run_dataset(estimator, physical, config)
        # Align the key names with compare_post_input_latent_inversion.evaluate.
        aligned = {
            "config": asdict(config),
            "prior_shape": result["direct_forward_shape"],
            "estimated_shape": result["estimated_shape"],
            "prior_orientation_error_deg": result[
                "direct_forward_orientation_error_deg"
            ],
            "estimated_orientation_error_deg": result[
                "estimated_orientation_residual_deg"
            ],
            "hidden_correction": result["query_correction"],
            "runtime_seconds": result["runtime_seconds"],
        }
        query_candidates.append({"config": asdict(config), "metrics": aligned})
    interfaces["dedicated_queries_before_decoder_10x320"] = {
        "0429_sensitivity_is_not_independent_validation": True,
        "exploratory_best": best_candidate(query_candidates),
        "candidates": query_candidates,
    }

    # Simulation-only robust selection.  The corruption magnitudes are fixed,
    # declared, and reproducible; no 0429 value enters this selection.
    simulation = load_dataset(args.sim_csv)
    _, validation_indices, _ = recreate_splits(len(simulation.lact_m), 42)
    rng = np.random.default_rng(20260930)
    selected = select_subset(validation_indices, 128, rng)
    perturbed_pulls = np.clip(
        simulation.lact_m[selected]
        + rng.normal(0.0, 0.002, (len(selected), 1)),
        0.0,
        0.04,
    ).astype(np.float32)
    perturbed_angles = np.clip(
        simulation.angles_deg[selected]
        + rng.normal(0.0, 5.0, (len(selected), 10)),
        -180.0,
        180.0,
    ).astype(np.float32)
    encoder2 = adapters["after_encoder_layer2_11x320"]
    robust_candidates = [
        compact_candidate(
            config,
            evaluate(
                encoder2,
                perturbed_pulls,
                perturbed_angles,
                simulation.positions_cm[selected],
                simulation.orientations[selected],
                config,
            ),
        )
        for config in CONFIGS
    ]
    robust_selected = best_candidate(robust_candidates)
    selected_name = robust_selected["config"]["name"]
    frozen_0429 = next(
        item
        for item in interfaces["after_encoder_layer2_11x320"]["candidates"]
        if item["config"]["name"] == selected_name
    )

    baseline = None
    if args.baseline_report.exists():
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    forward_metrics_path = args.checkpoint.parent / "test_metrics.json"
    forward_metrics = json.loads(forward_metrics_path.read_text(encoding="utf-8"))
    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "network_training": "old-physics simulation CSV only",
            "observations_for_inversion": [
                "terminal 3D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_by_gradient": False,
            "simulation_robustness_selection": {
                "split": "128 samples from seed-42 validation split",
                "seed": 20260930,
                "input_corruption": {
                    "pull_gaussian_sigma_mm": 2.0,
                    "angle_gaussian_sigma_deg": 5.0,
                    "pull_clip_m": [0.0, 0.04],
                    "angle_clip_deg": [-180.0, 180.0],
                },
                "criterion": "minimum pooled all-disk position P90",
            },
        },
        "simulation_forward_test": forward_metrics["test"],
        "simulation_robust_encoder2_selection": {
            "selected_config": robust_selected["config"],
            "selected_validation_result": robust_selected["metrics"],
            "candidates": robust_candidates,
        },
        "frozen_simulation_selected_encoder2_on_0429": frozen_0429,
        "0429_interface_diagnostics": interfaces,
        "reported_0930_baseline": baseline,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    frozen_score = frozen_0429["metrics"]["estimated_shape"]["all_disks_error_mm"]
    print(
        f"simulation-selected Encoder-2 on 0429: mean={frozen_score['mean']:.4f}, "
        f"P90={frozen_score['p90']:.4f}, max={frozen_score['max']:.4f}",
        flush=True,
    )
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
