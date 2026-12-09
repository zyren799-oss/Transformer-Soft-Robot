#!/usr/bin/env python3
"""Simulation-selected full-state inversion for the length/direction model.

Only the terminal position and terminal unit direction enter the optimizer.
The commanded pull/angles, network weights, and all physical controls stay
fixed.  A bounded correction is applied directly to every value of the
dedicated ``11 x 128`` state layer; intermediate disks are opened only after
optimization for offline scoring.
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

from evaluate_large_transformer_real_datasets import load_0429, load_uiuc
from state_layer_length_direction_model import StateLayerLengthDirectionTransformer
from train_state_layer_length_direction_transformer import recreate_splits
from train_static_shape_transformer import build_input_tokens, load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)
from validate_uiuc_gatech_tip_pose import DEFAULT_DATASET as DEFAULT_UIUC_DATASET


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "state_layer_length_direction_old_data"
    / "state_layer_length_direction_transformer.pt"
)
DEFAULT_OLD_SIM_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_NEW_SIM_CSV = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv"
)
DEFAULT_NEW_SIM_SPLIT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer_large_voxel1mm"
    / "split_indices.npz"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "state_layer_length_direction_inversion.json"
)
TARGET_MM = 5.4


@dataclass(frozen=True)
class InversionConfig:
    name: str
    max_state_offset: float
    steps: int = 300
    learning_rate: float = 0.05
    state_weight: float = 0.10
    token_smoothness_weight: float = 0.10
    shape_prior_weight: float = 0.02
    tip_position_sigma_cm: float = 0.10
    tip_orientation_sigma_deg: float = 3.0


CONFIGS = tuple(
    InversionConfig(name, offset)
    for name, offset in (
        ("offset_0p01", 0.01),
        ("offset_0p02", 0.02),
        ("offset_0p05", 0.05),
        ("offset_0p10", 0.10),
        ("offset_0p15", 0.15),
        ("offset_0p20", 0.20),
        ("offset_0p25", 0.25),
        ("offset_0p50", 0.50),
        ("offset_1p00", 1.00),
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--old-sim-csv", type=Path, default=DEFAULT_OLD_SIM_CSV)
    parser.add_argument("--new-sim-csv", type=Path, default=DEFAULT_NEW_SIM_CSV)
    parser.add_argument("--new-sim-split", type=Path, default=DEFAULT_NEW_SIM_SPLIT)
    parser.add_argument("--uiuc-dataset", type=Path, default=DEFAULT_UIUC_DATASET)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--selection-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def shape_metrics(prediction_cm: np.ndarray, truth_cm: np.ndarray) -> dict:
    errors_mm = np.linalg.norm(prediction_cm - truth_cm, axis=-1) * 10.0
    return {
        "all_disks_error_mm": {
            **summary(errors_mm.reshape(-1)),
            "fraction_le_5p4mm": float(np.mean(errors_mm <= TARGET_MM)),
        },
        "tip_error_mm": summary(errors_mm[:, -1]),
        "per_disk_error_mm": {
            f"Disk{index + 1}": summary(errors_mm[:, index])
            for index in range(errors_mm.shape[1])
        },
    }


class StateInversionModel:
    def __init__(self, checkpoint_path: Path, device_name: str) -> None:
        self.device = torch.device(
            "cuda" if device_name == "auto" and torch.cuda.is_available()
            else device_name if device_name != "auto" else "cpu"
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model = StateLayerLengthDirectionTransformer(
            **checkpoint["model_config"]
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model.requires_grad_(False)
        self.input_mean = np.asarray(checkpoint["input_mean"], dtype=np.float32)
        self.input_std = np.asarray(checkpoint["input_std"], dtype=np.float32)

    def tokens(self, pulls: np.ndarray, angles: np.ndarray) -> torch.Tensor:
        raw = build_input_tokens(
            np.asarray(pulls, dtype=np.float32), np.asarray(angles, dtype=np.float32)
        )
        normalized = ((raw - self.input_mean) / self.input_std).astype(np.float32)
        return torch.from_numpy(normalized).to(self.device)


def angular_error(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    prediction = prediction / np.maximum(np.linalg.norm(prediction, axis=-1, keepdims=True), 1e-8)
    target = target / np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-8)
    return np.degrees(np.arccos(np.clip(np.sum(prediction * target, axis=-1), -1.0, 1.0)))


def invert_batch(
    wrapper: StateInversionModel,
    pulls: np.ndarray,
    angles: np.ndarray,
    measured_tip_cm: np.ndarray,
    measured_direction: np.ndarray,
    config: InversionConfig,
) -> dict[str, np.ndarray | float]:
    device = wrapper.device
    tokens = wrapper.tokens(pulls, angles)
    tip_target = torch.as_tensor(measured_tip_cm, dtype=torch.float32, device=device)
    direction_target = F.normalize(
        torch.as_tensor(measured_direction, dtype=torch.float32, device=device), dim=-1
    )
    with torch.no_grad():
        initial_state = wrapper.model.encode_state(tokens)
        prior = wrapper.model.decode_state(initial_state)
    initial_state = initial_state.detach()
    prior_shape = prior[0].detach()
    raw_delta = torch.zeros_like(initial_state, requires_grad=True)
    optimizer = torch.optim.Adam([raw_delta], lr=config.learning_rate)
    best_loss = torch.full((len(tokens),), float("inf"), device=device)
    best_delta = torch.zeros_like(raw_delta)
    chord_sigma = max(
        2.0 * math.sin(math.radians(config.tip_orientation_sigma_deg) / 2.0),
        1e-6,
    )
    start = time.perf_counter()
    for _ in range(config.steps):
        correction = config.max_state_offset * torch.tanh(raw_delta)
        decoded = wrapper.model.decode_state(initial_state + correction)
        shape, orientation = decoded[0], decoded[3]
        position_loss = (
            (shape[:, -1] - tip_target) / config.tip_position_sigma_cm
        ).square().sum(-1)
        dot = (orientation * direction_target).sum(-1).clamp(-1.0, 1.0)
        orientation_loss = 2.0 * (1.0 - dot) / (chord_sigma**2)
        state_loss = config.state_weight * (
            correction / config.max_state_offset
        ).square().mean((1, 2))
        token_smoothness = config.token_smoothness_weight * (
            (correction[:, 1:] - correction[:, :-1]) / config.max_state_offset
        ).square().mean((1, 2))
        shape_prior = config.shape_prior_weight * (
            shape - prior_shape
        ).square().mean((1, 2))
        loss = position_loss + orientation_loss + state_loss + token_smoothness + shape_prior
        with torch.no_grad():
            improved = loss < best_loss
            best_loss = torch.where(improved, loss, best_loss)
            best_delta[improved] = raw_delta[improved]
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_([raw_delta], 10.0)
        optimizer.step()

    # Include the final Adam update in the per-sample best-state comparison.
    with torch.no_grad():
        final_correction = config.max_state_offset * torch.tanh(raw_delta)
        final_decoded = wrapper.model.decode_state(initial_state + final_correction)
        final_shape, final_orientation = final_decoded[0], final_decoded[3]
        final_position = (
            (final_shape[:, -1] - tip_target) / config.tip_position_sigma_cm
        ).square().sum(-1)
        final_dot = (final_orientation * direction_target).sum(-1).clamp(-1.0, 1.0)
        final_orientation_loss = 2.0 * (1.0 - final_dot) / (chord_sigma**2)
        final_state = config.state_weight * (
            final_correction / config.max_state_offset
        ).square().mean((1, 2))
        final_smooth = config.token_smoothness_weight * (
            (final_correction[:, 1:] - final_correction[:, :-1])
            / config.max_state_offset
        ).square().mean((1, 2))
        final_prior = config.shape_prior_weight * (
            final_shape - prior_shape
        ).square().mean((1, 2))
        final_loss = final_position + final_orientation_loss + final_state + final_smooth + final_prior
        improved = final_loss < best_loss
        best_delta[improved] = raw_delta[improved]
        correction = config.max_state_offset * torch.tanh(best_delta)
        estimated = wrapper.model.decode_state(initial_state + correction)
    return {
        "prior_shape_cm": prior[0].cpu().numpy(),
        "prior_orientation": prior[3].cpu().numpy(),
        "estimated_shape_cm": estimated[0].cpu().numpy(),
        "estimated_orientation": estimated[3].cpu().numpy(),
        "estimated_lengths_cm": estimated[1].cpu().numpy(),
        "normalized_abs_correction": (
            correction / config.max_state_offset
        ).abs().cpu().numpy(),
        "runtime_seconds": time.perf_counter() - start,
    }


def evaluate(
    wrapper: StateInversionModel,
    arrays: dict,
    config: InversionConfig,
    batch_size: int,
) -> dict:
    accumulated: dict[str, list[np.ndarray]] = {
        "prior_shape_cm": [],
        "prior_orientation": [],
        "estimated_shape_cm": [],
        "estimated_orientation": [],
        "estimated_lengths_cm": [],
        "normalized_abs_correction": [],
    }
    runtime = 0.0
    for start in range(0, len(arrays["pulls"]), batch_size):
        stop = min(start + batch_size, len(arrays["pulls"]))
        result = invert_batch(
            wrapper,
            arrays["pulls"][start:stop],
            arrays["angles"][start:stop],
            arrays["truth"][start:stop, -1],
            arrays["directions"][start:stop],
            config,
        )
        runtime += float(result.pop("runtime_seconds"))
        for key, value in result.items():
            assert isinstance(value, np.ndarray)
            accumulated[key].append(value)
    combined = {key: np.concatenate(value) for key, value in accumulated.items()}
    correction_values = combined["normalized_abs_correction"].reshape(-1)
    return {
        "config": asdict(config),
        "direct_forward": {
            "shape": shape_metrics(combined["prior_shape_cm"], arrays["truth"]),
            "orientation_error_deg": summary(
                angular_error(combined["prior_orientation"], arrays["directions"])
            ),
        },
        "state_inversion": {
            "shape": shape_metrics(combined["estimated_shape_cm"], arrays["truth"]),
            "orientation_error_deg": summary(
                angular_error(combined["estimated_orientation"], arrays["directions"])
            ),
            "state_correction": {
                "absolute_normalized": summary(correction_values),
                "fraction_at_99pct_bound": float(np.mean(correction_values >= 0.99)),
            },
            "predicted_segment_length_cm": summary(combined["estimated_lengths_cm"]),
            "hard_length_bound_satisfied": bool(
                combined["estimated_lengths_cm"].max()
                <= wrapper.model.max_segment_length_cm + 1e-6
            ),
            "runtime_seconds": runtime,
        },
    }


def subset(data, indices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "pulls": data.lact_m[indices],
        "angles": data.angles_deg[indices],
        "truth": data.positions_cm[indices],
        "directions": data.orientations[indices],
    }


def choose(source: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if count >= len(source):
        return source.copy()
    return rng.choice(source, size=count, replace=False)


def p90(result: dict) -> float:
    return float(result["state_inversion"]["shape"]["all_disks_error_mm"]["p90"])


def line(label: str, result: dict) -> str:
    direct = result["direct_forward"]["shape"]["all_disks_error_mm"]
    inverse = result["state_inversion"]["shape"]["all_disks_error_mm"]
    return (
        f"{label}: mean {direct['mean']:.3f}->{inverse['mean']:.3f} mm, "
        f"P90 {direct['p90']:.3f}->{inverse['p90']:.3f} mm, "
        f"max {direct['max']:.3f}->{inverse['max']:.3f} mm, "
        f"<=5.4 mm {direct['fraction_le_5p4mm']:.3f}->{inverse['fraction_le_5p4mm']:.3f}"
    )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    wrapper = StateInversionModel(args.checkpoint, args.device)

    old_data = load_dataset(args.old_sim_csv)
    _, old_validation, old_test = recreate_splits(len(old_data.lact_m), 42)
    selection_indices = choose(old_validation, args.selection_samples, rng)
    test_indices = choose(old_test, args.test_samples, rng)
    selection_arrays = subset(old_data, selection_indices)

    new_data = load_dataset(args.new_sim_csv)
    new_split = np.load(args.new_sim_split)
    new_selection_indices = choose(
        new_split["validation_indices"], args.selection_samples, rng
    )
    new_selection_arrays = subset(new_data, new_selection_indices)

    candidates = []
    for config in CONFIGS:
        old_result = evaluate(wrapper, selection_arrays, config, args.batch_size)
        new_result = evaluate(wrapper, new_selection_arrays, config, args.batch_size)
        candidates.append(
            {
                "config": asdict(config),
                "old_physics_validation": old_result,
                "new_physics_validation": new_result,
                "old_p90_mm": p90(old_result),
                "new_p90_mm": p90(new_result),
                "old_p90_le_5p4mm": p90(old_result) <= TARGET_MM,
            }
        )
        print(
            f"Select {config.name}: old P90={p90(old_result):.3f} mm, "
            f"new P90={p90(new_result):.3f} mm",
            flush=True,
        )
    eligible = [
        index
        for index, candidate in enumerate(candidates)
        if candidate["old_p90_le_5p4mm"]
    ]
    if not eligible:
        raise RuntimeError("no inversion setting preserved the 5.4 mm old-domain target")
    best_index = min(
        eligible,
        key=lambda index: (
            candidates[index]["new_p90_mm"], candidates[index]["old_p90_mm"]
        ),
    )
    selected = CONFIGS[best_index]
    print(f"Frozen config: {selected.name}", flush=True)

    old_test_result = evaluate(
        wrapper, subset(old_data, test_indices), selected, args.batch_size
    )
    print(line("Old-physics simulation", old_test_result), flush=True)

    new_indices = choose(new_split["test_indices"], args.test_samples, rng)
    new_test_result = evaluate(
        wrapper, subset(new_data, new_indices), selected, args.batch_size
    )
    print(line("New-physics simulation", new_test_result), flush=True)

    uiuc_arrays = load_uiuc(args.uiuc_dataset)
    uiuc_result = evaluate(wrapper, uiuc_arrays, selected, args.batch_size)
    print(line("UIUC/Gatech real", uiuc_result), flush=True)
    data_0429 = load_0429(args.data_0429_root, args.orientation_utils)
    result_0429 = evaluate(wrapper, data_0429, selected, args.batch_size)
    print(line("0429 real", result_0429), flush=True)

    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "training_data": "old-physics tabular simulation CSV only",
            "fresh_simulator_calls": False,
            "configuration_selection_data": (
                "old- and new-physics simulation validation subsets only"
            ),
            "real_data_used_for_training_or_selection": False,
            "observations_used_by_optimizer": [
                "terminal 3-D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_offline_scoring": True,
            "physical_controls_held_fixed": True,
            "network_weights_held_fixed": True,
            "optimized_variable": "complete dedicated state layer [sample, 11, 128]",
            "target": f"pooled moving-disk position P90 <= {TARGET_MM} mm",
            "selection_samples": len(selection_indices),
            "new_physics_selection_samples": len(new_selection_indices),
            "old_test_samples": len(test_indices),
            "new_test_samples": len(new_indices),
            "seed": args.seed,
        },
        "selection": {
            "selected_config": asdict(selected),
            "candidates": candidates,
        },
        "frozen_evaluation": {
            "old_physics_simulation": old_test_result,
            "new_physics_simulation": new_test_result,
            "uiuc_gatech_real": {
                "num_cases": len(uiuc_arrays["pulls"]),
                "record_ids": uiuc_arrays["record_ids"],
                **uiuc_result,
            },
            "0429_real": {
                "num_cases": len(data_0429["pulls"]),
                "record_ids": data_0429["record_ids"],
                **result_0429,
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
