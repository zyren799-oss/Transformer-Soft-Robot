#!/usr/bin/env python3
"""Evaluate post-input hidden-token inversion on the UIUC/Gatech release.

The commanded pull and disk angles are encoded once.  Optimization starts at
the first hidden representation after the input projection, so gradients do
not update or pass back to the physical controls.  The remaining frozen
Transformer encoder and output heads decode the corrected hidden tokens into a
complete shape and a terminal direction.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_CHECKPOINT,
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from estimate_state_from_tip_pose import (
    DEFAULT_CHECKPOINT as DEFAULT_NEW_CHECKPOINT,
    EstimatorConfig,
    TipPoseGradientStateEstimator,
    angular_error_deg,
)
from validate_uiuc_gatech_tip_pose import (
    DEFAULT_DATASET,
    model_angles,
    parse_matlab_release,
    summary,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "post_input_latent_inversion_uiuc_gatech.json"


@dataclass(frozen=True)
class LatentConfig:
    name: str
    steps: int
    learning_rate: float
    max_hidden_offset: float
    latent_weight: float
    chain_smoothness_weight: float
    output_prior_weight: float
    tip_position_sigma_cm: float = 0.10
    tip_orientation_sigma_deg: float = 3.0


CONFIGS = (
    LatentConfig("offset_0p05", 300, 0.05, 0.05, 0.10, 0.10, 0.02),
    LatentConfig("offset_0p10", 300, 0.05, 0.10, 0.10, 0.10, 0.02),
    LatentConfig("offset_0p15", 300, 0.05, 0.15, 0.10, 0.10, 0.02),
    LatentConfig("offset_0p20", 300, 0.05, 0.20, 0.10, 0.10, 0.02),
    LatentConfig("conservative", 300, 0.05, 0.25, 0.10, 0.10, 0.02),
    LatentConfig("balanced", 300, 0.05, 0.50, 0.10, 0.10, 0.02),
    LatentConfig("loose", 300, 0.05, 1.00, 0.02, 0.05, 0.00),
)


class HiddenAdapter(Protocol):
    device: torch.device

    def initial_hidden(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor: ...

    def decode(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


class NewHiddenAdapter:
    def __init__(
        self,
        estimator: TipPoseGradientStateEstimator,
        latent_depth: int = 0,
    ) -> None:
        self.estimator = estimator
        self.device = estimator.device
        self.latent_depth = int(latent_depth)
        if not 0 <= self.latent_depth <= len(estimator.model.encoder.layers):
            raise ValueError("latent_depth is outside the Transformer encoder")

    def initial_hidden(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        model = self.estimator.model
        tokens = self.estimator.build_tokens(pull_m, angles_deg)
        hidden = model.input_projection(tokens) + model.position_embedding
        for layer in model.encoder.layers[: self.latent_depth]:
            hidden = layer(hidden)
        return hidden

    def decode(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.estimator.model
        encoded = hidden
        for layer in model.encoder.layers[self.latent_depth :]:
            encoded = layer(encoded)
        if model.encoder.norm is not None:
            encoded = model.encoder.norm(encoded)
        segment_normalized = model.segment_head(encoded[:, 1:, :])
        segments_cm = (
            segment_normalized * model.segment_std_cm + model.segment_mean_cm
        )
        positions_cm = torch.cumsum(segments_cm, dim=1)
        orientation = F.normalize(
            model.orientation_head(encoded[:, -1, :]), dim=-1
        )
        return positions_cm, orientation


class LegacyHiddenAdapter:
    def __init__(
        self,
        estimator: LegacyTipPoseGradientStateEstimator,
        latent_depth: int = 0,
    ) -> None:
        self.estimator = estimator
        self.device = estimator.device
        self.latent_depth = int(latent_depth)
        if not 0 <= self.latent_depth <= len(estimator.model.encoder.layers):
            raise ValueError("latent_depth is outside the Transformer encoder")

    def initial_hidden(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        model = self.estimator.model
        tokens = self.estimator.build_tokens(pull_m, angles_deg)
        hidden = model.in_proj(tokens) + model.pos_embed[:, : tokens.shape[1]]
        for layer in model.encoder.layers[: self.latent_depth]:
            hidden = layer(hidden)
        return hidden

    def decode(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        estimator = self.estimator
        model = estimator.model
        encoded = hidden
        for layer in model.encoder.layers[self.latent_depth :]:
            encoded = layer(encoded)
        if model.encoder.norm is not None:
            encoded = model.encoder.norm(encoded)
        normalized_disks = model.token_head(encoded)[:, 1:, :]
        disks_cm = normalized_disks * estimator.y_std + estimator.y_mean
        if model.orientation_head is None:
            orientation = disks_cm[:, -1] - disks_cm[:, -2]
        else:
            pooled = (
                encoded.mean(dim=1)
                if model.readout_token == "mean"
                else encoded[:, -1]
            )
            normalized_orientation = model.orientation_head(pooled)
            orientation = (
                normalized_orientation * estimator.ori_std + estimator.ori_mean
            )
        return disks_cm, F.normalize(orientation, dim=-1)


def invert_hidden(
    adapter: HiddenAdapter,
    pulls: np.ndarray,
    angles: np.ndarray,
    measured_tip_cm: np.ndarray,
    measured_direction: np.ndarray,
    config: LatentConfig,
) -> dict:
    device = adapter.device
    pull_t = torch.as_tensor(pulls, dtype=torch.float32, device=device)
    angle_t = torch.as_tensor(angles, dtype=torch.float32, device=device)
    tip_t = torch.as_tensor(measured_tip_cm, dtype=torch.float32, device=device)
    direction_t = F.normalize(
        torch.as_tensor(measured_direction, dtype=torch.float32, device=device), dim=1
    )
    with torch.no_grad():
        initial = adapter.initial_hidden(pull_t, angle_t)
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
        position_loss = (
            (shape[:, -1] - tip_t) / config.tip_position_sigma_cm
        ).square().sum(dim=1)
        dot = (direction * direction_t).sum(dim=1).clamp(-1.0, 1.0)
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
        loss = (
            position_loss
            + orientation_loss
            + latent_loss
            + chain_smoothness
            + output_prior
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
        shape, direction = adapter.decode(initial + correction)
        tip_error_mm = torch.linalg.vector_norm(
            shape[:, -1] - tip_t, dim=1
        ) * 10.0
        direction_error_deg = angular_error_deg(direction, direction_t)
        normalized_abs = (correction / config.max_hidden_offset).abs()
    return {
        "prior_shape_cm": prior_shape.cpu().numpy(),
        "prior_direction": prior_direction.cpu().numpy(),
        "prior_direction_error_deg": angular_error_deg(
            prior_direction, direction_t
        ).cpu().numpy(),
        "estimated_shape_cm": shape.cpu().numpy(),
        "estimated_direction": direction.cpu().numpy(),
        "estimated_direction_error_deg": direction_error_deg.cpu().numpy(),
        "tip_position_error_mm": tip_error_mm.cpu().numpy(),
        "runtime_seconds": runtime,
        "absolute_normalized_hidden_correction": normalized_abs.cpu().numpy(),
    }


def evaluate(
    adapter: HiddenAdapter,
    pulls: np.ndarray,
    angles: np.ndarray,
    truth: np.ndarray,
    measured_direction: np.ndarray,
    config: LatentConfig,
) -> dict:
    result = invert_hidden(
        adapter,
        pulls,
        angles,
        truth[:, -1],
        measured_direction,
        config,
    )
    correction = result["absolute_normalized_hidden_correction"].reshape(-1)
    return {
        "config": asdict(config),
        "prior_shape": shape_metrics(result["prior_shape_cm"], truth),
        "estimated_shape": shape_metrics(result["estimated_shape_cm"], truth),
        "prior_orientation_error_deg": summary(
            result["prior_direction_error_deg"]
        ),
        "estimated_orientation_error_deg": summary(
            result["estimated_direction_error_deg"]
        ),
        "hidden_correction": {
            "absolute_normalized": summary(correction),
            "fraction_at_99pct_bound": float(np.mean(correction >= 0.99)),
        },
        "runtime_seconds": float(result["runtime_seconds"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--new-checkpoint", type=Path, default=DEFAULT_NEW_CHECKPOINT)
    parser.add_argument("--legacy-checkpoint", type=Path, default=DEFAULT_LEGACY_CHECKPOINT)
    parser.add_argument(
        "--legacy-position-checkpoint",
        type=Path,
        default=DEFAULT_LEGACY_POSITION_CHECKPOINT,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = parse_matlab_release(args.dataset)
    selected = [
        record
        for record in records
        if record.has_direction and record.group in {"567_90", "91011_90"}
    ]
    if len(selected) != 8:
        raise ValueError(f"expected 8 strictly compatible pose records, got {len(selected)}")
    pulls = np.asarray([[record.pull_m] for record in selected], dtype=np.float32)
    angles = np.stack([model_angles(record) for record in selected])
    truth = np.stack([record.points_cm[1:] for record in selected])
    measured_direction = np.stack([record.tip_direction for record in selected])
    base_config = EstimatorConfig(steps=1)
    new_adapter = NewHiddenAdapter(
        TipPoseGradientStateEstimator(
            args.new_checkpoint, device=args.device, config=base_config
        )
    )
    legacy_position_adapter = LegacyHiddenAdapter(
        LegacyTipPoseGradientStateEstimator(
            args.legacy_position_checkpoint,
            device=args.device,
            config=base_config,
        )
    )
    legacy_pose_adapter = LegacyHiddenAdapter(
        LegacyTipPoseGradientStateEstimator(
            args.legacy_checkpoint,
            device=args.device,
            config=base_config,
        )
    )
    adapters = {
        "new_cosserat_transformer": new_adapter,
        "legacy_position_only_transformer_with_terminal_chord": legacy_position_adapter,
        "legacy_position_and_orientation_transformer": legacy_pose_adapter,
    }
    results: dict[str, dict] = {}
    for model_name, adapter in adapters.items():
        candidates = [
            evaluate(
                adapter, pulls, angles, truth, measured_direction, config
            )
            for config in CONFIGS
        ]
        best_index = int(
            np.argmin(
                [
                    item["estimated_shape"]["all_disks_error_mm"]["p90"]
                    for item in candidates
                ]
            )
        )
        results[model_name] = {
            "selection_note": (
                "exploratory best P90 on the same eight real records; "
                "not an unbiased held-out model selection"
            ),
            "best_config_name": candidates[best_index]["config"]["name"],
            "best": candidates[best_index],
            "candidates": candidates,
        }
        metric = candidates[best_index]["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{model_name}: config={candidates[best_index]['config']['name']}, "
            f"mean={metric['mean']:.3f} mm, P90={metric['p90']:.3f} mm, "
            f"max={metric['max']:.3f} mm, <=5.4mm={metric['fraction_le_target']:.3f}"
        )
    report = {
        "protocol": {
            "dataset": str(args.dataset.resolve()),
            "method": "post-input-projection hidden-token inversion",
            "gradient_reaches_physical_controls": False,
            "physical_controls_held_fixed": True,
            "observations": ["terminal position", "terminal unit direction axis"],
            "intermediate_disks_used_by_optimizer": False,
            "strict_pose_records": 8,
            "strict_pose_matlab_indices": [r.matlab_index for r in selected],
            "target": "pooled moving-disk 3D position error P90 <= 5.4 mm",
            "angle_convention": "+90 degrees",
            "candidate_selection_is_exploratory_on_evaluation_data": True,
        },
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
