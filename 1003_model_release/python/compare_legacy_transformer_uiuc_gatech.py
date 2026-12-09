#!/usr/bin/env python3
"""Compare the legacy and new static Transformers on the UIUC/Gatech release.

Both frozen forward models are evaluated on the same compatible commands.  On
the eight records with a released terminal direction, the same bounded
tip-position + tip-direction gradient inversion is then applied to each model.
Intermediate disk positions are never used by the optimizer; they are used
only for offline scoring after the inverse estimate has finished.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from estimate_state_from_tip_pose import (
    DEFAULT_CHECKPOINT as DEFAULT_NEW_CHECKPOINT,
    EstimatorConfig,
    TipPoseGradientStateEstimator,
    angular_error_deg,
    resolve_device,
)
from validate_uiuc_gatech_tip_pose import (
    DEFAULT_DATASET,
    model_angles,
    parse_matlab_release,
    summary,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEGACY_CHECKPOINT = (
    PROJECT_ROOT
    / "models/legacy_all_disks_orientation/forward_all_disks_orientation_transformer.pt"
)
DEFAULT_LEGACY_POSITION_CHECKPOINT = (
    PROJECT_ROOT
    / "models/legacy_all_disks_position/forward_all_disks_transformer.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "legacy_vs_new_uiuc_gatech.json"
TARGET_ERROR_MM = 5.4


class LegacyForwardOutput(NamedTuple):
    disks: torch.Tensor
    orientation: Optional[torch.Tensor] = None
    chain_loss: Optional[torch.Tensor] = None


class LegacyDiskPositionTransformer(nn.Module):
    """Architecture stored in the historical all-disks+orientation checkpoint."""

    def __init__(
        self,
        *,
        in_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        ff_dim: int,
        dropout: float,
        seq_len: int,
        predict_orientation: bool,
        readout_token: str,
        chain_koopman: bool,
        chain_koopman_dim: int,
    ) -> None:
        super().__init__()
        self.predict_orientation = bool(predict_orientation)
        self.readout_token = readout_token
        self.chain_koopman = bool(chain_koopman)
        self.chain_koopman_dim = int(chain_koopman_dim)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.token_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )
        self.orientation_head: Optional[nn.Sequential] = None
        if self.predict_orientation:
            self.orientation_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 3),
            )
        self.chain_proj: Optional[nn.Linear] = None
        self.chain_K: Optional[nn.Linear] = None
        if self.chain_koopman:
            self.chain_proj = nn.Linear(d_model, self.chain_koopman_dim)
            self.chain_K = nn.Linear(
                self.chain_koopman_dim, self.chain_koopman_dim, bias=False
            )

    def forward(self, tokens: torch.Tensor) -> LegacyForwardOutput:
        hidden = self.encoder(self.in_proj(tokens) + self.pos_embed[:, : tokens.shape[1]])
        disks = self.token_head(hidden)[:, 1:, :]
        pooled = hidden.mean(dim=1) if self.readout_token == "mean" else hidden[:, -1]
        orientation = (
            self.orientation_head(pooled)
            if self.orientation_head is not None
            else None
        )
        return LegacyForwardOutput(disks=disks, orientation=orientation)


class LegacyTipPoseGradientStateEstimator(TipPoseGradientStateEstimator):
    """Use the common inverse objective with the frozen historical model."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        device: str,
        config: EstimatorConfig,
    ) -> None:
        self.device = resolve_device(device)
        self.config = config
        self.checkpoint_path = Path(checkpoint_path).resolve()
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        model_config = checkpoint["model_config"]
        self.token_mode = str(model_config.get("token_mode", "legacy"))
        if self.token_mode not in {"legacy", "next_angle_delta"}:
            raise ValueError(f"unsupported checkpoint token mode: {self.token_mode}")
        self.model = LegacyDiskPositionTransformer(
            in_dim=int(model_config["in_dim"]),
            d_model=int(model_config["d_model"]),
            nhead=int(model_config["nhead"]),
            num_layers=int(model_config["num_layers"]),
            ff_dim=int(model_config["ff_dim"]),
            dropout=float(model_config["dropout"]),
            seq_len=int(model_config["seq_len"]),
            predict_orientation=bool(model_config.get("predict_orientation", False)),
            readout_token=str(model_config.get("readout_token", "last")),
            chain_koopman=bool(model_config.get("chain_koopman", False)),
            chain_koopman_dim=int(model_config.get("chain_koopman_dim", 64)),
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
        self.has_orientation_head = bool(
            model_config.get("predict_orientation", False)
        )
        if self.has_orientation_head:
            self.ori_mean = torch.as_tensor(
                checkpoint["ori_scaler_mean"], dtype=torch.float32, device=self.device
            ).view(1, 3)
            self.ori_std = torch.as_tensor(
                checkpoint["ori_scaler_std"], dtype=torch.float32, device=self.device
            ).view(1, 3)

    def build_tokens(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        batch = pull_m.shape[0]
        pull_m = pull_m.reshape(batch, 1)
        zero = torch.zeros((batch, 1), dtype=torch.float32, device=self.device)
        full_angles = torch.cat([zero, angles_deg], dim=1)
        previous = torch.cat([zero, full_angles[:, :-1]], dim=1)
        angle_rad = torch.deg2rad(full_angles)
        index = torch.linspace(0.0, 1.0, 11, device=self.device).view(1, 11)
        tokens = torch.zeros((batch, 11, 7), dtype=torch.float32, device=self.device)
        if self.token_mode == "next_angle_delta":
            next_angles = torch.cat(
                [full_angles[:, 1:], full_angles[:, -1:]], dim=1
            )
            tokens[:, :, 0] = (next_angles - full_angles) / 180.0
        tokens[:, :, 1] = pull_m
        tokens[:, :, 2] = torch.sin(angle_rad)
        tokens[:, :, 3] = torch.cos(angle_rad)
        tokens[:, :, 4] = (full_angles - previous) / 180.0
        tokens[:, :, 5] = index
        tokens[:, 0, 6] = 1.0
        return (tokens - self.x_mean) / self.x_std

    def forward(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(self.build_tokens(pull_m, angles_deg))
        disks_cm = output.disks * self.y_std + self.y_mean
        if output.orientation is None:
            orientation = disks_cm[:, -1] - disks_cm[:, -2]
        else:
            orientation = output.orientation * self.ori_std + self.ori_mean
        return disks_cm, F.normalize(orientation, dim=-1)


def shape_metrics(
    predicted_cm: np.ndarray,
    truth_cm: np.ndarray,
    *,
    threshold_mm: float = TARGET_ERROR_MM,
) -> dict:
    # np.linalg.vector_norm was added after NumPy 1.26; norm is equivalent
    # here and keeps the evaluation scripts compatible with the training env.
    errors_mm = np.linalg.norm(predicted_cm - truth_cm, axis=2) * 10.0

    def block(values: np.ndarray) -> dict:
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        return {
            **summary(flat),
            "fraction_le_target": float(np.mean(flat <= threshold_mm)),
            "p90_target_pass": bool(np.quantile(flat, 0.90) <= threshold_mm),
        }

    return {
        "all_disks_error_mm": block(errors_mm),
        "hidden_disks_1_to_9_error_mm": block(errors_mm[:, :9]),
        "tip_error_mm": block(errors_mm[:, -1]),
        "per_disk_mean_error_mm": errors_mm.mean(axis=0).tolist(),
        "per_disk_p90_error_mm": np.quantile(errors_mm, 0.90, axis=0).tolist(),
        "per_disk_p95_error_mm": np.quantile(errors_mm, 0.95, axis=0).tolist(),
        "per_disk_max_error_mm": errors_mm.max(axis=0).tolist(),
        "per_disk_fraction_le_target": np.mean(
            errors_mm <= threshold_mm, axis=0
        ).tolist(),
        "per_case_all_disk_mean_error_mm": errors_mm.mean(axis=1).tolist(),
    }


def evaluate_model(
    estimator: TipPoseGradientStateEstimator,
    *,
    all_pulls: np.ndarray,
    all_angles: np.ndarray,
    all_truth: np.ndarray,
    pulls: np.ndarray,
    angles: np.ndarray,
    truth: np.ndarray,
    measured_direction: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    with torch.no_grad():
        forward_all, _ = estimator.forward(
            torch.as_tensor(all_pulls, device=estimator.device),
            torch.as_tensor(all_angles, device=estimator.device),
        )
        prior, prior_direction = estimator.forward(
            torch.as_tensor(pulls, device=estimator.device),
            torch.as_tensor(angles, device=estimator.device),
        )
    estimate = estimator.estimate_batch(
        pulls, angles, truth[:, -1], measured_direction
    )
    forward_all_np = forward_all.cpu().numpy()
    prior_np = prior.cpu().numpy()
    estimated_np = estimate["shape_cm"].cpu().numpy()
    measured_direction_t = torch.as_tensor(
        measured_direction, dtype=torch.float32, device=estimator.device
    )
    prior_orientation_error = angular_error_deg(
        prior_direction, measured_direction_t
    ).cpu().numpy()
    estimated_orientation_error = (
        estimate["tip_orientation_error_deg"].cpu().numpy()
    )
    pull_correction_mm = (
        estimate["pull_correction_m"].abs().cpu().numpy().reshape(-1) * 1000.0
    )
    angle_correction_deg = (
        estimate["angle_corrections_deg"].abs().cpu().numpy().reshape(-1)
    )
    estimated_pull_mm = (
        estimate["estimated_pull_m"].cpu().numpy().reshape(-1) * 1000.0
    )
    return (
        {
            "forward_position_only_compatible_15": shape_metrics(
                forward_all_np, all_truth
            ),
            "strict_pose_subset_8": {
                "forward_prior_shape": shape_metrics(prior_np, truth),
                "estimated_shape": shape_metrics(estimated_np, truth),
                "forward_prior_orientation_error_deg": summary(
                    prior_orientation_error
                ),
                "estimated_orientation_error_deg": summary(
                    estimated_orientation_error
                ),
                "control_adjustment": {
                    "absolute_pull_correction_mm": summary(pull_correction_mm),
                    "absolute_angle_correction_deg": summary(angle_correction_deg),
                    "pull_fraction_at_99pct_bound": float(
                        np.mean(
                            pull_correction_mm
                            >= 0.99 * estimator.config.max_pull_correction_mm
                        )
                    ),
                    "angle_fraction_at_99pct_bound": float(
                        np.mean(
                            angle_correction_deg
                            >= 0.99 * estimator.config.max_angle_correction_deg
                        )
                    ),
                    "estimated_pull_mm_min": float(estimated_pull_mm.min()),
                    "estimated_pull_mm_max": float(estimated_pull_mm.max()),
                },
                "runtime_seconds": float(estimate["runtime_seconds"]),
            },
        },
        prior_np,
        estimated_np,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--legacy-checkpoint", type=Path, default=DEFAULT_LEGACY_CHECKPOINT)
    parser.add_argument(
        "--legacy-position-checkpoint",
        type=Path,
        default=DEFAULT_LEGACY_POSITION_CHECKPOINT,
    )
    parser.add_argument("--new-checkpoint", type=Path, default=DEFAULT_NEW_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = parse_matlab_release(args.dataset)
    position_records = [record for record in records if record.group != "123_90"]
    pose_records = [
        record
        for record in records
        if record.has_direction and record.group in {"567_90", "91011_90"}
    ]
    if len(position_records) != 15 or len(pose_records) != 8:
        raise ValueError("expected 15 position-compatible and 8 pose-compatible records")

    def arrays(selected):
        return (
            np.asarray([[record.pull_m] for record in selected], dtype=np.float32),
            np.stack([model_angles(record) for record in selected]),
            np.stack([record.points_cm[1:] for record in selected]),
        )

    all_pulls, all_angles, all_truth = arrays(position_records)
    pulls, angles, truth = arrays(pose_records)
    measured_direction = np.stack([record.tip_direction for record in pose_records])
    config = EstimatorConfig(steps=args.steps)
    new_estimator = TipPoseGradientStateEstimator(
        args.new_checkpoint, device=args.device, config=config
    )
    legacy_estimator = LegacyTipPoseGradientStateEstimator(
        args.legacy_checkpoint, device=args.device, config=config
    )
    legacy_position_estimator = LegacyTipPoseGradientStateEstimator(
        args.legacy_position_checkpoint, device=args.device, config=config
    )
    common = {
        "all_pulls": all_pulls,
        "all_angles": all_angles,
        "all_truth": all_truth,
        "pulls": pulls,
        "angles": angles,
        "truth": truth,
        "measured_direction": measured_direction,
    }
    new_result, _, _ = evaluate_model(new_estimator, **common)
    legacy_result, legacy_prior, legacy_estimated = evaluate_model(
        legacy_estimator, **common
    )
    legacy_position_result, _, _ = evaluate_model(
        legacy_position_estimator, **common
    )

    per_case = []
    for row, record in enumerate(pose_records):
        prior_error = (
            np.linalg.vector_norm(legacy_prior[row] - truth[row], axis=1) * 10.0
        )
        estimated_error = (
            np.linalg.vector_norm(legacy_estimated[row] - truth[row], axis=1) * 10.0
        )
        per_case.append(
            {
                "matlab_index": record.matlab_index,
                "group": record.group,
                "legacy_forward_prior_error_mm": summary(prior_error),
                "legacy_estimated_error_mm": summary(estimated_error),
            }
        )

    report = {
        "protocol": {
            "dataset": str(args.dataset.resolve()),
            "legacy_checkpoint": str(args.legacy_checkpoint.resolve()),
            "legacy_position_checkpoint": str(
                args.legacy_position_checkpoint.resolve()
            ),
            "new_checkpoint": str(args.new_checkpoint.resolve()),
            "position_compatible_records": 15,
            "strict_pose_records": 8,
            "strict_pose_matlab_indices": [r.matlab_index for r in pose_records],
            "steps": args.steps,
            "target_definition": "P90 of flattened 3D moving-disk position errors <= 5.4 mm",
            "target_error_mm": TARGET_ERROR_MM,
            "observations_used_by_inverse_estimator": [
                "terminal position",
                "terminal unit direction axis",
                "command prior",
            ],
            "intermediate_disks_used_by_optimizer": False,
        },
        "legacy_position_and_orientation_transformer": legacy_result,
        "legacy_position_only_transformer_with_terminal_chord": legacy_position_result,
        "new_cosserat_transformer": new_result,
        "legacy_per_case": per_case,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("========== Legacy vs New Transformer: UIUC/Gatech ==========")
    print(f"Strict pose records: {[r.matlab_index for r in pose_records]}")
    for label, result in (
        ("legacy_position_and_orientation", legacy_result),
        ("legacy_position_only_chord", legacy_position_result),
        ("new", new_result),
    ):
        pose = result["strict_pose_subset_8"]
        prior = pose["forward_prior_shape"]["all_disks_error_mm"]
        estimated = pose["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{label}: forward P90={prior['p90']:.3f} mm, "
            f"inverse P90={estimated['p90']:.3f} mm, "
            f"fraction<=5.4mm={estimated['fraction_le_target']:.3f}, "
            f"pass={estimated['p90_target_pass']}"
        )
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
