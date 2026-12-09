#!/usr/bin/env python3
"""Estimate the full arm state by differentiating through the frozen surrogate.

The measured terminal position and terminal orientation axis constrain a bounded
correction to the commanded cable pull and ten disk angles.  The corrected
controls are passed through the frozen static Transformer, so the estimated
intermediate disks always remain on the learned Cosserat shape manifold.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_static_shape_transformer import StaticShapeTransformer  # noqa: E402


PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer"
    / "static_shape_transformer.pt"
)


@dataclass(frozen=True)
class EstimatorConfig:
    steps: int = 200
    learning_rate: float = 0.05
    max_pull_correction_mm: float = 10.0
    max_angle_correction_deg: float = 30.0
    tip_position_sigma_cm: float = 0.10
    tip_orientation_sigma_deg: float = 3.0
    prior_pull_sigma_mm: float = 3.0
    prior_angle_sigma_deg: float = 8.0
    prior_weight: float = 0.10


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def wrap_degrees(angles_deg: torch.Tensor) -> torch.Tensor:
    radians = torch.deg2rad(angles_deg)
    return torch.rad2deg(torch.atan2(torch.sin(radians), torch.cos(radians)))


def angular_error_deg(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first = F.normalize(first, dim=-1)
    second = F.normalize(second, dim=-1)
    dot = (first * second).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(dot))


class TipPoseGradientStateEstimator:
    """Regularized inverse estimator on the frozen Transformer manifold."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        device: str = "auto",
        config: EstimatorConfig | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.config = config or EstimatorConfig()
        if self.config.steps <= 0:
            raise ValueError("steps must be positive")
        if self.config.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.config.tip_position_sigma_cm <= 0.0:
            raise ValueError("tip_position_sigma_cm must be positive")
        if self.config.tip_orientation_sigma_deg <= 0.0:
            raise ValueError("tip_orientation_sigma_deg must be positive")
        if self.config.prior_pull_sigma_mm <= 0.0:
            raise ValueError("prior_pull_sigma_mm must be positive")
        if self.config.prior_angle_sigma_deg <= 0.0:
            raise ValueError("prior_angle_sigma_deg must be positive")
        self.checkpoint_path = Path(checkpoint_path).resolve()
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        self.model = StaticShapeTransformer(
            **checkpoint["model_config"],
            segment_mean_cm=checkpoint["segment_mean_cm"],
            segment_std_cm=checkpoint["segment_std_cm"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model.requires_grad_(False)
        self.input_mean = torch.as_tensor(
            checkpoint["input_mean"], dtype=torch.float32, device=self.device
        ).view(1, 1, -1)
        self.input_std = torch.as_tensor(
            checkpoint["input_std"], dtype=torch.float32, device=self.device
        ).view(1, 1, -1)

    def build_tokens(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> torch.Tensor:
        batch = pull_m.shape[0]
        pull_m = pull_m.reshape(batch, 1)
        base_angle = torch.zeros((batch, 1), dtype=torch.float32, device=self.device)
        full_angles = torch.cat([base_angle, angles_deg], dim=1)
        previous = torch.cat([base_angle, full_angles[:, :-1]], dim=1)
        angle_rad = torch.deg2rad(full_angles)
        delta_rad = torch.deg2rad(full_angles - previous)
        arc = torch.linspace(0.0, 1.0, 11, device=self.device).view(1, 11)
        tokens = torch.zeros((batch, 11, 9), dtype=torch.float32, device=self.device)
        tokens[:, :, 0] = pull_m
        tokens[:, :, 1] = torch.sin(angle_rad)
        tokens[:, :, 2] = torch.cos(angle_rad)
        tokens[:, :, 3] = torch.sin(delta_rad)
        tokens[:, :, 4] = torch.cos(delta_rad)
        tokens[:, :, 5] = arc
        tokens[:, :, 6] = pull_m * arc
        tokens[:, 0, 7] = 1.0
        tokens[:, -1, 8] = 1.0
        return (tokens - self.input_mean) / self.input_std

    def forward(
        self, pull_m: torch.Tensor, angles_deg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions_cm, _, orientation = self.model(
            self.build_tokens(pull_m, angles_deg)
        )
        return positions_cm, F.normalize(orientation, dim=-1)

    def _decode(
        self,
        commanded_pull_m: torch.Tensor,
        commanded_angles_deg: torch.Tensor,
        pull_latent: torch.Tensor,
        angle_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        pull_delta_m = (
            cfg.max_pull_correction_mm * 1e-3 * torch.tanh(pull_latent)
        )
        angle_delta_deg = cfg.max_angle_correction_deg * torch.tanh(angle_latent)
        pull_m = (commanded_pull_m + pull_delta_m).clamp(0.0, 0.05)
        angles_deg = wrap_degrees(commanded_angles_deg + angle_delta_deg)
        return pull_m, angles_deg, pull_delta_m, angle_delta_deg

    def _loss_terms(
        self,
        positions_cm: torch.Tensor,
        orientation: torch.Tensor,
        measured_tip_cm: torch.Tensor,
        measured_orientation: torch.Tensor,
        pull_delta_m: torch.Tensor,
        angle_delta_deg: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cfg = self.config
        position = (
            (positions_cm[:, -1] - measured_tip_cm)
            / cfg.tip_position_sigma_cm
        ).square().sum(dim=1)
        dot = (orientation * measured_orientation).sum(dim=1).clamp(-1.0, 1.0)
        chord_squared = 2.0 * (1.0 - dot)
        chord_sigma = max(
            2.0 * math.sin(math.radians(cfg.tip_orientation_sigma_deg) / 2.0),
            1e-6,
        )
        orientation_term = chord_squared / (chord_sigma * chord_sigma)
        pull_prior = (
            pull_delta_m[:, 0] / (cfg.prior_pull_sigma_mm * 1e-3)
        ).square()
        angle_prior = (
            angle_delta_deg / cfg.prior_angle_sigma_deg
        ).square().mean(dim=1)
        prior = cfg.prior_weight * (pull_prior + angle_prior)
        return {
            "position": position,
            "orientation": orientation_term,
            "prior": prior,
            "total": position + orientation_term + prior,
        }

    def estimate_batch(
        self,
        commanded_pull_m: np.ndarray | torch.Tensor,
        commanded_angles_deg: np.ndarray | torch.Tensor,
        measured_tip_cm: np.ndarray | torch.Tensor,
        measured_orientation: np.ndarray | torch.Tensor,
    ) -> dict[str, torch.Tensor | float | list[float]]:
        cfg = self.config
        pull = torch.as_tensor(
            commanded_pull_m, dtype=torch.float32, device=self.device
        ).reshape(-1, 1)
        angles = torch.as_tensor(
            commanded_angles_deg, dtype=torch.float32, device=self.device
        ).reshape(-1, 10)
        tip = torch.as_tensor(
            measured_tip_cm, dtype=torch.float32, device=self.device
        ).reshape(-1, 3)
        measured_axis = F.normalize(
            torch.as_tensor(
                measured_orientation, dtype=torch.float32, device=self.device
            ).reshape(-1, 3),
            dim=1,
        )
        batch = pull.shape[0]
        if angles.shape[0] != batch or tip.shape[0] != batch or measured_axis.shape[0] != batch:
            raise ValueError("all batch inputs must have the same number of samples")
        if not torch.isfinite(torch.cat([pull, angles, tip, measured_axis], dim=1)).all():
            raise ValueError("inputs must contain only finite values")
        if (torch.linalg.vector_norm(measured_axis, dim=1) < 1e-6).any():
            raise ValueError("measured orientation vectors must be nonzero")
        if (pull < 0.0).any() or (pull > 0.05).any():
            raise ValueError("commanded pull must lie in 0..0.05 m")

        pull_latent = torch.zeros((batch, 1), device=self.device, requires_grad=True)
        angle_latent = torch.zeros((batch, 10), device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam(
            [pull_latent, angle_latent], lr=cfg.learning_rate
        )
        best_loss = torch.full((batch,), float("inf"), device=self.device)
        best_pull_latent = torch.zeros_like(pull_latent)
        best_angle_latent = torch.zeros_like(angle_latent)
        history: list[float] = []
        start = time.perf_counter()

        for step in range(cfg.steps):
            estimated_pull, estimated_angles, pull_delta, angle_delta = self._decode(
                pull, angles, pull_latent, angle_latent
            )
            positions, orientation = self.forward(estimated_pull, estimated_angles)
            terms = self._loss_terms(
                positions, orientation, tip, measured_axis, pull_delta, angle_delta
            )
            with torch.no_grad():
                improved = terms["total"] < best_loss
                best_loss = torch.where(improved, terms["total"], best_loss)
                best_pull_latent[improved] = pull_latent[improved]
                best_angle_latent[improved] = angle_latent[improved]
            optimizer.zero_grad(set_to_none=True)
            terms["total"].mean().backward()
            torch.nn.utils.clip_grad_norm_([pull_latent, angle_latent], 10.0)
            optimizer.step()
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == cfg.steps:
                history.append(float(terms["total"].mean().detach().cpu()))

        runtime_seconds = time.perf_counter() - start
        with torch.no_grad():
            estimated_pull, estimated_angles, pull_delta, angle_delta = self._decode(
                pull, angles, best_pull_latent, best_angle_latent
            )
            positions, orientation = self.forward(estimated_pull, estimated_angles)
            terms = self._loss_terms(
                positions, orientation, tip, measured_axis, pull_delta, angle_delta
            )
            tip_position_error_mm = (
                torch.linalg.vector_norm(positions[:, -1] - tip, dim=1) * 10.0
            )
            orientation_error = angular_error_deg(orientation, measured_axis)
        return {
            "shape_cm": positions,
            "tip_orientation": orientation,
            "estimated_pull_m": estimated_pull,
            "estimated_angles_deg": estimated_angles,
            "pull_correction_m": pull_delta,
            "angle_corrections_deg": angle_delta,
            "tip_position_error_mm": tip_position_error_mm,
            "tip_orientation_error_deg": orientation_error,
            "objective": terms["total"],
            "runtime_seconds": runtime_seconds,
            "loss_history_mean": history,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate the full shape from commanded controls and measured tip pose."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pull-mm", type=float, required=True)
    parser.add_argument("--angles-deg", type=float, nargs=10, required=True)
    parser.add_argument("--tip-position-cm", type=float, nargs=3, required=True)
    parser.add_argument(
        "--tip-orientation", type=float, nargs=3, required=True,
        help="measured terminal unit direction (need not already be normalized)",
    )
    parser.add_argument("--steps", type=int, default=EstimatorConfig.steps)
    parser.add_argument("--learning-rate", type=float, default=EstimatorConfig.learning_rate)
    parser.add_argument(
        "--max-pull-correction-mm", type=float,
        default=EstimatorConfig.max_pull_correction_mm,
    )
    parser.add_argument(
        "--max-angle-correction-deg", type=float,
        default=EstimatorConfig.max_angle_correction_deg,
    )
    parser.add_argument(
        "--position-sigma-cm", type=float,
        default=EstimatorConfig.tip_position_sigma_cm,
    )
    parser.add_argument(
        "--orientation-sigma-deg", type=float,
        default=EstimatorConfig.tip_orientation_sigma_deg,
    )
    parser.add_argument(
        "--prior-pull-sigma-mm", type=float,
        default=EstimatorConfig.prior_pull_sigma_mm,
    )
    parser.add_argument(
        "--prior-angle-sigma-deg", type=float,
        default=EstimatorConfig.prior_angle_sigma_deg,
    )
    parser.add_argument("--prior-weight", type=float, default=EstimatorConfig.prior_weight)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = EstimatorConfig(
        steps=args.steps,
        learning_rate=args.learning_rate,
        max_pull_correction_mm=args.max_pull_correction_mm,
        max_angle_correction_deg=args.max_angle_correction_deg,
        tip_position_sigma_cm=args.position_sigma_cm,
        tip_orientation_sigma_deg=args.orientation_sigma_deg,
        prior_pull_sigma_mm=args.prior_pull_sigma_mm,
        prior_angle_sigma_deg=args.prior_angle_sigma_deg,
        prior_weight=args.prior_weight,
    )
    estimator = TipPoseGradientStateEstimator(
        args.checkpoint, device=args.device, config=config
    )
    result = estimator.estimate_batch(
        np.asarray([[args.pull_mm / 1000.0]], dtype=np.float32),
        np.asarray([args.angles_deg], dtype=np.float32),
        np.asarray([args.tip_position_cm], dtype=np.float32),
        np.asarray([args.tip_orientation], dtype=np.float32),
    )
    positions = result["shape_cm"][0].detach().cpu().numpy()
    positions_with_base = np.concatenate(
        [np.zeros((1, 3), dtype=np.float32), positions], axis=0
    )
    output = {
        "method": "regularized_tip_pose_gradient_inversion",
        "orientation_definition": "terminal unit direction axis",
        "checkpoint": str(estimator.checkpoint_path),
        "device": str(estimator.device),
        "config": asdict(config),
        "commanded": {
            "pull_mm": args.pull_mm,
            "angles_deg": args.angles_deg,
        },
        "measurement": {
            "tip_position_cm": args.tip_position_cm,
            "tip_orientation": args.tip_orientation,
        },
        "estimated": {
            "pull_mm": float(result["estimated_pull_m"][0, 0].cpu() * 1000.0),
            "angles_deg": result["estimated_angles_deg"][0].cpu().tolist(),
            "pull_correction_mm": float(result["pull_correction_m"][0, 0].cpu() * 1000.0),
            "angle_corrections_deg": result["angle_corrections_deg"][0].cpu().tolist(),
            "positions_cm_Disk0_to_Disk10": positions_with_base.tolist(),
            "tip_orientation": result["tip_orientation"][0].cpu().tolist(),
        },
        "residual": {
            "tip_position_mm": float(result["tip_position_error_mm"][0].cpu()),
            "tip_orientation_deg": float(result["tip_orientation_error_deg"][0].cpu()),
            "objective": float(result["objective"][0].cpu()),
        },
        "runtime_seconds": float(result["runtime_seconds"]),
        "loss_history_mean": result["loss_history_mean"],
        "identifiability_note": (
            "A tip position and one direction axis provide five independent constraints "
            "for eleven controls; the reported controls are the regularized solution "
            "closest to the command prior, while the primary estimate is the full shape."
        ),
    }
    serialized = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output is None:
        print(serialized)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(args.output.resolve())


if __name__ == "__main__":
    main()
