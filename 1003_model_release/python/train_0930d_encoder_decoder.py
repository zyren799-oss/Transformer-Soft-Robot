#!/usr/bin/env python3
"""Train the 0930-D non-causal encoder-decoder Transformer.

Only the historical simulated CSV is used for fitting.  Data fields, split,
normalization, loss, and encoder size follow the 0930 model so that the added
decoder/query-state interface is the principal architectural difference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from encoder_decoder_transformer import EncoderDecoderDiskTransformer
from evaluate_legacy_position_only_hidden_inversion import recreate_splits
from train_static_shape_transformer import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "0930d_encoder_decoder"


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        mean = values.mean(axis=0, keepdims=True).astype(np.float32)
        std = values.std(axis=0, keepdims=True).astype(np.float32)
        std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        return cls(mean, std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=320)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--encoder-layers", type=int, default=6)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--ff-dim", type=int, default=960)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--huber-beta", type=float, default=0.01)
    parser.add_argument("--orientation-weight", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


TOKEN_MODES = ("legacy", "next_angle_delta")


def build_legacy_tokens(
    lact_m: np.ndarray,
    angles_deg: np.ndarray,
    *,
    token_mode: str = "legacy",
) -> np.ndarray:
    if token_mode not in TOKEN_MODES:
        raise ValueError(f"unknown token mode {token_mode!r}; expected {TOKEN_MODES}")
    count = len(lact_m)
    full_angles = np.zeros((count, 11), dtype=np.float32)
    full_angles[:, 1:] = angles_deg
    previous = np.concatenate(
        [np.zeros((count, 1), dtype=np.float32), full_angles[:, :-1]], axis=1
    )
    radians = np.deg2rad(full_angles)
    tokens = np.zeros((count, 11, 7), dtype=np.float32)
    if token_mode == "next_angle_delta":
        # Forward angular difference for every token.  The terminal token has
        # no successor, so its forward difference is defined as exactly zero.
        next_angles = np.concatenate(
            [full_angles[:, 1:], full_angles[:, -1:]], axis=1
        )
        tokens[:, :, 0] = (next_angles - full_angles) / 180.0
    tokens[:, :, 1] = lact_m
    tokens[:, :, 2] = np.sin(radians)
    tokens[:, :, 3] = np.cos(radians)
    tokens[:, :, 4] = (full_angles - previous) / 180.0
    tokens[:, :, 5] = np.linspace(0.0, 1.0, 11, dtype=np.float32)
    tokens[:, 0, 6] = 1.0
    return tokens


def learning_rate(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    warmup_epochs: int,
    eta_min_ratio: float,
) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        progress = epoch / max(1, warmup_epochs)
        return base_lr * (1e-3 + (1.0 - 1e-3) * progress)
    denominator = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / denominator))
    minimum = base_lr * eta_min_ratio
    return minimum + (base_lr - minimum) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


def orientation_angle_deg(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    predicted = predicted / np.maximum(
        np.linalg.norm(predicted, axis=1, keepdims=True), 1e-8
    )
    target = target / np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-8)
    dot = np.sum(predicted * target, axis=1).clip(-1.0, 1.0)
    return np.rad2deg(np.arccos(dot))


def distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def compute_loss(
    model: EncoderDecoderDiskTransformer,
    inputs: torch.Tensor,
    positions: torch.Tensor,
    orientations: torch.Tensor,
    huber_beta: float,
    orientation_weight: float,
) -> torch.Tensor:
    output = model(inputs)
    position_loss = F.smooth_l1_loss(
        output.disks, positions, beta=huber_beta
    )
    orientation_loss = F.smooth_l1_loss(
        output.orientation, orientations, beta=huber_beta
    )
    return position_loss + orientation_weight * orientation_loss


def evaluate_loss(
    model: EncoderDecoderDiskTransformer,
    loader: DataLoader,
    device: torch.device,
    huber_beta: float,
    orientation_weight: float,
    amp_enabled: bool,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for inputs, positions, orientations in loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            orientations = orientations.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss = compute_loss(
                    model,
                    inputs,
                    positions,
                    orientations,
                    huber_beta,
                    orientation_weight,
                )
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict(
    model: EncoderDecoderDiskTransformer,
    inputs: np.ndarray,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    disk_batches: list[np.ndarray] = []
    orientation_batches: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(inputs)
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size].to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                output = model(batch)
            disk_batches.append(output.disks.float().cpu().numpy())
            orientation_batches.append(output.orientation.float().cpu().numpy())
    return np.concatenate(disk_batches), np.concatenate(orientation_batches)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")

    data = load_dataset(args.csv)
    if args.max_samples > 0 and args.max_samples < len(data.lact_m):
        selected = np.arange(args.max_samples, dtype=np.int64)
        lact_m = data.lact_m[selected]
        angles_deg = data.angles_deg[selected]
        positions_cm = data.positions_cm[selected]
        orientations = data.orientations[selected]
        sample_ids = data.sample_ids[selected]
    else:
        lact_m = data.lact_m
        angles_deg = data.angles_deg
        positions_cm = data.positions_cm
        orientations = data.orientations
        sample_ids = data.sample_ids

    tokens = build_legacy_tokens(lact_m, angles_deg)
    train_indices, validation_indices, test_indices = recreate_splits(
        len(tokens), args.seed
    )
    x_scaler = Standardizer.fit(tokens[train_indices].reshape(-1, 7))
    y_scaler = Standardizer.fit(positions_cm[train_indices].reshape(-1, 3))
    orientation_scaler = Standardizer.fit(orientations[train_indices])
    tokens_n = x_scaler.transform(tokens)
    positions_n = y_scaler.transform(positions_cm)
    orientations_n = orientation_scaler.transform(orientations)

    def dataset(indices: np.ndarray) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(tokens_n[indices]),
            torch.from_numpy(positions_n[indices]),
            torch.from_numpy(orientations_n[indices]),
        )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        dataset(train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    validation_loader = DataLoader(
        dataset(validation_indices),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model_config = {
        "in_dim": 7,
        "seq_len": 11,
        "output_tokens": 10,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "encoder_layers": args.encoder_layers,
        "decoder_layers": args.decoder_layers,
        "ff_dim": args.ff_dim,
        "dropout": args.dropout,
    }
    model = EncoderDecoderDiskTransformer(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
        sample_ids=sample_ids,
    )
    print("========== 0930-D Encoder-Decoder Transformer ==========", flush=True)
    print(f"CSV: {args.csv}", flush=True)
    print(
        f"Samples train/val/test: {len(train_indices)}/{len(validation_indices)}/{len(test_indices)}",
        flush=True,
    )
    print(f"Device: {device}; AMP: {amp_enabled}", flush=True)
    print(f"Parameters: {parameter_count:,}", flush=True)
    print(
        f"Encoder: {args.encoder_layers} layers; Decoder: {args.decoder_layers} non-causal layers",
        flush=True,
    )

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    wait = 0
    history: list[dict[str, float | int]] = []
    start_time = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        current_lr = learning_rate(
            epoch,
            args.epochs,
            args.lr,
            min(args.warmup_epochs, max(0, args.epochs - 1)),
            args.eta_min_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        model.train()
        train_losses: list[float] = []
        for inputs, positions, orientation in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            orientation = orientation.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss = compute_loss(
                    model,
                    inputs,
                    positions,
                    orientation,
                    args.huber_beta,
                    args.orientation_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        validation_loss = evaluate_loss(
            model,
            validation_loader,
            device,
            args.huber_beta,
            args.orientation_weight,
            amp_enabled,
        )
        train_loss = float(np.mean(train_losses))
        elapsed = time.perf_counter() - start_time
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": current_lr,
                "elapsed_seconds": elapsed,
            }
        )
        print(
            f"epoch={epoch:03d} train={train_loss:.6f} val={validation_loss:.6f} "
            f"lr={current_lr:.8f} elapsed={elapsed / 60.0:.1f}min",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}
            )
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
                break

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    test_disks_n, test_orientation_n = predict(
        model,
        tokens_n[test_indices],
        args.eval_batch_size,
        device,
        amp_enabled,
    )
    test_disks = y_scaler.inverse(test_disks_n)
    test_orientation = orientation_scaler.inverse(test_orientation_n)
    test_orientation /= np.maximum(
        np.linalg.norm(test_orientation, axis=1, keepdims=True), 1e-8
    )
    truth = positions_cm[test_indices]
    errors_mm = np.linalg.norm(test_disks - truth, axis=2) * 10.0
    coordinate_difference = test_disks - truth
    angle_errors = orientation_angle_deg(
        test_orientation, orientations[test_indices]
    )
    test_metrics = {
        "coordinate_rmse_mm": float(
            np.sqrt(np.mean(coordinate_difference**2)) * 10.0
        ),
        "coordinate_mae_mm": float(np.mean(np.abs(coordinate_difference)) * 10.0),
        "euclidean_all_disks_mm": distribution(errors_mm),
        "per_disk_mean_mm": errors_mm.mean(axis=0).tolist(),
        "per_disk_p90_mm": np.quantile(errors_mm, 0.90, axis=0).tolist(),
        "per_disk_max_mm": errors_mm.max(axis=0).tolist(),
        "orientation_error_deg": distribution(angle_errors),
    }
    training_seconds = time.perf_counter() - start_time
    checkpoint = {
        "model_state_dict": best_state,
        "model_config": model_config,
        "model_variant": "0930d_noncausal_encoder_decoder",
        "state_estimation_interface": "initial_queries_before_decoder_[B,10,320]",
        "x_scaler_mean": x_scaler.mean,
        "x_scaler_std": x_scaler.std,
        "y_scaler_mean": y_scaler.mean,
        "y_scaler_std": y_scaler.std,
        "ori_scaler_mean": orientation_scaler.mean,
        "ori_scaler_std": orientation_scaler.std,
        "training": {
            "csv": str(args.csv.resolve()),
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "training_seconds": training_seconds,
            "simulation_only": True,
            "args": vars(args),
        },
    }
    # pathlib values are not JSON serializable, but torch checkpoints support them.
    torch.save(checkpoint, args.out_dir / "0930d_model.pt")
    report = {
        "model": "0930-D",
        "model_config": model_config,
        "parameter_count": parameter_count,
        "data": {
            "csv": str(args.csv.resolve()),
            "simulation_only_training": True,
            "rows": len(tokens),
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
            "split_seed": args.seed,
        },
        "training": {
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "best_validation_loss": best_loss,
            "training_seconds": training_seconds,
            "amp": amp_enabled,
        },
        "test": test_metrics,
    }
    (args.out_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (args.out_dir / "test_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(test_metrics, indent=2), flush=True)
    print(f"saved={args.out_dir / '0930d_model.pt'}", flush=True)


if __name__ == "__main__":
    main()
