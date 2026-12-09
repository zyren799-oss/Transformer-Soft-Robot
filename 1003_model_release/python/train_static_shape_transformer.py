#!/usr/bin/env python3
"""Train a geometry-aware Transformer surrogate for static Cosserat FK.

The model predicts the ten inter-disk displacement vectors and reconstructs
Disk1..Disk10 positions by cumulative summation from the fixed base.  This
keeps every prediction as one continuous kinematic chain rather than ten
independent absolute points.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "static_shape_transformer_retrained"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a chain-structured Transformer for static Cosserat FK."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=768)
    parser.add_argument("--dropout", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--eta-min-ratio", type=float, default=0.03)
    parser.add_argument("--huber-beta-cm", type=float, default=0.02)
    parser.add_argument("--segment-weight", type=float, default=0.45)
    parser.add_argument("--length-weight", type=float, default=0.15)
    parser.add_argument("--tangent-weight", type=float, default=0.08)
    parser.add_argument("--curvature-weight", type=float, default=0.08)
    parser.add_argument("--orientation-weight", type=float, default=0.12)
    parser.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto"
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalized_name(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def exact_normalized_column(header: list[str], requested: str) -> int:
    key = normalized_name(requested)
    matches = [index for index, name in enumerate(header) if normalized_name(name) == key]
    if len(matches) != 1:
        raise KeyError(f"expected exactly one column matching {requested!r}, got {matches}")
    return matches[0]


@dataclass
class DatasetArrays:
    sample_ids: np.ndarray
    lact_m: np.ndarray
    angles_deg: np.ndarray
    positions_cm: np.ndarray
    orientations: np.ndarray
    source_rows: int
    dropped_rows: int


def load_dataset(path: Path) -> DatasetArrays:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", newline="", encoding="utf-8") as source:
        header = next(csv.reader(source))

    indices = [exact_normalized_column(header, "SampleID")]
    indices.append(exact_normalized_column(header, "Lact(m)"))
    indices.extend(exact_normalized_column(header, f"Disk{disk}_deg") for disk in range(2, 12))
    for disk in range(1, 11):
        for axis in "XYZ":
            indices.append(exact_normalized_column(header, f"Rot_Disk{disk}_{axis}(cm)"))
    indices.extend(
        exact_normalized_column(header, f"Rot_EndDiskOri{axis}") for axis in "XYZ"
    )

    values = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        usecols=indices,
        dtype=np.float32,
        ndmin=2,
    )
    source_rows = int(values.shape[0])
    finite = np.isfinite(values).all(axis=1)
    values = values[finite]
    sample_ids = values[:, 0].astype(np.int64)
    lact_m = values[:, 1:2]
    angles_deg = values[:, 2:12]
    positions_cm = values[:, 12:42].reshape(-1, 10, 3)
    orientations = values[:, 42:45]
    orientations /= np.maximum(np.linalg.norm(orientations, axis=1, keepdims=True), 1e-8)
    return DatasetArrays(
        sample_ids=sample_ids,
        lact_m=lact_m,
        angles_deg=angles_deg,
        positions_cm=positions_cm,
        orientations=orientations.astype(np.float32),
        source_rows=source_rows,
        dropped_rows=int(source_rows - values.shape[0]),
    )


def build_input_tokens(lact_m: np.ndarray, command_angles_deg: np.ndarray) -> np.ndarray:
    count = lact_m.shape[0]
    angles_deg = np.zeros((count, 11), dtype=np.float32)
    angles_deg[:, 1:] = command_angles_deg
    previous = np.concatenate(
        [np.zeros((count, 1), dtype=np.float32), angles_deg[:, :-1]], axis=1
    )
    delta_rad = np.deg2rad(angles_deg - previous)
    angle_rad = np.deg2rad(angles_deg)
    arc_coordinate = np.linspace(0.0, 1.0, 11, dtype=np.float32)[None, :]

    tokens = np.empty((count, 11, 9), dtype=np.float32)
    tokens[:, :, 0] = lact_m
    tokens[:, :, 1] = np.sin(angle_rad)
    tokens[:, :, 2] = np.cos(angle_rad)
    tokens[:, :, 3] = np.sin(delta_rad)
    tokens[:, :, 4] = np.cos(delta_rad)
    tokens[:, :, 5] = arc_coordinate
    tokens[:, :, 6] = lact_m * arc_coordinate
    tokens[:, :, 7] = 0.0
    tokens[:, 0, 7] = 1.0
    tokens[:, :, 8] = 0.0
    tokens[:, -1, 8] = 1.0
    return tokens


def positions_to_segments(positions_cm: np.ndarray) -> np.ndarray:
    base = np.zeros((positions_cm.shape[0], 1, 3), dtype=np.float32)
    return np.diff(np.concatenate([base, positions_cm], axis=1), axis=1)


class StaticShapeTransformer(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        seq_len: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        ff_dim: int,
        dropout: float,
        segment_mean_cm: np.ndarray,
        segment_std_cm: np.ndarray,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=nn.LayerNorm(d_model)
        )
        self.segment_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        self.orientation_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        self.register_buffer(
            "segment_mean_cm", torch.as_tensor(segment_mean_cm, dtype=torch.float32)
        )
        self.register_buffer(
            "segment_std_cm", torch.as_tensor(segment_std_cm, dtype=torch.float32)
        )

    def forward(
        self, input_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.input_projection(input_tokens) + self.position_embedding
        hidden = self.encoder(hidden)
        segment_normalized = self.segment_head(hidden[:, 1:, :])
        segments_cm = (
            segment_normalized * self.segment_std_cm + self.segment_mean_cm
        )
        positions_cm = torch.cumsum(segments_cm, dim=1)
        orientation = F.normalize(self.orientation_head(hidden[:, -1, :]), dim=-1)
        return positions_cm, segments_cm, orientation


def smooth_l1_weighted(
    prediction: torch.Tensor,
    target: torch.Tensor,
    beta: float,
    disk_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    value = F.smooth_l1_loss(prediction, target, beta=beta, reduction="none")
    if disk_weights is not None:
        value = value * disk_weights
    return value.mean()


def compute_loss(
    prediction: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    target_positions_cm: torch.Tensor,
    target_segments_cm: torch.Tensor,
    target_orientation: torch.Tensor,
    *,
    beta_cm: float,
    disk_weights: torch.Tensor,
    segment_weight: float,
    length_weight: float,
    tangent_weight: float,
    curvature_weight: float,
    orientation_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    positions_cm, segments_cm, orientation = prediction
    positions_cm = positions_cm.float()
    segments_cm = segments_cm.float()
    orientation = orientation.float()
    target_positions_cm = target_positions_cm.float()
    target_segments_cm = target_segments_cm.float()
    target_orientation = target_orientation.float()

    position_loss = smooth_l1_weighted(
        positions_cm, target_positions_cm, beta_cm, disk_weights
    )
    segment_loss = smooth_l1_weighted(
        segments_cm, target_segments_cm, beta_cm, None
    )
    predicted_lengths = torch.linalg.vector_norm(segments_cm, dim=-1)
    target_lengths = torch.linalg.vector_norm(target_segments_cm, dim=-1)
    length_loss = F.smooth_l1_loss(
        predicted_lengths, target_lengths, beta=beta_cm
    )
    predicted_tangents = F.normalize(segments_cm, dim=-1)
    target_tangents = F.normalize(target_segments_cm, dim=-1)
    tangent_loss = (1.0 - (predicted_tangents * target_tangents).sum(dim=-1)).mean()
    predicted_curvature = predicted_tangents[:, 1:, :] - predicted_tangents[:, :-1, :]
    target_curvature = target_tangents[:, 1:, :] - target_tangents[:, :-1, :]
    curvature_loss = F.smooth_l1_loss(
        predicted_curvature, target_curvature, beta=0.01
    )
    orientation_loss = (
        1.0 - (orientation * target_orientation).sum(dim=-1).clamp(-1.0, 1.0)
    ).mean()
    total = (
        position_loss
        + segment_weight * segment_loss
        + length_weight * length_loss
        + tangent_weight * tangent_loss
        + curvature_weight * curvature_loss
        + orientation_weight * orientation_loss
    )
    parts = {
        "position": position_loss,
        "segment": segment_loss,
        "length": length_loss,
        "tangent": tangent_loss,
        "curvature": curvature_loss,
        "orientation": orientation_loss,
    }
    return total, parts


def learning_rate(
    epoch: int, total_epochs: int, base_lr: float, warmup_epochs: int,
    eta_min_ratio: float
) -> float:
    if epoch <= warmup_epochs:
        return base_lr * (0.05 + 0.95 * epoch / max(warmup_epochs, 1))
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    minimum = base_lr * eta_min_ratio
    return minimum + (base_lr - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer: torch.optim.Optimizer, value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = value


def evaluate(
    model: StaticShapeTransformer,
    loader: DataLoader,
    device: torch.device,
    loss_options: dict,
) -> dict[str, float]:
    model.eval()
    total_examples = 0
    sums = {name: 0.0 for name in ["loss", "position", "segment", "length", "tangent", "curvature", "orientation"]}
    squared_position_error = 0.0
    with torch.inference_mode():
        for inputs, positions, segments, orientations in loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            segments = segments.to(device, non_blocking=True)
            orientations = orientations.to(device, non_blocking=True)
            prediction = model(inputs)
            loss, parts = compute_loss(
                prediction, positions, segments, orientations, **loss_options
            )
            batch = inputs.shape[0]
            total_examples += batch
            sums["loss"] += float(loss.item()) * batch
            for name, value in parts.items():
                sums[name] += float(value.item()) * batch
            squared_position_error += float(
                ((prediction[0].float() - positions.float()) ** 2).sum().item()
            )
    result = {name: value / max(total_examples, 1) for name, value in sums.items()}
    result["coordinate_rmse_cm"] = math.sqrt(
        squared_position_error / max(total_examples * 10 * 3, 1)
    )
    return result


def predict(
    model: StaticShapeTransformer, inputs: np.ndarray, batch_size: int,
    device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    positions: list[np.ndarray] = []
    orientations: list[np.ndarray] = []
    tensor = torch.from_numpy(inputs)
    with torch.inference_mode():
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size].to(device)
            predicted_positions, _, predicted_orientation = model(batch)
            positions.append(predicted_positions.cpu().numpy())
            orientations.append(predicted_orientation.cpu().numpy())
    return np.concatenate(positions), np.concatenate(orientations)


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def benchmark_inference(
    model: StaticShapeTransformer, example: torch.Tensor, device: torch.device
) -> dict[str, float]:
    model.eval()
    example = example.to(device)
    with torch.inference_mode():
        for _ in range(100):
            model(example)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        iterations = 2000
        for _ in range(iterations):
            model(example)
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "batch_size": int(example.shape[0]),
        "iterations": iterations,
        "milliseconds_per_batch": 1000.0 * elapsed / iterations,
        "samples_per_second": iterations * example.shape[0] / elapsed,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        args.device if args.device != "auto" else "cpu"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args.csv)
    tokens = build_input_tokens(data.lact_m, data.angles_deg)
    segments_cm = positions_to_segments(data.positions_cm)
    count = len(tokens)
    permutation = np.random.default_rng(args.seed).permutation(count)
    train_end = int(0.80 * count)
    validation_end = int(0.90 * count)
    train_indices = permutation[:train_end]
    validation_indices = permutation[train_end:validation_end]
    test_indices = permutation[validation_end:]

    input_mean = tokens[train_indices].reshape(-1, tokens.shape[-1]).mean(axis=0)
    input_std = tokens[train_indices].reshape(-1, tokens.shape[-1]).std(axis=0)
    input_std = np.where(input_std < 1e-7, 1.0, input_std).astype(np.float32)
    input_mean = input_mean.astype(np.float32)
    tokens = ((tokens - input_mean[None, None, :]) / input_std[None, None, :]).astype(np.float32)

    segment_mean = segments_cm[train_indices].mean(axis=0, keepdims=True).astype(np.float32)
    segment_std = segments_cm[train_indices].std(axis=0, keepdims=True).astype(np.float32)
    segment_std = np.where(segment_std < 1e-6, 1.0, segment_std).astype(np.float32)

    def make_loader(indices: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.from_numpy(tokens[indices]),
            torch.from_numpy(data.positions_cm[indices]),
            torch.from_numpy(segments_cm[indices]),
            torch.from_numpy(data.orientations[indices]),
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
            drop_last=False,
        )

    train_loader = make_loader(train_indices, args.batch_size, True)
    validation_loader = make_loader(validation_indices, args.eval_batch_size, False)

    model_config = {
        "in_dim": int(tokens.shape[-1]),
        "seq_len": int(tokens.shape[1]),
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "ff_dim": args.ff_dim,
        "dropout": args.dropout,
    }
    model = StaticShapeTransformer(
        **model_config,
        segment_mean_cm=segment_mean,
        segment_std_cm=segment_std,
    ).to(device)
    optimizer_options = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    if device.type == "cuda":
        optimizer_options["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **optimizer_options)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    disk_weights = torch.linspace(0.85, 1.25, 10, device=device).view(1, 10, 1)
    loss_options = {
        "beta_cm": args.huber_beta_cm,
        "disk_weights": disk_weights,
        "segment_weight": args.segment_weight,
        "length_weight": args.length_weight,
        "tangent_weight": args.tangent_weight,
        "curvature_weight": args.curvature_weight,
        "orientation_weight": args.orientation_weight,
    }

    print("========== Static Cosserat Shape Transformer ==========")
    print(f"CSV: {args.csv}")
    print(f"Rows: source={data.source_rows}, valid={count}, dropped={data.dropped_rows}")
    print(f"Train/Validation/Test: {len(train_indices)}/{len(validation_indices)}/{len(test_indices)}")
    print(f"Device: {device}")
    print(f"Model: {model_config}")
    print("Representation: 10 segment vectors -> cumulative Disk1..Disk10 positions")

    best_metric = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience_counter = 0
    history: list[dict[str, float]] = []
    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        current_lr = learning_rate(
            epoch, args.epochs, args.lr, args.warmup_epochs, args.eta_min_ratio
        )
        set_optimizer_lr(optimizer, current_lr)
        model.train()
        train_loss_sum = 0.0
        train_examples = 0
        for inputs, positions, segments, orientations in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            segments = segments.to(device, non_blocking=True)
            orientations = orientations.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                prediction = model(inputs)
            loss, _ = compute_loss(
                prediction, positions, segments, orientations, **loss_options
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item()) * inputs.shape[0]
            train_examples += inputs.shape[0]

        validation = evaluate(model, validation_loader, device, loss_options)
        train_loss = train_loss_sum / max(train_examples, 1)
        record = {
            "epoch": float(epoch),
            "learning_rate": float(current_lr),
            "train_loss": float(train_loss),
            **{f"validation_{key}": float(value) for key, value in validation.items()},
        }
        history.append(record)
        metric = validation["coordinate_rmse_cm"]
        improved = metric < best_metric - 1e-6
        if improved:
            best_metric = metric
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0 or improved:
            marker = " *" if improved else ""
            print(
                f"[Epoch {epoch:03d}] train={train_loss:.6f} "
                f"val={validation['loss']:.6f} "
                f"coord_RMSE={metric:.5f} cm lr={current_lr:.2e}{marker}",
                flush=True,
            )
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    training_seconds = time.perf_counter() - training_start
    if best_state is None:
        raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    model.to(device)

    # Persist the best weights and split before optional summary/benchmark work.
    # This keeps a completed training run recoverable if a downstream diagnostic
    # encounters a dataset-specific edge case.
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "input_mean": input_mean,
        "input_std": input_std,
        "segment_mean_cm": segment_mean,
        "segment_std_cm": segment_std,
        "model_variant": "static_shape_transformer_segment_chain_v1",
        "input_features": [
            "lact_m", "sin_angle", "cos_angle", "sin_delta_angle",
            "cos_delta_angle", "arc_coordinate", "lact_times_arc",
            "is_base", "is_tip"
        ],
        "output": "Disk1..Disk10 positions in cm reconstructed from 10 segment vectors",
        "dataset_csv": str(args.csv),
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, args.out_dir / "static_shape_transformer.pt")
    with (args.out_dir / "history.json").open("w", encoding="utf-8") as destination:
        json.dump(history, destination, indent=2, ensure_ascii=False)
    np.savez_compressed(
        args.out_dir / "split_indices.npz",
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
    )

    test_tokens = tokens[test_indices]
    predicted_positions, predicted_orientations = predict(
        model, test_tokens, args.eval_batch_size, device
    )
    true_positions = data.positions_cm[test_indices]
    true_orientations = data.orientations[test_indices]
    differences = predicted_positions - true_positions
    coordinate_rmse = float(np.sqrt(np.mean(differences**2)))
    coordinate_mae = float(np.mean(np.abs(differences)))
    euclidean_error = np.linalg.norm(differences, axis=2)
    orientation_dot = np.sum(predicted_orientations * true_orientations, axis=1)
    orientation_error_deg = np.degrees(np.arccos(np.clip(orientation_dot, -1.0, 1.0)))
    predicted_segments = positions_to_segments(predicted_positions)
    true_segments = positions_to_segments(true_positions)
    segment_vector_error = np.linalg.norm(predicted_segments - true_segments, axis=2)
    segment_length_error = np.abs(
        np.linalg.norm(predicted_segments, axis=2)
        - np.linalg.norm(true_segments, axis=2)
    )

    per_disk = {}
    for disk in range(10):
        values = euclidean_error[:, disk]
        per_disk[f"Disk{disk + 1}"] = percentile_summary(values)

    lact_test = data.lact_m[test_indices, 0]
    lact_bins = []
    for lower in np.arange(0.0, 0.05, 0.01):
        upper = lower + 0.01
        mask = (lact_test >= lower) & (lact_test < upper + (1e-12 if upper >= 0.05 else 0.0))
        if not np.any(mask):
            continue
        lact_bins.append(
            {
                "range_m": [float(lower), float(upper)],
                "count": int(mask.sum()),
                "all_disk_error_cm": percentile_summary(euclidean_error[mask]),
                "tip_error_cm": percentile_summary(euclidean_error[mask, -1]),
            }
        )

    batch_one_benchmark = benchmark_inference(
        model, torch.from_numpy(test_tokens[:1]), device
    )
    batch_1024_benchmark = benchmark_inference(
        model, torch.from_numpy(test_tokens[:1024]), device
    )
    metrics = {
        "dataset": {
            "csv_path": str(args.csv),
            "source_rows": data.source_rows,
            "valid_rows": count,
            "dropped_nonfinite_rows": data.dropped_rows,
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
            "test_rows": int(len(test_indices)),
        },
        "model_variant": "static_shape_transformer_segment_chain_v1",
        "model_config": model_config,
        "best_epoch": best_epoch,
        "best_validation_coordinate_rmse_cm": best_metric,
        "training_seconds": training_seconds,
        "test_coordinate_rmse_cm": coordinate_rmse,
        "test_coordinate_mae_cm": coordinate_mae,
        "test_all_disk_euclidean_error_cm": percentile_summary(euclidean_error),
        "test_tip_euclidean_error_cm": percentile_summary(euclidean_error[:, -1]),
        "test_orientation_angle_error_deg": percentile_summary(orientation_error_deg),
        "test_segment_vector_error_cm": percentile_summary(segment_vector_error),
        "test_segment_length_error_cm": percentile_summary(segment_length_error),
        "per_disk_euclidean_error_cm": per_disk,
        "by_lact": lact_bins,
        "inference_benchmark": {
            "device": str(device),
            "batch_1": batch_one_benchmark,
            "batch_1024": batch_1024_benchmark,
        },
        "loss_weights": {
            key: getattr(args, key)
            for key in [
                "segment_weight", "length_weight", "tangent_weight",
                "curvature_weight", "orientation_weight"
            ]
        },
    }

    with (args.out_dir / "metrics.json").open("w", encoding="utf-8") as destination:
        json.dump(metrics, destination, indent=2, ensure_ascii=False)
    np.savez_compressed(
        args.out_dir / "test_predictions.npz",
        sample_ids=data.sample_ids[test_indices],
        lact_m=data.lact_m[test_indices],
        angles_deg=data.angles_deg[test_indices],
        true_positions_cm=true_positions,
        predicted_positions_cm=predicted_positions,
        true_orientation=true_orientations,
        predicted_orientation=predicted_orientations,
    )
    print("================ Final Test Metrics ================")
    print(f"Best epoch: {best_epoch}")
    print(f"Training time: {training_seconds:.1f} s")
    print(f"Coordinate RMSE: {coordinate_rmse:.6f} cm")
    print(f"All-disk Euclidean mean: {metrics['test_all_disk_euclidean_error_cm']['mean']:.6f} cm")
    print(f"All-disk Euclidean P95: {metrics['test_all_disk_euclidean_error_cm']['p95']:.6f} cm")
    print(f"Tip Euclidean mean: {metrics['test_tip_euclidean_error_cm']['mean']:.6f} cm")
    print(f"Tip Euclidean P95: {metrics['test_tip_euclidean_error_cm']['p95']:.6f} cm")
    print(f"Orientation mean: {metrics['test_orientation_angle_error_deg']['mean']:.6f} deg")
    print(f"Checkpoint: {args.out_dir / 'static_shape_transformer.pt'}")


if __name__ == "__main__":
    main()
