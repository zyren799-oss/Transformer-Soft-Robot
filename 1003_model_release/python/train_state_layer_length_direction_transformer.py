#!/usr/bin/env python3
"""Train the explicit-state length/direction model on an existing CSV only."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from state_layer_length_direction_model import StateLayerLengthDirectionTransformer
from train_static_shape_transformer import (
    build_input_tokens,
    load_dataset,
    percentile_summary,
    positions_to_segments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "state_layer_length_direction_old_data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=768)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--shared-layers", type=int, default=2)
    parser.add_argument("--length-layers", type=int, default=2)
    parser.add_argument("--direction-layers", type=int, default=2)
    parser.add_argument("--orientation-layers", type=int, default=1)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--eta-min-ratio", type=float, default=0.03)
    parser.add_argument("--huber-beta-cm", type=float, default=0.02)
    parser.add_argument("--segment-weight", type=float, default=0.35)
    parser.add_argument("--length-weight", type=float, default=0.25)
    parser.add_argument("--direction-weight", type=float, default=0.25)
    parser.add_argument("--curvature-weight", type=float, default=0.05)
    parser.add_argument("--orientation-weight", type=float, default=0.15)
    parser.add_argument("--max-segment-length-cm", type=float, default=2.7)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--skip-benchmark", action="store_true", help="skip final speed benchmark"
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def recreate_splits(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the old network's sklearn 70/15/15 split exactly."""
    indices = np.arange(count, dtype=np.int64)

    def split(source: np.ndarray, fraction: float) -> tuple[np.ndarray, np.ndarray]:
        permutation = np.random.RandomState(seed).permutation(len(source))
        test_count = int(np.ceil(fraction * len(source)))
        return source[permutation[test_count:]], source[permutation[:test_count]]

    train, temporary = split(indices, 0.30)
    validation, test = split(temporary, 0.50)
    return train, validation, test


def learning_rate(
    epoch: int, total: int, base: float, warmup: int, eta_min_ratio: float
) -> float:
    if epoch <= warmup:
        return base * (0.05 + 0.95 * epoch / max(warmup, 1))
    progress = (epoch - warmup) / max(total - warmup, 1)
    minimum = base * eta_min_ratio
    return minimum + (base - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_loss(
    prediction: tuple[torch.Tensor, ...],
    target_positions: torch.Tensor,
    target_segments: torch.Tensor,
    target_orientation: torch.Tensor,
    disk_weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    positions, lengths, directions, orientation, segments = prediction
    positions = positions.float()
    lengths = lengths.float()
    directions = directions.float()
    orientation = orientation.float()
    segments = segments.float()
    target_positions = target_positions.float()
    target_segments = target_segments.float()
    target_orientation = target_orientation.float()

    target_lengths = torch.linalg.vector_norm(target_segments, dim=-1)
    target_directions = F.normalize(target_segments, dim=-1)
    position = (
        F.smooth_l1_loss(
            positions, target_positions, beta=args.huber_beta_cm, reduction="none"
        )
        * disk_weights
    ).mean()
    segment = F.smooth_l1_loss(
        segments, target_segments, beta=args.huber_beta_cm
    )
    length = F.smooth_l1_loss(
        lengths, target_lengths, beta=args.huber_beta_cm
    )
    direction = (1.0 - (directions * target_directions).sum(-1)).mean()
    predicted_curvature = directions[:, 1:] - directions[:, :-1]
    target_curvature = target_directions[:, 1:] - target_directions[:, :-1]
    curvature = F.smooth_l1_loss(
        predicted_curvature, target_curvature, beta=0.01
    )
    orientation_loss = (
        1.0 - (orientation * target_orientation).sum(-1).clamp(-1.0, 1.0)
    ).mean()
    total = (
        position
        + args.segment_weight * segment
        + args.length_weight * length
        + args.direction_weight * direction
        + args.curvature_weight * curvature
        + args.orientation_weight * orientation_loss
    )
    return total, {
        "position": position,
        "segment": segment,
        "length": length,
        "direction": direction,
        "curvature": curvature,
        "orientation": orientation_loss,
    }


def evaluate_loss(
    model: StateLayerLengthDirectionTransformer,
    loader: DataLoader,
    device: torch.device,
    disk_weights: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, float]:
    totals = {name: 0.0 for name in (
        "loss", "position", "segment", "length", "direction", "curvature", "orientation"
    )}
    examples = 0
    squared_error = 0.0
    model.eval()
    with torch.inference_mode():
        for inputs, positions, segments, orientations in loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            segments = segments.to(device, non_blocking=True)
            orientations = orientations.to(device, non_blocking=True)
            prediction = model(inputs)
            loss, parts = compute_loss(
                prediction, positions, segments, orientations, disk_weights, args
            )
            batch = len(inputs)
            examples += batch
            totals["loss"] += float(loss) * batch
            for key, value in parts.items():
                totals[key] += float(value) * batch
            squared_error += float(((prediction[0].float() - positions.float()) ** 2).sum())
    result = {key: value / max(examples, 1) for key, value in totals.items()}
    result["coordinate_rmse_cm"] = math.sqrt(squared_error / max(examples * 30, 1))
    return result


def predict(
    model: StateLayerLengthDirectionTransformer,
    tokens: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    orientations: list[np.ndarray] = []
    model.eval()
    tensor = torch.from_numpy(tokens)
    with torch.inference_mode():
        for start in range(0, len(tensor), batch_size):
            output = model(tensor[start : start + batch_size].to(device))
            positions.append(output[0].cpu().numpy())
            lengths.append(output[1].cpu().numpy())
            directions.append(output[2].cpu().numpy())
            orientations.append(output[3].cpu().numpy())
    return tuple(np.concatenate(items) for items in (
        positions, lengths, directions, orientations
    ))


def benchmark(
    model: StateLayerLengthDirectionTransformer,
    inputs: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    inputs = inputs.to(device)
    model.eval()
    iterations = 500 if len(inputs) > 1 else 1000
    with torch.inference_mode():
        for _ in range(30):
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "batch_size": int(len(inputs)),
        "milliseconds_per_batch": elapsed * 1000.0 / iterations,
        "samples_per_second": iterations * len(inputs) / elapsed,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args.csv)
    raw_tokens = build_input_tokens(data.lact_m, data.angles_deg)
    target_segments = positions_to_segments(data.positions_cm)
    train_indices, validation_indices, test_indices = recreate_splits(
        len(raw_tokens), args.seed
    )
    input_mean = raw_tokens[train_indices].reshape(-1, 9).mean(0).astype(np.float32)
    input_std = raw_tokens[train_indices].reshape(-1, 9).std(0).astype(np.float32)
    input_std = np.where(input_std < 1e-7, 1.0, input_std).astype(np.float32)
    tokens = ((raw_tokens - input_mean) / input_std).astype(np.float32)

    def loader(indices: np.ndarray, batch: int, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.from_numpy(tokens[indices]),
            torch.from_numpy(data.positions_cm[indices]),
            torch.from_numpy(target_segments[indices]),
            torch.from_numpy(data.orientations[indices]),
        )
        return DataLoader(
            dataset,
            batch_size=batch,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )

    train_loader = loader(train_indices, args.batch_size, True)
    validation_loader = loader(validation_indices, args.eval_batch_size, False)
    model_config = {
        "in_dim": 9,
        "seq_len": 11,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "shared_layers": args.shared_layers,
        "length_layers": args.length_layers,
        "direction_layers": args.direction_layers,
        "orientation_layers": args.orientation_layers,
        "ff_dim": args.ff_dim,
        "dropout": args.dropout,
        "max_segment_length_cm": args.max_segment_length_cm,
        "initial_segment_length_cm": 2.68,
    }
    model = StateLayerLengthDirectionTransformer(**model_config).to(device)
    optimizer_options: dict[str, object] = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    if device.type == "cuda":
        optimizer_options["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **optimizer_options)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    disk_weights = torch.linspace(0.85, 1.25, 10, device=device).view(1, 10, 1)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print("========== Explicit-State Length/Direction Transformer ==========", flush=True)
    print(f"CSV: {args.csv}", flush=True)
    print(
        f"Rows: {len(tokens)}; train/validation/test: "
        f"{len(train_indices)}/{len(validation_indices)}/{len(test_indices)}",
        flush=True,
    )
    print(f"Device: {device}; parameters: {parameter_count:,}", flush=True)
    print(
        f"State layer: 11 x {args.d_model}; segment hard maximum: "
        f"{args.max_segment_length_cm:.3f} cm",
        flush=True,
    )

    best_metric = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience = 0
    history: list[dict[str, float]] = []
    training_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        lr = learning_rate(
            epoch, args.epochs, args.lr, args.warmup_epochs, args.eta_min_ratio
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        train_sum = 0.0
        train_count = 0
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
                prediction, positions, segments, orientations, disk_weights, args
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss) * len(inputs)
            train_count += len(inputs)

        validation = evaluate_loss(
            model, validation_loader, device, disk_weights, args
        )
        train_loss = train_sum / max(train_count, 1)
        metric = validation["coordinate_rmse_cm"]
        record = {
            "epoch": epoch,
            "learning_rate": lr,
            "train_loss": train_loss,
            **{f"validation_{key}": value for key, value in validation.items()},
        }
        history.append(record)
        improved = metric < best_metric - 1e-6
        if improved:
            best_metric = metric
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
        if epoch == 1 or epoch % 5 == 0 or improved:
            print(
                f"[Epoch {epoch:03d}] train={train_loss:.6f} "
                f"val={validation['loss']:.6f} "
                f"coord_RMSE={metric:.5f} cm lr={lr:.2e}"
                f"{' *' if improved else ''}",
                flush=True,
            )
        if patience >= args.patience:
            print(f"Early stop at {epoch}; best={best_epoch}", flush=True)
            break

    training_seconds = time.perf_counter() - training_start
    if best_state is None:
        raise RuntimeError("training produced no valid checkpoint")
    model.load_state_dict(best_state)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "input_mean": input_mean,
        "input_std": input_std,
        "model_variant": "explicit_state_length_direction_branch_transformer_v1",
        "state_layer_shape": [11, args.d_model],
        "dataset_csv": str(args.csv.resolve()),
        "best_epoch": best_epoch,
        "input_features": [
            "lact_m", "sin_angle", "cos_angle", "sin_delta_angle",
            "cos_delta_angle", "arc_coordinate", "lact_times_arc",
            "is_base", "is_tip",
        ],
    }
    checkpoint_path = args.out_dir / "state_layer_length_direction_transformer.pt"
    torch.save(checkpoint, checkpoint_path)
    (args.out_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "split_indices.npz",
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
    )

    predicted_positions, predicted_lengths, predicted_directions, predicted_orientation = predict(
        model, tokens[test_indices], args.eval_batch_size, device
    )
    true_positions = data.positions_cm[test_indices]
    true_segments = target_segments[test_indices]
    true_lengths = np.linalg.norm(true_segments, axis=-1)
    errors_mm = np.linalg.norm(predicted_positions - true_positions, axis=-1) * 10.0
    orientation_dot = np.sum(
        predicted_orientation * data.orientations[test_indices], axis=-1
    )
    orientation_error = np.degrees(np.arccos(np.clip(orientation_dot, -1.0, 1.0)))
    length_error_mm = np.abs(predicted_lengths - true_lengths) * 10.0
    per_disk = {
        f"Disk{index + 1}": percentile_summary(errors_mm[:, index])
        for index in range(10)
    }
    metrics: dict[str, object] = {
        "dataset": {
            "csv": str(args.csv.resolve()),
            "rows": len(tokens),
            "train_rows": len(train_indices),
            "validation_rows": len(validation_indices),
            "test_rows": len(test_indices),
            "split": "old-network-compatible 70/15/15, seed 42",
        },
        "model_variant": checkpoint["model_variant"],
        "model_config": model_config,
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "best_validation_coordinate_rmse_cm": best_metric,
        "training_seconds": training_seconds,
        "test_all_disk_error_mm": percentile_summary(errors_mm),
        "test_tip_error_mm": percentile_summary(errors_mm[:, -1]),
        "test_orientation_error_deg": percentile_summary(orientation_error),
        "test_segment_length_error_mm": percentile_summary(length_error_mm),
        "test_predicted_segment_length_cm": percentile_summary(predicted_lengths),
        "hard_length_bound_satisfied": bool(
            predicted_lengths.max() <= args.max_segment_length_cm + 1e-6
        ),
        "per_disk_error_mm": per_disk,
        "loss_weights": {
            "segment": args.segment_weight,
            "length": args.length_weight,
            "direction": args.direction_weight,
            "curvature": args.curvature_weight,
            "orientation": args.orientation_weight,
        },
    }
    if not args.skip_benchmark:
        metrics["inference_benchmark"] = {
            "device": str(device),
            "batch_1": benchmark(model, torch.from_numpy(tokens[test_indices[:1]]), device),
            "batch_1024": benchmark(
                model, torch.from_numpy(tokens[test_indices[:1024]]), device
            ),
        }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "test_predictions.npz",
        sample_ids=data.sample_ids[test_indices],
        true_positions_cm=true_positions,
        predicted_positions_cm=predicted_positions,
        true_segment_lengths_cm=true_lengths,
        predicted_segment_lengths_cm=predicted_lengths,
        predicted_segment_directions=predicted_directions,
        true_orientation=data.orientations[test_indices],
        predicted_orientation=predicted_orientation,
    )
    print("================ Final Test ================", flush=True)
    print(f"Best epoch: {best_epoch}; training: {training_seconds:.1f} s", flush=True)
    print(
        f"All disks: mean={metrics['test_all_disk_error_mm']['mean']:.3f} mm, "
        f"P90={metrics['test_all_disk_error_mm']['p90']:.3f} mm, "
        f"max={metrics['test_all_disk_error_mm']['max']:.3f} mm",
        flush=True,
    )
    print(
        f"Orientation: mean={metrics['test_orientation_error_deg']['mean']:.3f} deg, "
        f"P90={metrics['test_orientation_error_deg']['p90']:.3f} deg",
        flush=True,
    )
    print(
        f"Predicted segment max={predicted_lengths.max():.9f} cm; "
        f"checkpoint={checkpoint_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
