#!/usr/bin/env python3
"""Train a parameter-matched MLP baseline under the 0930 protocol."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from evaluate_legacy_position_only_hidden_inversion import recreate_splits
from parameter_matched_mlp import DeepParameterMatchedMLP, ParameterMatchedMLP
from train_0930d_encoder_decoder import (
    DEFAULT_CSV,
    Standardizer,
    build_legacy_tokens,
    distribution,
    learning_rate,
    orientation_angle_deg,
    set_seed,
)
from train_static_shape_transformer import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "parameter_matched_mlp_0930"
TARGET_0930_PARAMETERS = 6_382_406


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--token-dim", type=int, default=320)
    parser.add_argument("--trunk-dim", type=int, default=1024)
    parser.add_argument("--bottleneck-dim", type=int, default=1344)
    parser.add_argument("--variant", choices=("shallow", "deep"), default="shallow")
    parser.add_argument("--deep-trunk-dim", type=int, default=768)
    parser.add_argument("--deep-bottleneck-dim", type=int, default=592)
    parser.add_argument("--deep-num-blocks", type=int, default=4)
    parser.add_argument("--target-parameters", type=int, default=TARGET_0930_PARAMETERS)
    parser.add_argument("--parameter-tolerance", type=float, default=0.01)
    parser.add_argument("--print-every", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--huber-beta", type=float, default=0.01)
    parser.add_argument("--orientation-weight", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--reference-split-npz",
        type=Path,
        default=None,
        help=(
            "Optional split_indices.npz from a subset dataset. Preserve its "
            "validation and test SampleIDs and append current-CSV-only rows "
            "to the training split."
        ),
    )
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def batch_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    positions: torch.Tensor,
    orientations: torch.Tensor,
    huber_beta: float,
    orientation_weight: float,
) -> torch.Tensor:
    output = model(inputs)
    return F.smooth_l1_loss(
        output.disks, positions, beta=huber_beta
    ) + orientation_weight * F.smooth_l1_loss(
        output.orientation, orientations, beta=huber_beta
    )


def validation_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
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
                loss = batch_loss(
                    model,
                    inputs,
                    positions,
                    orientations,
                    args.huber_beta,
                    args.orientation_weight,
                )
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict(
    model: nn.Module,
    inputs: np.ndarray,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    positions: list[np.ndarray] = []
    orientations: list[np.ndarray] = []
    tensor = torch.from_numpy(inputs)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size].to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                output = model(batch)
            positions.append(output.disks.float().cpu().numpy())
            orientations.append(output.orientation.float().cpu().numpy())
    return np.concatenate(positions), np.concatenate(orientations)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    amp_enabled = bool(args.amp and device.type == "cuda")

    data = load_dataset(args.csv)
    count = len(data.lact_m)
    if 0 < args.max_samples < count:
        count = args.max_samples
    lact_m = data.lact_m[:count]
    angles_deg = data.angles_deg[:count]
    positions_cm = data.positions_cm[:count]
    orientations = data.orientations[:count]
    sample_ids = data.sample_ids[:count]
    tokens = build_legacy_tokens(lact_m, angles_deg)

    split_strategy = "seeded_random_70_15_15"
    extra_training_rows = 0
    if args.reference_split_npz is None:
        train_indices, validation_indices, test_indices = recreate_splits(
            count, args.seed
        )
    else:
        reference = np.load(args.reference_split_npz)
        required = {"train", "validation", "test", "sample_ids"}
        missing = required.difference(reference.files)
        if missing:
            raise ValueError(
                f"reference split is missing arrays: {sorted(missing)}"
            )
        current_id_to_index = {
            int(sample_id): index for index, sample_id in enumerate(sample_ids)
        }
        if len(current_id_to_index) != len(sample_ids):
            raise ValueError("current CSV contains duplicate SampleID values")
        reference_sample_ids = reference["sample_ids"]
        reference_ids = {int(sample_id) for sample_id in reference_sample_ids}
        missing_ids = reference_ids.difference(current_id_to_index)
        if missing_ids:
            preview = sorted(missing_ids)[:10]
            raise ValueError(
                f"current CSV is missing {len(missing_ids)} reference SampleIDs; "
                f"first values: {preview}"
            )

        def map_reference_indices(key: str) -> np.ndarray:
            ids = reference_sample_ids[reference[key]]
            return np.asarray(
                [current_id_to_index[int(sample_id)] for sample_id in ids],
                dtype=np.int64,
            )

        train_indices = map_reference_indices("train")
        validation_indices = map_reference_indices("validation")
        test_indices = map_reference_indices("test")
        extra_indices = np.asarray(
            [
                index
                for index, sample_id in enumerate(sample_ids)
                if int(sample_id) not in reference_ids
            ],
            dtype=np.int64,
        )
        train_indices = np.concatenate([train_indices, extra_indices])
        extra_training_rows = len(extra_indices)
        split_strategy = "reference_validation_test_plus_extras_in_train"
    x_scaler = Standardizer.fit(tokens[train_indices].reshape(-1, 7))
    y_scaler = Standardizer.fit(positions_cm[train_indices].reshape(-1, 3))
    orientation_scaler = Standardizer.fit(orientations[train_indices])
    tokens_n = x_scaler.transform(tokens)
    positions_n = y_scaler.transform(positions_cm)
    orientations_n = orientation_scaler.transform(orientations)

    def make_dataset(indices: np.ndarray) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(tokens_n[indices]),
            torch.from_numpy(positions_n[indices]),
            torch.from_numpy(orientations_n[indices]),
        )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        make_dataset(train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    validation_loader = DataLoader(
        make_dataset(validation_indices),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    if args.variant == "deep":
        model_config = {
            "in_dim": 7,
            "seq_len": 11,
            "token_dim": args.token_dim,
            "trunk_dim": args.deep_trunk_dim,
            "bottleneck_dim": args.deep_bottleneck_dim,
            "num_blocks": args.deep_num_blocks,
            "output_tokens": 10,
            "dropout": args.dropout,
        }
        model = DeepParameterMatchedMLP(**model_config).to(device)
        model_variant = "deep_parameter_matched_resmlp_0930"
    else:
        model_config = {
            "in_dim": 7,
            "seq_len": 11,
            "token_dim": args.token_dim,
            "trunk_dim": args.trunk_dim,
            "bottleneck_dim": args.bottleneck_dim,
            "output_tokens": 10,
            "dropout": args.dropout,
        }
        model = ParameterMatchedMLP(**model_config).to(device)
        model_variant = "parameter_matched_mlp_0930"
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_difference = (
        parameter_count - args.target_parameters
    ) / args.target_parameters
    if abs(parameter_difference) > args.parameter_tolerance:
        raise ValueError(
            f"MLP parameters {parameter_count:,} differ from target "
            f"{args.target_parameters:,} by "
            f"{parameter_difference:+.2%}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
        sample_ids=sample_ids,
    )
    print("========== Parameter-Matched MLP =========", flush=True)
    print(f"CSV: {args.csv}", flush=True)
    print(
        f"Samples train/val/test: {len(train_indices)}/{len(validation_indices)}/{len(test_indices)}",
        flush=True,
    )
    print(
        f"Split strategy: {split_strategy}; extra training rows: {extra_training_rows}",
        flush=True,
    )
    print(f"Device: {device}; AMP: {amp_enabled}", flush=True)
    print(
        f"Parameters: {parameter_count:,}; target: {args.target_parameters:,}; "
        f"difference: {parameter_difference:+.3%}",
        flush=True,
    )
    print("Teacher/distillation: none", flush=True)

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
        losses: list[float] = []
        for inputs, positions, orientation in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            orientation = orientation.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss = batch_loss(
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
            losses.append(float(loss.item()))

        train_loss = float(np.mean(losses))
        val_loss = validation_loss(
            model, validation_loader, device, args, amp_enabled
        )
        elapsed = time.perf_counter() - start_time
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "learning_rate": current_lr,
                "elapsed_seconds": elapsed,
            }
        )
        if epoch == 1 or epoch % max(1, args.print_every) == 0:
            print(
                f"epoch={epoch:03d} train={train_loss:.6f} val={val_loss:.6f} "
                f"lr={current_lr:.8f} elapsed={elapsed / 60.0:.1f}min",
                flush=True,
            )
        if val_loss < best_loss:
            best_loss = val_loss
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
    prediction_n, orientation_n = predict(
        model, tokens_n[test_indices], args.eval_batch_size, device, amp_enabled
    )
    prediction = y_scaler.inverse(prediction_n)
    predicted_orientation = orientation_scaler.inverse(orientation_n)
    predicted_orientation /= np.maximum(
        np.linalg.norm(predicted_orientation, axis=1, keepdims=True), 1e-8
    )
    difference = prediction - positions_cm[test_indices]
    errors_mm = np.linalg.norm(difference, axis=2) * 10.0
    angle_errors = orientation_angle_deg(
        predicted_orientation, orientations[test_indices]
    )
    test_metrics = {
        "coordinate_rmse_mm": float(np.sqrt(np.mean(difference**2)) * 10.0),
        "coordinate_mae_mm": float(np.mean(np.abs(difference)) * 10.0),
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
        "model_variant": model_variant,
        "state_estimation_interface": "post_token_projection_[B,11,320]",
        "x_scaler_mean": x_scaler.mean,
        "x_scaler_std": x_scaler.std,
        "y_scaler_mean": y_scaler.mean,
        "y_scaler_std": y_scaler.std,
        "ori_scaler_mean": orientation_scaler.mean,
        "ori_scaler_std": orientation_scaler.std,
        "training": {
            "csv": str(args.csv.resolve()),
            "simulation_only": True,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "training_seconds": training_seconds,
        },
    }
    torch.save(checkpoint, args.out_dir / "parameter_matched_mlp.pt")
    report = {
        "model": "parameter-matched MLP baseline",
        "model_config": model_config,
        "parameter_count": parameter_count,
        "target_parameter_count": args.target_parameters,
        "reference_0930_parameter_count": TARGET_0930_PARAMETERS,
        "parameter_difference_fraction": parameter_difference,
        "data": {
            "csv": str(args.csv.resolve()),
            "simulation_only_training": True,
            "rows": count,
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
            "split_seed": args.seed,
            "split_strategy": split_strategy,
            "reference_split_npz": (
                str(args.reference_split_npz.resolve())
                if args.reference_split_npz is not None
                else None
            ),
            "extra_training_rows": extra_training_rows,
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
    print(f"saved={args.out_dir / 'parameter_matched_mlp.pt'}", flush=True)


if __name__ == "__main__":
    main()
