#!/usr/bin/env python3
"""Train the plain four-layer MLP baseline on simulation data only."""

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

from plain_mlp import PlainMLP, closest_width
from train_0930d_encoder_decoder import (
    Standardizer,
    build_legacy_tokens,
    learning_rate,
    set_seed,
)
from train_static_shape_transformer import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
DEFAULT_SPLIT = PROJECT_ROOT / "models/report1_mlp_2305k/split_indices.npz"
DEFAULT_TARGET = PROJECT_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "models/plain_mlp"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--reference-split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--target-checkpoint", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--reuse-initial-scalers", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--hidden-width", type=int, default=0)
    parser.add_argument("--parameter-tolerance", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--huber-beta", type=float, default=0.01)
    parser.add_argument("--orientation-weight", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--print-every", type=int, default=5)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def target_parameter_count(path: Path) -> int:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint has no model_state_dict: {path}")
    return int(sum(value.numel() for value in state.values()))


def exact_split(
    csv_sample_ids: np.ndarray, split_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split = np.load(split_path)
    required = {"train", "validation", "test", "sample_ids"}
    missing = required.difference(split.files)
    if missing:
        raise ValueError(f"split is missing arrays: {sorted(missing)}")
    current_id_to_index = {
        int(sample_id): index for index, sample_id in enumerate(csv_sample_ids)
    }
    if len(current_id_to_index) != len(csv_sample_ids):
        raise ValueError("CSV contains duplicate SampleID values")
    reference_ids = np.asarray(split["sample_ids"])
    if len(reference_ids) != len(csv_sample_ids):
        raise ValueError(
            "reference split and CSV have different row counts: "
            f"{len(reference_ids)} != {len(csv_sample_ids)}"
        )

    def map_indices(key: str) -> np.ndarray:
        ids = reference_ids[np.asarray(split[key], dtype=np.int64)]
        missing_ids = [int(value) for value in ids if int(value) not in current_id_to_index]
        if missing_ids:
            raise ValueError(
                f"CSV is missing {len(missing_ids)} {key} SampleIDs; "
                f"first values: {missing_ids[:10]}"
            )
        return np.asarray(
            [current_id_to_index[int(value)] for value in ids], dtype=np.int64
        )

    train = map_indices("train")
    validation = map_indices("validation")
    test = map_indices("test")
    combined = np.concatenate([train, validation, test])
    if len(combined) != len(csv_sample_ids) or len(np.unique(combined)) != len(combined):
        raise ValueError("reference split is not an exhaustive disjoint CSV partition")
    return train, validation, test


def loss_function(
    model: PlainMLP,
    inputs: torch.Tensor,
    positions: torch.Tensor,
    orientations: torch.Tensor,
    *,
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


def validation_loss(
    model: PlainMLP,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    amp_enabled: bool,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for inputs, positions, orientations in loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            orientations = orientations.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss = loss_function(
                    model,
                    inputs,
                    positions,
                    orientations,
                    huber_beta=args.huber_beta,
                    orientation_weight=args.orientation_weight,
                )
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    amp_enabled = bool(args.amp and device.type == "cuda")

    data = load_dataset(args.csv)
    sample_ids = np.asarray(data.sample_ids)
    train_indices, validation_indices, test_indices = exact_split(
        sample_ids, args.reference_split
    )
    tokens = build_legacy_tokens(data.lact_m, data.angles_deg, token_mode="legacy")
    if tokens.shape[1:] != (11, 7):
        raise ValueError(f"expected 11x7 tokens, got {tokens.shape[1:]}")

    initial_checkpoint = None
    if args.initial_checkpoint is not None:
        initial_checkpoint = torch.load(
            args.initial_checkpoint, map_location="cpu", weights_only=False
        )
    if args.reuse_initial_scalers:
        if initial_checkpoint is None:
            raise ValueError("--reuse-initial-scalers requires --initial-checkpoint")
        x_scaler = Standardizer(
            np.asarray(initial_checkpoint["x_scaler_mean"], dtype=np.float32),
            np.asarray(initial_checkpoint["x_scaler_std"], dtype=np.float32),
        )
        y_scaler = Standardizer(
            np.asarray(initial_checkpoint["y_scaler_mean"], dtype=np.float32),
            np.asarray(initial_checkpoint["y_scaler_std"], dtype=np.float32),
        )
        orientation_scaler = Standardizer(
            np.asarray(initial_checkpoint["ori_scaler_mean"], dtype=np.float32),
            np.asarray(initial_checkpoint["ori_scaler_std"], dtype=np.float32),
        )
    else:
        x_scaler = Standardizer.fit(tokens[train_indices].reshape(-1, 7))
        y_scaler = Standardizer.fit(
            np.asarray(data.positions_cm)[train_indices].reshape(-1, 3)
        )
        orientation_scaler = Standardizer.fit(
            np.asarray(data.orientations)[train_indices]
        )
    tokens_n = x_scaler.transform(tokens)
    positions_n = y_scaler.transform(np.asarray(data.positions_cm))
    orientations_n = orientation_scaler.transform(np.asarray(data.orientations))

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

    target_parameters = target_parameter_count(args.target_checkpoint)
    automatic_width, automatic_parameters = closest_width(target_parameters)
    width = args.hidden_width or automatic_width
    model_config = {
        "input_tokens": 11,
        "input_features": 7,
        "flattened_input_dim": 77,
        "hidden_width": int(width),
        "hidden_layers": 4,
        "output_tokens": 10,
        "dropout": float(args.dropout),
    }
    model = PlainMLP(**{key: model_config[key] for key in (
        "input_tokens", "input_features", "hidden_width", "hidden_layers",
        "output_tokens", "dropout",
    )})
    if initial_checkpoint is not None:
        if initial_checkpoint.get("model_variant") != "plain_mlp":
            raise ValueError("initial checkpoint is not a plain_mlp checkpoint")
        if initial_checkpoint["model_config"] != model_config:
            raise ValueError("initial checkpoint architecture does not match")
        model.load_state_dict(initial_checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    parameter_difference = (parameter_count - target_parameters) / target_parameters
    if abs(parameter_difference) > args.parameter_tolerance:
        raise ValueError(
            f"plain_mlp has {parameter_count:,} parameters, target has "
            f"{target_parameters:,} ({parameter_difference:+.3%})"
        )
    if not args.hidden_width and parameter_count != automatic_parameters:
        raise AssertionError("automatic width parameter count changed unexpectedly")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    initial_val = validation_loss(
        model, validation_loader, device, args, amp_enabled
    )
    best_loss = initial_val
    best_epoch = 0
    best_state = copy.deepcopy(
        {name: value.detach().cpu() for name, value in model.state_dict().items()}
    )
    wait = 0
    history: list[dict[str, float | int]] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
        sample_ids=sample_ids,
    )
    print("========== Plain MLP =========", flush=True)
    print(f"CSV: {args.csv.resolve()}", flush=True)
    print(f"Split: {args.reference_split.resolve()}", flush=True)
    print(
        f"Samples train/val/test: {len(train_indices)}/"
        f"{len(validation_indices)}/{len(test_indices)}",
        flush=True,
    )
    print(f"Device: {device}; AMP: {amp_enabled}", flush=True)
    print(
        f"Architecture: 77 -> {width} -> {width} -> {width} -> {width} -> heads(30,3)",
        flush=True,
    )
    print(
        f"Parameters: {parameter_count:,}; target: {target_parameters:,}; "
        f"difference: {parameter_difference:+.4%}",
        flush=True,
    )
    print(
        f"Initialization: {'from scratch' if initial_checkpoint is None else args.initial_checkpoint.resolve()}",
        flush=True,
    )
    print("Teacher/distillation: none", flush=True)
    print(f"epoch=000 val={initial_val:.8f}", flush=True)

    history_path = args.out_dir / "training_history.json"
    recovery_path = args.out_dir / "best_weights_recovery.pt"
    start = time.perf_counter()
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
        for inputs, positions, orientations in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            positions = positions.to(device, non_blocking=True)
            orientations = orientations.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                loss = loss_function(
                    model,
                    inputs,
                    positions,
                    orientations,
                    huber_beta=args.huber_beta,
                    orientation_weight=args.orientation_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))
        train_loss = float(np.mean(train_losses))
        val_loss = validation_loss(
            model, validation_loader, device, args, amp_enabled
        )
        elapsed = time.perf_counter() - start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "learning_rate": current_lr,
                "elapsed_seconds": elapsed,
            }
        )
        if epoch == 1 or epoch % args.print_every == 0:
            print(
                f"epoch={epoch:03d} train={train_loss:.8f} val={val_loss:.8f} "
                f"lr={current_lr:.8f} elapsed={elapsed/60.0:.1f}min",
                flush=True,
            )
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}
            )
            torch.save(
                {
                    "epoch": best_epoch,
                    "best_validation_loss": best_loss,
                    "model_state_dict": best_state,
                    "model_config": model_config,
                },
                recovery_path,
            )
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print(
                    f"early_stop epoch={epoch} best_epoch={best_epoch}", flush=True
                )
                break

    training_seconds = time.perf_counter() - start
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    training_config = {
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "schedule": "linear warmup then cosine decay",
        "warmup_epochs": args.warmup_epochs,
        "eta_min_ratio": args.eta_min_ratio,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "maximum_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "gradient_clip_norm": args.gradient_clip,
        "dropout": args.dropout,
        "smooth_l1_beta": args.huber_beta,
        "position_loss_weight": 1.0,
        "orientation_loss_weight": args.orientation_weight,
        "amp": amp_enabled,
        "checkpoint_rule": "minimum validation loss",
    }
    checkpoint = {
        "model_state_dict": best_state,
        "model_config": model_config,
        "model_variant": "plain_mlp",
        "x_scaler_mean": x_scaler.mean,
        "x_scaler_std": x_scaler.std,
        "y_scaler_mean": y_scaler.mean,
        "y_scaler_std": y_scaler.std,
        "ori_scaler_mean": orientation_scaler.mean,
        "ori_scaler_std": orientation_scaler.std,
        "training": {
            "csv": str(args.csv.resolve()),
            "split": str(args.reference_split.resolve()),
            "simulation_only": True,
            "teacher_or_distillation_used": False,
            "seed": args.seed,
            "initial_checkpoint": (
                str(args.initial_checkpoint.resolve())
                if args.initial_checkpoint is not None
                else None
            ),
            "initial_checkpoint_training": (
                initial_checkpoint.get("training")
                if isinstance(initial_checkpoint, dict)
                else None
            ),
            "reused_initial_scalers": args.reuse_initial_scalers,
            "initial_validation_loss": initial_val,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "training_seconds": training_seconds,
            "config": training_config,
        },
    }
    checkpoint_path = args.out_dir / "plain_mlp.pt"
    torch.save(checkpoint, checkpoint_path)
    report = {
        "model": "plain_mlp",
        "description": "four-layer fully connected baseline; not a paper reproduction",
        "model_config": model_config,
        "parameter_count": parameter_count,
        "target_transformer_parameters": target_parameters,
        "parameter_difference": parameter_count - target_parameters,
        "parameter_difference_fraction": parameter_difference,
        "data": {
            "csv": str(args.csv.resolve()),
            "split": str(args.reference_split.resolve()),
            "rows": len(sample_ids),
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
            "simulation_only_training": True,
        },
        "training": {
            **training_config,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "initial_validation_loss": initial_val,
            "best_validation_loss": best_loss,
            "training_seconds": training_seconds,
            "initial_checkpoint": (
                str(args.initial_checkpoint.resolve())
                if args.initial_checkpoint is not None
                else None
            ),
            "initial_checkpoint_training": (
                initial_checkpoint.get("training")
                if isinstance(initial_checkpoint, dict)
                else None
            ),
        },
    }
    (args.out_dir / "training_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={checkpoint_path}", flush=True)


if __name__ == "__main__":
    main()
