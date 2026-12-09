#!/usr/bin/env python3
"""Train a smaller 0930 Transformer from scratch on simulation only.

This is a strict architecture-size ablation.  It uses the same legacy tokens,
seed-42 split, standardization, Smooth-L1 position/orientation losses, optimizer,
and learning-rate schedule as 0930.  No teacher model or distillation is used.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from compare_legacy_transformer_uiuc_gatech import LegacyDiskPositionTransformer
from evaluate_legacy_position_only_hidden_inversion import recreate_splits
from train_0930d_encoder_decoder import (
    DEFAULT_CSV,
    Standardizer,
    TOKEN_MODES,
    build_legacy_tokens,
    distribution,
    learning_rate,
    orientation_angle_deg,
    set_seed,
)
from train_static_shape_transformer import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "compact_0930_transformer"
REFERENCE_PARAMETERS = 6_382_406


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--token-mode",
        choices=TOKEN_MODES,
        default="legacy",
        help=(
            "legacy keeps feature 0 equal to zero; next_angle_delta replaces "
            "it with (theta[j+1]-theta[j])/180 and pads the terminal token "
            "with zero"
        ),
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=576)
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
            "Optional split_indices.npz from a subset dataset. Its validation "
            "and test SampleIDs are preserved exactly; SampleIDs present only "
            "in the current CSV are appended to the training split."
        ),
    )
    parser.add_argument(
        "--initial-state",
        type=Path,
        default=None,
        help=(
            "Optional explicit pre-training model state. When supplied, all "
            "model tensors are loaded strictly after construction instead of "
            "relying on the seed to reproduce initialization."
        ),
    )
    parser.add_argument(
        "--save-initial-state",
        type=Path,
        default=None,
        help="Save the exact pre-training model tensors and their SHA-256 digest.",
    )
    parser.add_argument(
        "--reuse-initial-scalers",
        action="store_true",
        help=(
            "Reuse input, position, and orientation standardizers stored in "
            "--initial-state so the initial network function is unchanged."
        ),
    )
    parser.add_argument(
        "--export-initial-state-only",
        action="store_true",
        help="Save/verify the pre-training state and exit without training.",
    )
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Return a stable digest over tensor names, dtypes, shapes, and bytes."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def extract_model_state(checkpoint: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("initial-state checkpoint must be a dictionary")
    candidate = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("initial-state checkpoint has no model tensors")
    if not all(isinstance(value, torch.Tensor) for value in candidate.values()):
        raise TypeError("initial-state dictionary contains non-tensor values")
    return candidate


def batch_loss(
    model: LegacyDiskPositionTransformer,
    inputs: torch.Tensor,
    positions: torch.Tensor,
    orientations: torch.Tensor,
    *,
    huber_beta: float,
    orientation_weight: float,
) -> torch.Tensor:
    output = model(inputs)
    if output.orientation is None:
        raise RuntimeError("compact 0930 must have an orientation head")
    return F.smooth_l1_loss(
        output.disks, positions, beta=huber_beta
    ) + orientation_weight * F.smooth_l1_loss(
        output.orientation, orientations, beta=huber_beta
    )


def validation_loss(
    model: LegacyDiskPositionTransformer,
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
                    huber_beta=args.huber_beta,
                    orientation_weight=args.orientation_weight,
                )
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict(
    model: LegacyDiskPositionTransformer,
    inputs: np.ndarray,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    position_batches: list[np.ndarray] = []
    orientation_batches: list[np.ndarray] = []
    tensor = torch.from_numpy(inputs)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size].to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                output = model(batch)
            if output.orientation is None:
                raise RuntimeError("orientation output is missing")
            position_batches.append(output.disks.float().cpu().numpy())
            orientation_batches.append(output.orientation.float().cpu().numpy())
    return np.concatenate(position_batches), np.concatenate(orientation_batches)


def main() -> None:
    args = parse_args()
    if args.d_model % args.nhead != 0:
        raise ValueError("d_model must be divisible by nhead")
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
    tokens = build_legacy_tokens(
        lact_m,
        angles_deg,
        token_mode=args.token_mode,
    )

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
    initial_checkpoint: object | None = None
    if args.reuse_initial_scalers:
        if args.initial_state is None:
            raise ValueError("--reuse-initial-scalers requires --initial-state")
        # The checkpoint is produced locally by this training script and stores
        # NumPy standardizer arrays in addition to tensors.  PyTorch 2.6+
        # defaults to weights_only=True, which rejects those trusted arrays.
        initial_checkpoint = torch.load(
            args.initial_state,
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(initial_checkpoint, dict):
            raise TypeError("initial-state checkpoint must be a dictionary")
        scaler_keys = (
            "x_scaler_mean",
            "x_scaler_std",
            "y_scaler_mean",
            "y_scaler_std",
            "ori_scaler_mean",
            "ori_scaler_std",
        )
        missing_scalers = [
            key for key in scaler_keys if key not in initial_checkpoint
        ]
        if missing_scalers:
            raise ValueError(
                f"initial-state checkpoint is missing scalers: {missing_scalers}"
            )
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

    model_config = {
        "in_dim": 7,
        "seq_len": 11,
        "out_shape": [10, 3],
        "predict_orientation": True,
        "readout_token": "last",
        "orientation_out_dim": 3,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "ff_dim": args.ff_dim,
        "dropout": args.dropout,
        "chain_koopman": False,
        "chain_koopman_dim": 64,
        "chain_koopman_weight": 0.0,
        "orientation_loss_weight": args.orientation_weight,
        "token_mode": args.token_mode,
        "token_feature_0": (
            "constant_zero"
            if args.token_mode == "legacy"
            else "next_angle_delta_div_180_terminal_zero"
        ),
    }
    model = LegacyDiskPositionTransformer(
        in_dim=7,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        seq_len=11,
        predict_orientation=True,
        readout_token="last",
        chain_koopman=False,
        chain_koopman_dim=64,
    )
    initialization_source = "pytorch_construction_after_set_seed"
    direct_initial_state_load = args.initial_state is not None
    if args.initial_state is not None:
        if initial_checkpoint is None:
            initial_checkpoint = torch.load(
                args.initial_state,
                map_location="cpu",
                weights_only=False,
            )
        explicit_state = extract_model_state(initial_checkpoint)
        model.load_state_dict(explicit_state, strict=True)
        initialization_source = str(args.initial_state.resolve())

    initial_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    initial_state_digest = state_dict_sha256(initial_state)
    training_mode = (
        "fine_tune_from_explicit_checkpoint"
        if direct_initial_state_load
        else "from_scratch"
    )
    if args.save_initial_state is not None:
        args.save_initial_state.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": initial_state,
                "model_config": model_config,
                "state_dict_sha256": initial_state_digest,
                "construction_seed": args.seed,
                "source": initialization_source,
            },
            args.save_initial_state,
        )
    if args.initial_state is not None and isinstance(initial_checkpoint, dict):
        expected_digest = initial_checkpoint.get("state_dict_sha256")
        if expected_digest is not None and expected_digest != initial_state_digest:
            raise RuntimeError(
                "loaded initialization digest does not match checkpoint metadata: "
                f"expected {expected_digest}, got {initial_state_digest}"
            )

    print(
        f"Initialization: source={initialization_source}; "
        f"direct_load={direct_initial_state_load}; sha256={initial_state_digest}",
        flush=True,
    )
    if args.save_initial_state is not None:
        print(f"initial_state_saved={args.save_initial_state.resolve()}", flush=True)
    if args.export_initial_state_only:
        if args.save_initial_state is None:
            raise ValueError(
                "--export-initial-state-only requires --save-initial-state"
            )
        print("export_initial_state_only=true; training_skipped", flush=True)
        return

    model = model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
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
    print(
        f"========== Compact 0930 Transformer ({training_mode}) =========",
        flush=True,
    )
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
        f"Architecture: d={args.d_model}, heads={args.nhead}, "
        f"layers={args.num_layers}, ff={args.ff_dim}",
        flush=True,
    )
    print(f"Token mode: {args.token_mode}", flush=True)
    print(
        f"Parameters: {parameter_count:,}; reference: {REFERENCE_PARAMETERS:,}; "
        f"retained={parameter_count / REFERENCE_PARAMETERS:.2%}",
        flush=True,
    )
    print("Teacher/distillation: none", flush=True)

    recovery_path = args.out_dir / "best_weights_recovery.pt"
    history_path = args.out_dir / "training_history.json"

    initial_validation_loss = validation_loss(
        model, validation_loader, device, args, amp_enabled
    )
    best_loss = initial_validation_loss
    best_state: dict[str, torch.Tensor] | None = copy.deepcopy(
        {name: value.detach().cpu() for name, value in model.state_dict().items()}
    )
    best_epoch = 0
    wait = 0
    history: list[dict[str, float | int]] = []
    torch.save(
        {
            "epoch": 0,
            "best_validation_loss": best_loss,
            "model_state_dict": best_state,
            "model_config": model_config,
            "x_scaler_mean": x_scaler.mean,
            "x_scaler_std": x_scaler.std,
            "y_scaler_mean": y_scaler.mean,
            "y_scaler_std": y_scaler.std,
            "ori_scaler_mean": orientation_scaler.mean,
            "ori_scaler_std": orientation_scaler.std,
            "teacher_or_distillation_used": False,
            "initial_state_sha256": initial_state_digest,
        },
        recovery_path,
    )
    print(
        f"epoch=000 val={initial_validation_loss:.6f} "
        "(loaded initialization; protected as first best candidate)",
        flush=True,
    )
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
                loss = batch_loss(
                    model,
                    inputs,
                    positions,
                    orientation,
                    huber_beta=args.huber_beta,
                    orientation_weight=args.orientation_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses))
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
        if epoch == 1 or epoch % 5 == 0:
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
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
            torch.save(
                {
                    "epoch": epoch,
                    "best_validation_loss": best_loss,
                    "model_state_dict": best_state,
                    "model_config": model_config,
                    "x_scaler_mean": x_scaler.mean,
                    "x_scaler_std": x_scaler.std,
                    "y_scaler_mean": y_scaler.mean,
                    "y_scaler_std": y_scaler.std,
                    "ori_scaler_mean": orientation_scaler.mean,
                    "ori_scaler_std": orientation_scaler.std,
                    "teacher_or_distillation_used": False,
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

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    prediction_n, orientation_prediction_n = predict(
        model,
        tokens_n[test_indices],
        args.eval_batch_size,
        device,
        amp_enabled,
    )
    prediction = y_scaler.inverse(prediction_n)
    orientation_prediction = orientation_scaler.inverse(orientation_prediction_n)
    orientation_prediction /= np.maximum(
        np.linalg.norm(orientation_prediction, axis=1, keepdims=True), 1e-8
    )
    difference = prediction - positions_cm[test_indices]
    errors_mm = np.linalg.norm(difference, axis=2) * 10.0
    angle_errors = orientation_angle_deg(
        orientation_prediction, orientations[test_indices]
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
        "model_variant": f"compact_0930_transformer_{training_mode}",
        "state_estimation_interface": f"post_token_projection_[B,11,{args.d_model}]",
        "x_scaler_mean": x_scaler.mean,
        "x_scaler_std": x_scaler.std,
        "y_scaler_mean": y_scaler.mean,
        "y_scaler_std": y_scaler.std,
        "ori_scaler_mean": orientation_scaler.mean,
        "ori_scaler_std": orientation_scaler.std,
        "training": {
            "csv": str(args.csv.resolve()),
            "simulation_only": True,
            "teacher_or_distillation_used": False,
            "seed": args.seed,
            "initialization_source": initialization_source,
            "direct_initial_state_load": direct_initial_state_load,
            "reused_initial_scalers": args.reuse_initial_scalers,
            "initial_state_sha256": initial_state_digest,
            "initial_validation_loss": initial_validation_loss,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "training_seconds": training_seconds,
        },
    }
    checkpoint_path = args.out_dir / "compact_0930_transformer.pt"
    torch.save(checkpoint, checkpoint_path)
    report = {
        "model": f"compact 0930 Transformer ({training_mode})",
        "model_config": model_config,
        "parameter_count": parameter_count,
        "reference_0930_parameter_count": REFERENCE_PARAMETERS,
        "retained_parameter_fraction": parameter_count / REFERENCE_PARAMETERS,
        "parameter_reduction_fraction": 1.0 - parameter_count / REFERENCE_PARAMETERS,
        "data": {
            "csv": str(args.csv.resolve()),
            "simulation_only_training": True,
            "teacher_or_distillation_used": False,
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
            "initialization_source": initialization_source,
            "direct_initial_state_load": direct_initial_state_load,
            "reused_initial_scalers": args.reuse_initial_scalers,
            "initial_state_sha256": initial_state_digest,
            "initial_validation_loss": initial_validation_loss,
        },
        "test": test_metrics,
    }
    history_path.write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (args.out_dir / "test_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(test_metrics, indent=2), flush=True)
    print(f"saved={checkpoint_path}", flush=True)


if __name__ == "__main__":
    main()
