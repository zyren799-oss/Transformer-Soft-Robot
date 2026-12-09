#!/usr/bin/env python3
"""Fair forward comparison of 1003, residual MLP, and plain_mlp."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare_legacy_transformer_uiuc_gatech import (
    LegacyTipPoseGradientStateEstimator,
)
from estimate_state_from_tip_pose import EstimatorConfig
from evaluate_parameter_matched_mlp import MLPStateEstimator
from plain_mlp import PlainMLP
from train_0930d_encoder_decoder import build_legacy_tokens, distribution
from train_static_shape_transformer import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
DEFAULT_SPLIT = PROJECT_ROOT / "models/report1_mlp_2305k/split_indices.npz"
DEFAULT_TRANSFORMER = PROJECT_ROOT / "models/1003/1003_transformer.pt"
DEFAULT_RESIDUAL_MLP = (
    PROJECT_ROOT / "models/report1_mlp_2305k/parameter_matched_mlp.pt"
)
DEFAULT_PLAIN_MLP = PROJECT_ROOT / "models/plain_mlp/plain_mlp.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/plain_mlp_forward_comparison"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--transformer", type=Path, default=DEFAULT_TRANSFORMER)
    parser.add_argument("--residual-mlp", type=Path, default=DEFAULT_RESIDUAL_MLP)
    parser.add_argument("--plain-mlp", type=Path, default=DEFAULT_PLAIN_MLP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prediction-batch-size", type=int, default=4096)
    parser.add_argument("--timing-batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--timing-iterations", type=int, default=1000)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


class PlainMLPEstimator:
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        if checkpoint.get("model_variant") != "plain_mlp":
            raise ValueError(f"not a plain_mlp checkpoint: {checkpoint_path}")
        config = dict(checkpoint["model_config"])
        config.pop("flattened_input_dim", None)
        self.model = PlainMLP(**config).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval().requires_grad_(False)
        self.device = device
        self.x_mean = torch.as_tensor(
            checkpoint["x_scaler_mean"], dtype=torch.float32, device=device
        ).view(1, 1, 7)
        self.x_std = torch.as_tensor(
            checkpoint["x_scaler_std"], dtype=torch.float32, device=device
        ).view(1, 1, 7)
        self.y_mean = torch.as_tensor(
            checkpoint["y_scaler_mean"], dtype=torch.float32, device=device
        ).view(1, 1, 3)
        self.y_std = torch.as_tensor(
            checkpoint["y_scaler_std"], dtype=torch.float32, device=device
        ).view(1, 1, 3)
        self.orientation_mean = torch.as_tensor(
            checkpoint["ori_scaler_mean"], dtype=torch.float32, device=device
        ).view(1, 3)
        self.orientation_std = torch.as_tensor(
            checkpoint["ori_scaler_std"], dtype=torch.float32, device=device
        ).view(1, 3)

    def normalized_tokens(
        self, pulls: np.ndarray, angles: np.ndarray
    ) -> torch.Tensor:
        pulls = np.asarray(pulls, dtype=np.float32).reshape(-1, 1)
        angles = np.asarray(angles, dtype=np.float32).reshape(-1, 10)
        raw = build_legacy_tokens(pulls, angles, token_mode="legacy")
        tokens = torch.as_tensor(raw, dtype=torch.float32, device=self.device)
        return (tokens - self.x_mean) / self.x_std

    def decode_output(self, output) -> tuple[torch.Tensor, torch.Tensor]:
        positions = output.disks * self.y_std + self.y_mean
        orientation = (
            output.orientation * self.orientation_std + self.orientation_mean
        )
        return positions, F.normalize(orientation, dim=1)


def robust_angle_deg(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    predicted = np.array(predicted, dtype=np.float64, copy=True)
    target = np.array(target, dtype=np.float64, copy=True)
    predicted /= np.linalg.norm(predicted, axis=1, keepdims=True).clip(1e-15)
    target /= np.linalg.norm(target, axis=1, keepdims=True).clip(1e-15)
    cross = np.linalg.norm(np.cross(predicted, target), axis=1)
    dot = np.sum(predicted * target, axis=1)
    return np.rad2deg(np.arctan2(cross, dot))


def metric_bundle(
    prediction_cm: np.ndarray,
    truth_cm: np.ndarray,
    predicted_direction: np.ndarray,
    truth_direction: np.ndarray,
) -> tuple[dict, dict[str, np.ndarray]]:
    difference_cm = prediction_cm - truth_cm
    coordinate_error_mm = difference_cm * 10.0
    disk_error_mm = np.linalg.norm(difference_cm, axis=2) * 10.0
    terminal_error_mm = disk_error_mm[:, -1]
    direction_error_deg = robust_angle_deg(predicted_direction, truth_direction)
    metrics = {
        "coordinate_rmse_mm": float(np.sqrt(np.mean(difference_cm**2)) * 10.0),
        "coordinate_mae_mm": float(np.mean(np.abs(difference_cm)) * 10.0),
        "all_disk_euclidean_error_mm": distribution(disk_error_mm),
        "per_disk_mean_euclidean_error_mm": disk_error_mm.mean(axis=0).tolist(),
        "per_disk_p90_euclidean_error_mm": np.quantile(
            disk_error_mm, 0.90, axis=0
        ).tolist(),
        "terminal_position_error_mm": distribution(terminal_error_mm),
        "terminal_direction_error_deg": distribution(direction_error_deg),
    }
    arrays = {
        "coordinate_error_mm": coordinate_error_mm,
        "disk_error_mm": disk_error_mm,
        "terminal_error_mm": terminal_error_mm,
        "direction_error_deg": direction_error_deg,
    }
    return metrics, arrays


def benchmark(
    callback,
    device: torch.device,
    *,
    amp_enabled: bool,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict:
    samples_ms: list[float] = []
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            for _ in range(warmup):
                callback()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            for _ in range(repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                for _ in range(iterations):
                    callback()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                samples_ms.append(
                    1000.0 * (time.perf_counter() - start) / iterations
                )
    median = float(np.median(samples_ms))
    return {
        "warmup_iterations": warmup,
        "timed_iterations_per_repeat": iterations,
        "repeats": repeats,
        "repeat_latency_ms": samples_ms,
        "median_batch_latency_ms": median,
        "mean_batch_latency_ms": float(np.mean(samples_ms)),
        "samples_per_second_from_median": float(1000.0 / median),
    }


def parameter_count(model: torch.nn.Module) -> int:
    # Estimator wrappers freeze models for evaluation.  Count architectural
    # parameters regardless of the current requires_grad flag.
    return int(sum(p.numel() for p in model.parameters()))


def cpu_name() -> str:
    name = platform.processor()
    if not name and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return name


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    data = load_dataset(args.csv)
    split = np.load(args.split)
    if not np.array_equal(np.asarray(data.sample_ids), split["sample_ids"]):
        raise ValueError("dataset row SampleIDs do not match the fixed split")
    test_indices = np.asarray(split["test"], dtype=np.int64)
    pulls = np.asarray(data.lact_m[test_indices], dtype=np.float32)
    angles = np.asarray(data.angles_deg[test_indices], dtype=np.float32)
    truth = np.asarray(data.positions_cm[test_indices], dtype=np.float64)
    truth_direction = np.asarray(data.orientations[test_indices], dtype=np.float64)

    transformer = LegacyTipPoseGradientStateEstimator(
        args.transformer,
        device=str(device),
        config=EstimatorConfig(steps=1),
    )
    residual_mlp = MLPStateEstimator(args.residual_mlp, str(device))
    plain_mlp = PlainMLPEstimator(args.plain_mlp, device)

    # The plain baseline must receive exactly the same feature standardization
    # as 1003, not merely a separately fitted approximation.
    scaler_pairs = {
        "input mean": (plain_mlp.x_mean, transformer.x_mean),
        "input std": (plain_mlp.x_std, transformer.x_std),
        "position mean": (plain_mlp.y_mean, transformer.y_mean),
        "position std": (plain_mlp.y_std, transformer.y_std),
        "orientation mean": (
            plain_mlp.orientation_mean,
            transformer.ori_mean,
        ),
        "orientation std": (
            plain_mlp.orientation_std,
            transformer.ori_std,
        ),
    }
    different_scalers = [
        name for name, (plain_value, reference) in scaler_pairs.items()
        if not torch.equal(plain_value, reference)
    ]
    if different_scalers:
        raise RuntimeError(
            "plain_mlp standardizers differ from 1003: "
            + ", ".join(different_scalers)
        )

    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in ("transformer", "residual_mlp", "plain_mlp"):
        position_batches: list[np.ndarray] = []
        direction_batches: list[np.ndarray] = []
        for start in range(0, len(pulls), args.prediction_batch_size):
            stop = start + args.prediction_batch_size
            batch_pulls = pulls[start:stop]
            batch_angles = angles[start:stop]
            with torch.inference_mode(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                if name == "transformer":
                    positions, directions = transformer.forward(
                        torch.as_tensor(batch_pulls, device=device),
                        torch.as_tensor(batch_angles, device=device),
                    )
                elif name == "residual_mlp":
                    pull_t = torch.as_tensor(batch_pulls, device=device)
                    angle_t = torch.as_tensor(batch_angles, device=device)
                    state = residual_mlp.initial_hidden(pull_t, angle_t)
                    positions, directions = residual_mlp.decode(state)
                else:
                    tokens = plain_mlp.normalized_tokens(batch_pulls, batch_angles)
                    positions, directions = plain_mlp.decode_output(
                        plain_mlp.model(tokens)
                    )
            position_batches.append(positions.float().cpu().numpy())
            direction_batches.append(directions.float().cpu().numpy())
        predictions[name] = (
            np.concatenate(position_batches),
            np.concatenate(direction_batches),
        )

    timing_count = args.timing_batch_size
    timing_pulls = np.resize(pulls, timing_count).astype(np.float32)
    timing_angles = np.resize(angles, (timing_count, 10)).astype(np.float32)
    pull_t = torch.as_tensor(timing_pulls, device=device)
    angle_t = torch.as_tensor(timing_angles, device=device)
    transformer_tokens = transformer.build_tokens(pull_t, angle_t)
    residual_tokens = residual_mlp.build_tokens(pull_t, angle_t)
    plain_tokens = plain_mlp.normalized_tokens(timing_pulls, timing_angles)
    timing_callbacks = {
        "transformer": lambda: transformer.model(transformer_tokens),
        "residual_mlp": lambda: residual_mlp.model(residual_tokens),
        "plain_mlp": lambda: plain_mlp.model(plain_tokens),
    }
    models = {
        "transformer": transformer.model,
        "residual_mlp": residual_mlp.model,
        "plain_mlp": plain_mlp.model,
    }

    report_models = {}
    saved_arrays: dict[str, np.ndarray] = {
        "sample_ids": np.asarray(data.sample_ids[test_indices]),
        "pulls_m": pulls,
        "angles_deg": angles,
        "truth_cm": truth,
        "truth_direction": truth_direction,
    }
    for name in ("transformer", "residual_mlp", "plain_mlp"):
        positions, directions = predictions[name]
        metrics, errors = metric_bundle(
            positions, truth, directions, truth_direction
        )
        timing = benchmark(
            timing_callbacks[name],
            device,
            amp_enabled=amp_enabled,
            warmup=args.warmup,
            iterations=args.timing_iterations,
            repeats=args.timing_repeats,
        )
        timing["batch_size"] = timing_count
        timing["precision"] = "float16_autocast" if amp_enabled else "float32"
        timing["scope"] = "model forward only; normalized input resident on device"
        report_models[name] = {
            "parameter_count": parameter_count(models[name]),
            "metrics": metrics,
            "timing": timing,
        }
        saved_arrays[f"{name}_prediction_cm"] = positions
        saved_arrays[f"{name}_direction"] = directions
        for key, values in errors.items():
            saved_arrays[f"{name}_{key}"] = values

    report = {
        "protocol": {
            "purpose": (
                "capacity-matched Transformer versus direct fully connected "
                "baseline; not a strict isolation of attention"
            ),
            "dataset": str(args.csv.resolve()),
            "split": str(args.split.resolve()),
            "held_out_test_samples": len(test_indices),
            "test_sample_ids_fixed_across_models": True,
            "model_selection_uses_test_set": False,
            "device": str(device),
            "precision": "float16_autocast" if amp_enabled else "float32",
            "prediction_batch_size": args.prediction_batch_size,
            "timing_batch_size": timing_count,
            "timing_warmup": args.warmup,
            "timing_iterations_per_repeat": args.timing_iterations,
            "timing_repeats": args.timing_repeats,
        },
        "hardware": {
            "cpu": cpu_name(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
        },
        "models": report_models,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "metrics.json"
    arrays_path = args.output_dir / "predictions_and_errors.npz"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(arrays_path, **saved_arrays)
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={report_path}")
    print(f"saved={arrays_path}")


if __name__ == "__main__":
    main()
