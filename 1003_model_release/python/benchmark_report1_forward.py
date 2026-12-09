#!/usr/bin/env python3
"""Benchmark Report 1 Transformer and parameter-matched MLP.

Both models are evaluated on the same held-out SampleIDs from the unfiltered
legacy PCS dataset. The MATLAB chain-rule model supplies the reference shapes
and its solve time is read from a separately generated batch benchmark.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from compare_legacy_transformer_uiuc_gatech import (
    LegacyTipPoseGradientStateEstimator,
)
from estimate_state_from_tip_pose import EstimatorConfig
from evaluate_parameter_matched_mlp import MLPStateEstimator
from train_0930d_encoder_decoder import distribution, orientation_angle_deg
from train_static_shape_transformer import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
TRANSFORMER_CHECKPOINT = (
    PROJECT_ROOT / "models" / "report1" / "report1_transformer.pt"
)
MLP_CHECKPOINT = (
    PROJECT_ROOT / "models" / "report1_mlp_2305k" / "parameter_matched_mlp.pt"
)
SPLIT = PROJECT_ROOT / "models" / "report1_mlp_2305k" / "split_indices.npz"
MATLAB_OUTPUT = PROJECT_ROOT / "reports" / "report1_matlab_benchmark_outputs.mat"
REPORT = PROJECT_ROOT / "reports" / "report1_forward_benchmark.json"
PREDICTIONS = PROJECT_ROOT / "reports" / "report1_forward_predictions.npz"


def predict_transformer(
    estimator: LegacyTipPoseGradientStateEstimator,
    pulls: np.ndarray,
    angles: np.ndarray,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    shapes: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(pulls), batch_size):
            shape, direction = estimator.forward(
                torch.as_tensor(
                    pulls[start : start + batch_size],
                    dtype=torch.float32,
                    device=estimator.device,
                ),
                torch.as_tensor(
                    angles[start : start + batch_size],
                    dtype=torch.float32,
                    device=estimator.device,
                ),
            )
            shapes.append(shape.cpu().numpy())
            directions.append(direction.cpu().numpy())
    return np.concatenate(shapes), np.concatenate(directions)


def predict_mlp(
    estimator: MLPStateEstimator,
    pulls: np.ndarray,
    angles: np.ndarray,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    shapes: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(pulls), batch_size):
            pull_t = torch.as_tensor(
                pulls[start : start + batch_size],
                dtype=torch.float32,
                device=estimator.device,
            )
            angle_t = torch.as_tensor(
                angles[start : start + batch_size],
                dtype=torch.float32,
                device=estimator.device,
            )
            hidden = estimator.initial_hidden(pull_t, angle_t)
            shape, direction = estimator.decode(hidden)
            shapes.append(shape.cpu().numpy())
            directions.append(direction.cpu().numpy())
    return np.concatenate(shapes), np.concatenate(directions)


def metrics(
    prediction_cm: np.ndarray,
    truth_cm: np.ndarray,
    direction_prediction: np.ndarray,
    direction_truth: np.ndarray,
) -> dict:
    difference = prediction_cm - truth_cm
    errors_mm = np.linalg.norm(difference, axis=2) * 10.0
    direction_error = orientation_angle_deg(
        direction_prediction, direction_truth
    )
    return {
        "coordinate_rmse_mm": float(np.sqrt(np.mean(difference**2)) * 10.0),
        "coordinate_mae_mm": float(np.mean(np.abs(difference)) * 10.0),
        "euclidean_all_disks_mm": distribution(errors_mm),
        "per_disk_mean_mm": errors_mm.mean(axis=0).tolist(),
        "per_disk_p90_mm": np.quantile(errors_mm, 0.90, axis=0).tolist(),
        "per_disk_max_mm": errors_mm.max(axis=0).tolist(),
        "orientation_error_deg": distribution(direction_error),
    }


def benchmark_model(
    callback,
    device: torch.device,
    *,
    warmup: int = 200,
    iterations: int = 1000,
    repeats: int = 5,
) -> dict:
    with torch.inference_mode():
        for _ in range(warmup):
            callback()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            for _ in range(iterations):
                callback()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples.append(1000.0 * (time.perf_counter() - start) / iterations)
    return {
        "warmup_iterations": warmup,
        "timed_iterations_per_repeat": iterations,
        "repeats": repeats,
        "repeat_latency_ms": samples,
        "median_latency_ms": float(np.median(samples)),
        "mean_latency_ms": float(np.mean(samples)),
        "frequency_hz_from_median": float(1000.0 / np.median(samples)),
    }


def parameter_count(path: Path) -> int:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return int(sum(value.numel() for value in checkpoint["model_state_dict"].values()))


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_dataset(DATASET)
    split = np.load(SPLIT)
    test_indices = np.asarray(split["test"], dtype=np.int64)
    pulls = np.asarray(data.lact_m[test_indices])
    angles = np.asarray(data.angles_deg[test_indices])
    truth = np.asarray(data.positions_cm[test_indices])
    directions = np.asarray(data.orientations[test_indices])

    transformer = LegacyTipPoseGradientStateEstimator(
        TRANSFORMER_CHECKPOINT,
        device=device,
        config=EstimatorConfig(steps=1),
    )
    mlp = MLPStateEstimator(MLP_CHECKPOINT, device)
    transformer_shape, transformer_direction = predict_transformer(
        transformer, pulls, angles
    )
    mlp_shape, mlp_direction = predict_mlp(mlp, pulls, angles)

    single_pull = torch.as_tensor(
        pulls[:1], dtype=torch.float32, device=transformer.device
    )
    single_angle = torch.as_tensor(
        angles[:1], dtype=torch.float32, device=transformer.device
    )
    transformer_tokens = transformer.build_tokens(single_pull, single_angle)
    mlp_tokens = mlp.build_tokens(single_pull, single_angle)
    neural_timing = {
        "Transformer": benchmark_model(
            lambda: transformer.model(transformer_tokens), transformer.device
        ),
        "MLP": benchmark_model(lambda: mlp.model(mlp_tokens), mlp.device),
    }

    matlab = loadmat(MATLAB_OUTPUT, squeeze_me=True)
    matlab_times_ms = np.asarray(matlab["solve_times_s"], dtype=float).reshape(-1) * 1000.0
    matlab_timing = {
        "samples": int(len(matlab_times_ms)),
        "mean_latency_ms": float(np.mean(matlab_times_ms)),
        "median_latency_ms": float(np.median(matlab_times_ms)),
        "p90_latency_ms": float(np.quantile(matlab_times_ms, 0.90)),
        "min_latency_ms": float(np.min(matlab_times_ms)),
        "max_latency_ms": float(np.max(matlab_times_ms)),
        "frequency_hz_from_median": float(1000.0 / np.median(matlab_times_ms)),
    }

    cpu_name = platform.processor()
    if not cpu_name and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    report = {
        "protocol": {
            "training_and_test_dataset": str(DATASET.resolve()),
            "held_out_test_samples": int(len(test_indices)),
            "test_sample_ids_fixed_across_models": True,
            "simulation_only_training": True,
            "neural_timing": (
                "batch size 1; model forward only; 200 warm-up passes; "
                "median of five 1000-pass repetitions"
            ),
            "matlab_timing": "solver-only time from 20 fixed held-out controls",
        },
        "hardware": {
            "cpu": cpu_name,
            "gpu": (
                torch.cuda.get_device_name(transformer.device)
                if transformer.device.type == "cuda"
                else None
            ),
            "torch": torch.__version__,
            "matlab": "R2025b",
        },
        "models": {
            "Transformer": {
                "parameter_count": parameter_count(TRANSFORMER_CHECKPOINT),
                "metrics": metrics(
                    transformer_shape, truth, transformer_direction, directions
                ),
                "timing": neural_timing["Transformer"],
            },
            "MLP": {
                "parameter_count": parameter_count(MLP_CHECKPOINT),
                "metrics": metrics(mlp_shape, truth, mlp_direction, directions),
                "timing": neural_timing["MLP"],
            },
            "Physics Model": {
                "role": "reference generator",
                "timing": matlab_timing,
            },
        },
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        PREDICTIONS,
        sample_ids=np.asarray(data.sample_ids[test_indices]),
        pulls_m=pulls,
        angles_deg=angles,
        truth_cm=truth,
        truth_direction=directions,
        transformer_cm=transformer_shape,
        transformer_direction=transformer_direction,
        mlp_cm=mlp_shape,
        mlp_direction=mlp_direction,
    )
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved={REPORT}", flush=True)
    print(f"predictions={PREDICTIONS}", flush=True)


if __name__ == "__main__":
    main()
