#!/usr/bin/env python3
"""Evaluate the paper's surrogate baselines under one common protocol."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
LEGACY_ROOT = Path("/home/robot/undergraduation program/PCS & Cosserat 2")
DATASET = (
    LEGACY_ROOT
    / "Data_random_Lact_rotations_100000_1"
    / "all_samples_20260314_045400_uniform_voxel_1mm_first_20260314_235048.csv"
)
MLP_CHECKPOINT = (
    LEGACY_ROOT
    / "NN_forward_results_mlp_all_disks"
    / "forward_all_disks_mlp.pt"
)
RESMLP_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "compact_parameter_matched_mlp_2305k"
    / "parameter_matched_mlp.pt"
)
TRANSFORMER_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "compact_0930_d192_l6_ff576"
    / "compact_0930_transformer.pt"
)
MATLAB_REPORT = (
    LEGACY_ROOT
    / "NN_forward_random_control_matlab_benchmark"
    / "random_control_matlab_benchmark_summary.json"
)
OUTPUT = PROJECT_ROOT / "reports" / "surrogate_performance_compact.json"


class ForwardMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: list[int],
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = in_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous = width
        layers.append(nn.Linear(previous, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, bottleneck)
        self.contract = nn.Linear(bottleneck, width)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = self.norm(hidden)
        residual = self.dropout(self.activation(self.expand(residual)))
        residual = self.dropout(self.contract(residual))
        return hidden + residual


class ResidualOutput(NamedTuple):
    disks: torch.Tensor
    orientation: torch.Tensor
    state: torch.Tensor


class ParameterMatchedResMLP(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        seq_len: int,
        token_dim: int,
        trunk_dim: int,
        bottleneck_dim: int,
        num_blocks: int,
        output_tokens: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.output_tokens = output_tokens
        self.token_projection = nn.Sequential(
            nn.Linear(in_dim, token_dim), nn.LayerNorm(token_dim)
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, token_dim))
        self.input_projection = nn.Linear(seq_len * token_dim, trunk_dim)
        self.input_norm = nn.LayerNorm(trunk_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(trunk_dim, bottleneck_dim, dropout)
                for _ in range(num_blocks)
            ]
        )
        self.output_norm = nn.LayerNorm(trunk_dim)
        self.position_head = nn.Linear(trunk_dim, output_tokens * 3)
        self.orientation_head = nn.Linear(trunk_dim, 3)

    def forward(self, tokens: torch.Tensor) -> ResidualOutput:
        state = self.token_projection(tokens) + self.position_embedding
        hidden = state.flatten(start_dim=1)
        hidden = self.input_dropout(
            self.input_norm(self.activation(self.input_projection(hidden)))
        )
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.output_norm(hidden)
        disks = self.position_head(hidden).view(-1, self.output_tokens, 3)
        return ResidualOutput(disks, self.orientation_head(hidden), state)


class TransformerOutput(NamedTuple):
    disks: torch.Tensor
    orientation: torch.Tensor


class DiskTransformer(nn.Module):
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
        **_: object,
    ) -> None:
        super().__init__()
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
        self.orientation_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

    def forward(self, tokens: torch.Tensor) -> TransformerOutput:
        hidden = self.encoder(
            self.in_proj(tokens) + self.pos_embed[:, : tokens.shape[1]]
        )
        return TransformerOutput(
            disks=self.token_head(hidden)[:, 1:, :],
            orientation=self.orientation_head(hidden[:, -1]),
        )


def normalized(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def column_index(header: list[str], requested: str) -> int:
    key = normalized(requested)
    matches = [i for i, name in enumerate(header) if normalized(name) == key]
    if len(matches) != 1:
        raise KeyError(f"expected one column for {requested!r}, found {matches}")
    return matches[0]


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with DATASET.open("r", newline="", encoding="utf-8") as source:
        header = next(csv.reader(source))
    columns = [column_index(header, "Lact(m)")]
    columns.extend(column_index(header, f"Disk{i}_deg") for i in range(2, 12))
    for disk in range(1, 11):
        columns.extend(
            column_index(header, f"Rot_Disk{disk}_{axis}(cm)") for axis in "XYZ"
        )
    values = np.loadtxt(
        DATASET,
        delimiter=",",
        skiprows=1,
        usecols=columns,
        dtype=np.float32,
        ndmin=2,
    )
    values = values[np.isfinite(values).all(axis=1)]
    return values[:, :1], values[:, 1:11], values[:, 11:].reshape(-1, 10, 3)


def recreate_test_indices(count: int, seed: int = 42) -> np.ndarray:
    indices = np.arange(count, dtype=np.int64)

    def split(source: np.ndarray, fraction: float) -> tuple[np.ndarray, np.ndarray]:
        permutation = np.random.RandomState(seed).permutation(len(source))
        test_count = int(np.ceil(fraction * len(source)))
        return source[permutation[test_count:]], source[permutation[:test_count]]

    _, temporary = split(indices, 0.30)
    _, test = split(temporary, 0.50)
    return test


def build_tokens(pulls: np.ndarray, angles: np.ndarray) -> np.ndarray:
    count = len(pulls)
    full_angles = np.concatenate(
        [np.zeros((count, 1), dtype=np.float32), angles], axis=1
    )
    previous = np.concatenate(
        [np.zeros((count, 1), dtype=np.float32), full_angles[:, :-1]], axis=1
    )
    radians = np.deg2rad(full_angles)
    tokens = np.zeros((count, 11, 7), dtype=np.float32)
    tokens[:, :, 1] = pulls
    tokens[:, :, 2] = np.sin(radians)
    tokens[:, :, 3] = np.cos(radians)
    tokens[:, :, 4] = (full_angles - previous) / 180.0
    tokens[:, :, 5] = np.linspace(0.0, 1.0, 11, dtype=np.float32)
    tokens[:, 0, 6] = 1.0
    return tokens


def batched_prediction(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    *,
    output_kind: str,
    batch_size: int = 4096,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            inputs = torch.as_tensor(
                features[start : start + batch_size], device=device
            )
            output = model(inputs)
            if output_kind in {"resmlp", "transformer"}:
                output = output.disks
            predictions.append(output.detach().cpu().numpy())
    return np.concatenate(predictions)


def error_metrics(prediction_cm: np.ndarray, truth_cm: np.ndarray) -> dict:
    difference = prediction_cm - truth_cm
    euclidean_mm = np.linalg.norm(difference, axis=2) * 10.0
    return {
        "coordinate_rmse_mm": float(np.sqrt(np.mean(difference**2)) * 10.0),
        "coordinate_mae_mm": float(np.mean(np.abs(difference)) * 10.0),
        "euclidean_mean_mm": float(np.mean(euclidean_mm)),
        "euclidean_p90_mm": float(np.quantile(euclidean_mm, 0.90)),
        "per_disk_mean_mm": euclidean_mm.mean(axis=0).tolist(),
        "per_disk_p90_mm": np.quantile(euclidean_mm, 0.90, axis=0).tolist(),
    }


def benchmark_forward(
    model: nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    *,
    warmup: int = 200,
    iterations: int = 1000,
    repeats: int = 5,
) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        measurements = []
        for _ in range(repeats):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iterations):
                    model(sample)
                end.record()
                torch.cuda.synchronize(device)
                measurements.append(start.elapsed_time(end) / iterations)
            else:
                start_time = time.perf_counter()
                for _ in range(iterations):
                    model(sample)
                measurements.append(
                    (time.perf_counter() - start_time) * 1000.0 / iterations
                )
        return float(np.median(measurements))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pulls, angles, positions = load_dataset()
    test_indices = recreate_test_indices(len(pulls))
    pulls_test = pulls[test_indices]
    angles_test = angles[test_indices]
    truth_test = positions[test_indices]

    mlp_checkpoint = torch.load(
        MLP_CHECKPOINT, map_location=device, weights_only=False
    )
    mlp_config = mlp_checkpoint["model_config"]
    mlp = ForwardMLP(
        int(mlp_config["in_dim"]),
        int(mlp_config["out_dim"]),
        list(mlp_config["hidden_dims"]),
        float(mlp_config["dropout"]),
    ).to(device)
    mlp.load_state_dict(mlp_checkpoint["model_state_dict"])
    mlp.eval()
    mlp_features = np.concatenate([pulls_test, angles_test], axis=1)
    mlp_features = (
        mlp_features - np.asarray(mlp_checkpoint["x_scaler_mean"])
    ) / np.asarray(mlp_checkpoint["x_scaler_scale"])
    mlp_prediction = batched_prediction(
        mlp, mlp_features.astype(np.float32), device, output_kind="mlp"
    )
    mlp_prediction = (
        mlp_prediction * np.asarray(mlp_checkpoint["y_scaler_scale"])
        + np.asarray(mlp_checkpoint["y_scaler_mean"])
    ).reshape(-1, 10, 3)

    tokens = build_tokens(pulls_test, angles_test)
    res_checkpoint = torch.load(
        RESMLP_CHECKPOINT, map_location=device, weights_only=False
    )
    resmlp = ParameterMatchedResMLP(**res_checkpoint["model_config"]).to(device)
    resmlp.load_state_dict(res_checkpoint["model_state_dict"])
    resmlp.eval()
    res_features = (
        tokens - np.asarray(res_checkpoint["x_scaler_mean"])
    ) / np.asarray(res_checkpoint["x_scaler_std"])
    res_prediction = batched_prediction(
        resmlp, res_features.astype(np.float32), device, output_kind="resmlp"
    )
    res_prediction = (
        res_prediction * np.asarray(res_checkpoint["y_scaler_std"])
        + np.asarray(res_checkpoint["y_scaler_mean"])
    )

    transformer_checkpoint = torch.load(
        TRANSFORMER_CHECKPOINT, map_location=device, weights_only=False
    )
    transformer = DiskTransformer(**transformer_checkpoint["model_config"]).to(device)
    transformer.load_state_dict(transformer_checkpoint["model_state_dict"])
    transformer.eval()
    transformer_features = (
        tokens - np.asarray(transformer_checkpoint["x_scaler_mean"])
    ) / np.asarray(transformer_checkpoint["x_scaler_std"])
    transformer_prediction = batched_prediction(
        transformer,
        transformer_features.astype(np.float32),
        device,
        output_kind="transformer",
    )
    transformer_prediction = (
        transformer_prediction * np.asarray(transformer_checkpoint["y_scaler_std"])
        + np.asarray(transformer_checkpoint["y_scaler_mean"])
    )

    models = {
        "MLP": {
            "parameter_count": sum(p.numel() for p in mlp.parameters()),
            "metrics": error_metrics(mlp_prediction, truth_test),
            "latency_ms": benchmark_forward(
                mlp,
                torch.as_tensor(mlp_features[:1], dtype=torch.float32, device=device),
                device,
            ),
        },
        "ResMLP": {
            "parameter_count": sum(p.numel() for p in resmlp.parameters()),
            "metrics": error_metrics(res_prediction, truth_test),
            "latency_ms": benchmark_forward(
                resmlp,
                torch.as_tensor(res_features[:1], dtype=torch.float32, device=device),
                device,
            ),
        },
        "Transformer": {
            "parameter_count": sum(p.numel() for p in transformer.parameters()),
            "metrics": error_metrics(transformer_prediction, truth_test),
            "latency_ms": benchmark_forward(
                transformer,
                torch.as_tensor(
                    transformer_features[:1], dtype=torch.float32, device=device
                ),
                device,
            ),
        },
    }

    matlab = json.loads(MATLAB_REPORT.read_text(encoding="utf-8"))
    cpu_name = platform.processor()
    if cpu_name.lower() in {"", "x86_64", "amd64"} and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    report = {
        "protocol": {
            "dataset": str(DATASET),
            "samples": int(len(pulls)),
            "test_samples": int(len(test_indices)),
            "split": "70/15/15, seed 42",
            "neural_timing": "batch size 1; model forward only; 200 warm-up passes; median of five 1000-pass repetitions",
            "matlab_timing": "solver time reported by MATLAB over 10 random controls",
        },
        "hardware": {
            "cpu": cpu_name,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "device": str(device),
            "matlab": "R2025b",
        },
        "models": models,
        "matlab_pcs": {
            "samples": int(matlab["num_samples"]),
            "mean_ms": float(matlab["matlab_solve_ms"]["mean"]),
            "median_ms": float(matlab["matlab_solve_ms"]["median"]),
            "p90_ms": float(matlab["matlab_solve_ms"]["p90"]),
            "source": str(MATLAB_REPORT),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
