#!/usr/bin/env python3
"""Evaluate gradient state correction on the historical chain-rule model.

No neural network is trained or used.  MATLAB first solves the original
elastic-tendon equilibrium model for the commanded pull and ten disk angles.
The commands and all physical parameters are then frozen.  Online inversion
optimizes a bounded correction to the 10 x 3 segment curvature/torsion state,
using only measured terminal position and terminal direction.  Intermediate
disk positions are reserved for offline scoring.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.io
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compare_legacy_transformer_uiuc_gatech import shape_metrics  # noqa: E402
from estimate_state_from_tip_pose import angular_error_deg, resolve_device  # noqa: E402
from evaluate_large_transformer_real_datasets import load_0429  # noqa: E402
from validate_encoder1_latent_inversion_on_0429 import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)
from validate_uiuc_gatech_tip_pose import summary  # noqa: E402


PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_MATLAB_DIR = PROJECT_ROOT / "matlab"
DEFAULT_LEGACY_MODEL_ROOT = PROJECT_ROOT / "matlab_physics"
DEFAULT_MATLAB = Path("/usr/local/MATLAB/R2025b/bin/matlab")
DEFAULT_COMMANDS_MAT = PROJECT_ROOT / "reports" / "chain_rule_0429_commands.mat"
DEFAULT_PRIORS_MAT = PROJECT_ROOT / "reports" / "chain_rule_0429_priors.mat"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "chain_rule_physical_state_inversion_0429.json"
)
DEFAULT_ARRAYS = (
    PROJECT_ROOT / "reports" / "chain_rule_physical_state_inversion_0429.npz"
)
DEFAULT_0930_REPORT = PROJECT_ROOT / "reports" / "0930_full_h0_adam_0429.json"
TARGET_MM = 5.4
SEGMENT_LENGTH_M = 0.027


@dataclass(frozen=True)
class InversionConfig:
    name: str
    max_state_offset_per_m: float
    steps: int = 500
    learning_rate: float = 0.05
    state_prior_weight: float = 0.10
    chain_smoothness_weight: float = 0.10
    output_prior_weight: float = 0.02
    tip_position_sigma_cm: float = 0.10
    tip_orientation_sigma_deg: float = 3.0


def matlab_quote(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def generate_chain_rule_priors(
    pulls: np.ndarray,
    angles: np.ndarray,
    *,
    commands_mat: Path,
    priors_mat: Path,
    matlab_executable: Path,
    matlab_dir: Path,
    legacy_model_root: Path,
) -> None:
    commands_mat.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(
        commands_mat,
        {
            "pulls_m": np.asarray(pulls, dtype=np.float64).reshape(-1, 1),
            "angles_deg": np.asarray(angles, dtype=np.float64),
        },
        do_compression=True,
    )
    expression = (
        f"addpath('{matlab_quote(matlab_dir)}'); "
        f"chain_rule_batch_forward('{matlab_quote(commands_mat)}', "
        f"'{matlab_quote(priors_mat)}', "
        f"'{matlab_quote(legacy_model_root)}');"
    )
    subprocess.run(
        [str(matlab_executable), "-batch", expression],
        check=True,
        cwd=legacy_model_root,
    )


def skew(vector: torch.Tensor) -> torch.Tensor:
    """Return skew matrices for [..., 3] vectors."""
    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero), dim=-1
    ).reshape(*vector.shape[:-1], 3, 3)


def chain_rule_kinematics(
    state_per_m: torch.Tensor,
    segment_length_m: float = SEGMENT_LENGTH_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable equivalent of MATLAB strainspaceToNodes.m.

    Args:
        state_per_m: [batch, 10, 3] segment [k1, k2, k3] values.

    Returns:
        positions_cm: [batch, 10, 3], excluding the fixed base.
        terminal_direction: [batch, 3], terminal local +z axis.
    """
    if state_per_m.ndim != 3 or state_per_m.shape[-1] != 3:
        raise ValueError("state_per_m must have shape [batch, segments, 3]")
    batch, segments, _ = state_per_m.shape
    dtype = state_per_m.dtype
    device = state_per_m.device
    length = torch.as_tensor(segment_length_m, dtype=dtype, device=device)
    identity = torch.eye(3, dtype=dtype, device=device).view(1, 1, 3, 3)

    uhat = skew(state_per_m)
    uhat2 = uhat @ uhat
    omega = torch.linalg.vector_norm(state_per_m, dim=-1)
    angle = omega * length

    # torch.sinc(x) is sin(pi*x)/(pi*x), including its stable zero limit.
    coefficient_a = length * torch.sinc(angle / math.pi)
    coefficient_b = (
        0.5 * length.square() * torch.sinc(angle / (2.0 * math.pi)).square()
    )
    denominator = angle.abs().clamp_min(1e-8).pow(3)
    coefficient_c_regular = length.pow(3) * (angle - torch.sin(angle)) / denominator
    coefficient_c_taylor = length.pow(3) * (
        1.0 / 6.0 - angle.square() / 120.0 + angle.pow(4) / 5040.0
    )
    coefficient_c = torch.where(
        angle.abs() < 1e-3, coefficient_c_taylor, coefficient_c_regular
    )

    rotation_increment = (
        identity
        + coefficient_a[..., None, None] * uhat
        + coefficient_b[..., None, None] * uhat2
    )
    v_matrix = (
        length * identity
        + coefficient_b[..., None, None] * uhat
        + coefficient_c[..., None, None] * uhat2
    )
    local_translation = v_matrix[..., :, 2]

    rotation = torch.eye(3, dtype=dtype, device=device).repeat(batch, 1, 1)
    position = torch.zeros((batch, 3), dtype=dtype, device=device)
    positions = []
    for segment in range(segments):
        position = position + torch.einsum(
            "bij,bj->bi", rotation, local_translation[:, segment]
        )
        rotation = rotation @ rotation_increment[:, segment]
        positions.append(position)
    positions_cm = torch.stack(positions, dim=1) * 100.0
    terminal_direction = F.normalize(rotation[:, :, 2], dim=-1)
    return positions_cm, terminal_direction


def invert_physical_state(
    prior_state: np.ndarray,
    measured_tip_cm: np.ndarray,
    measured_direction: np.ndarray,
    config: InversionConfig,
    *,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    state0 = torch.as_tensor(prior_state, dtype=torch.float64, device=device)
    tip_target = torch.as_tensor(
        measured_tip_cm, dtype=torch.float64, device=device
    )
    direction_target = F.normalize(
        torch.as_tensor(measured_direction, dtype=torch.float64, device=device), dim=-1
    )
    with torch.no_grad():
        prior_shape, prior_direction = chain_rule_kinematics(state0)

    raw_delta = torch.zeros_like(state0, requires_grad=True)
    optimizer = torch.optim.Adam([raw_delta], lr=config.learning_rate)
    best_loss = torch.full(
        (state0.shape[0],), float("inf"), dtype=torch.float64, device=device
    )
    best_raw_delta = torch.zeros_like(raw_delta)
    chord_sigma = max(
        2.0 * math.sin(math.radians(config.tip_orientation_sigma_deg) / 2.0),
        1e-8,
    )

    start = time.perf_counter()
    for _ in range(config.steps):
        normalized_delta = torch.tanh(raw_delta)
        correction = config.max_state_offset_per_m * normalized_delta
        shape, direction = chain_rule_kinematics(state0 + correction)
        position_loss = (
            (shape[:, -1] - tip_target) / config.tip_position_sigma_cm
        ).square().sum(dim=-1)
        dot = (direction * direction_target).sum(dim=-1).clamp(-1.0, 1.0)
        orientation_loss = 2.0 * (1.0 - dot) / (chord_sigma * chord_sigma)
        state_prior = config.state_prior_weight * normalized_delta.square().mean(
            dim=(1, 2)
        )
        chain_smoothness = config.chain_smoothness_weight * (
            normalized_delta[:, 1:] - normalized_delta[:, :-1]
        ).square().mean(dim=(1, 2))
        output_prior = config.output_prior_weight * (
            shape - prior_shape
        ).square().mean(dim=(1, 2))
        loss = (
            position_loss
            + orientation_loss
            + state_prior
            + chain_smoothness
            + output_prior
        )
        with torch.no_grad():
            improved = loss < best_loss
            best_loss = torch.where(improved, loss, best_loss)
            best_raw_delta[improved] = raw_delta[improved]
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_([raw_delta], 10.0)
        optimizer.step()
    runtime = time.perf_counter() - start

    with torch.no_grad():
        normalized_delta = torch.tanh(best_raw_delta)
        correction = config.max_state_offset_per_m * normalized_delta
        estimated_state = state0 + correction
        shape, direction = chain_rule_kinematics(estimated_state)
        tip_error_mm = torch.linalg.vector_norm(
            shape[:, -1] - tip_target, dim=-1
        ) * 10.0
        direction_error = angular_error_deg(direction, direction_target)
        prior_direction_error = angular_error_deg(prior_direction, direction_target)

    return {
        "prior_shape_cm": prior_shape.cpu().numpy(),
        "prior_direction": prior_direction.cpu().numpy(),
        "prior_direction_error_deg": prior_direction_error.cpu().numpy(),
        "estimated_shape_cm": shape.cpu().numpy(),
        "estimated_direction": direction.cpu().numpy(),
        "estimated_direction_error_deg": direction_error.cpu().numpy(),
        "tip_position_error_mm": tip_error_mm.cpu().numpy(),
        "estimated_state_per_m": estimated_state.cpu().numpy(),
        "state_correction_per_m": correction.cpu().numpy(),
        "absolute_normalized_state_correction": normalized_delta.abs().cpu().numpy(),
        "final_objective": best_loss.cpu().numpy(),
        "runtime_seconds": runtime,
    }


def result_metrics(result: dict, truth: np.ndarray) -> dict:
    correction = np.asarray(result["state_correction_per_m"])
    normalized = np.asarray(result["absolute_normalized_state_correction"])
    return {
        "estimated_shape": shape_metrics(
            np.asarray(result["estimated_shape_cm"]), truth
        ),
        "estimated_orientation_error_deg": summary(
            np.asarray(result["estimated_direction_error_deg"])
        ),
        "state_correction_per_m": {
            "absolute": summary(np.abs(correction).reshape(-1)),
            "rms": float(np.sqrt(np.mean(correction**2))),
            "fraction_at_99pct_bound": float(np.mean(normalized >= 0.99)),
        },
        "terminal_objective": summary(np.asarray(result["final_objective"])),
        "runtime_seconds": float(result["runtime_seconds"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--matlab", type=Path, default=DEFAULT_MATLAB)
    parser.add_argument("--matlab-dir", type=Path, default=DEFAULT_MATLAB_DIR)
    parser.add_argument(
        "--legacy-model-root", type=Path, default=DEFAULT_LEGACY_MODEL_ROOT
    )
    parser.add_argument("--commands-mat", type=Path, default=DEFAULT_COMMANDS_MAT)
    parser.add_argument("--priors-mat", type=Path, default=DEFAULT_PRIORS_MAT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--arrays-output", type=Path, default=DEFAULT_ARRAYS)
    parser.add_argument("--comparison-0930", type=Path, default=DEFAULT_0930_REPORT)
    parser.add_argument("--regenerate-priors", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--state-offsets-per-m",
        type=float,
        nargs="+",
        default=(1.0, 2.0, 5.0, 10.0, 20.0),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arrays = load_0429(args.data_root, args.orientation_utils)
    pulls = np.asarray(arrays["pulls"], dtype=np.float64)
    angles = np.asarray(arrays["angles"], dtype=np.float64)
    truth = np.asarray(arrays["truth"], dtype=np.float64)
    measured_direction = np.asarray(arrays["directions"], dtype=np.float64)
    if args.regenerate_priors or not args.priors_mat.exists():
        generate_chain_rule_priors(
            pulls,
            angles,
            commands_mat=args.commands_mat,
            priors_mat=args.priors_mat,
            matlab_executable=args.matlab,
            matlab_dir=args.matlab_dir,
            legacy_model_root=args.legacy_model_root,
        )

    priors = scipy.io.loadmat(args.priors_mat, squeeze_me=False)
    prior_state = np.asarray(priors["curvatures"], dtype=np.float64)
    matlab_positions = np.asarray(priors["positions_cm"], dtype=np.float64)
    matlab_directions = np.asarray(priors["directions"], dtype=np.float64)
    exitflags = np.asarray(priors["exitflags"], dtype=np.int64).reshape(-1)
    if prior_state.shape != (len(pulls), 10, 3):
        raise ValueError(f"Unexpected prior state shape: {prior_state.shape}")
    if np.any(exitflags <= 0):
        failed = np.flatnonzero(exitflags <= 0).tolist()
        raise RuntimeError(f"MATLAB chain-rule solve failed for cases: {failed}")

    device = resolve_device(args.device)
    with torch.no_grad():
        torch_positions, torch_directions = chain_rule_kinematics(
            torch.as_tensor(prior_state, dtype=torch.float64, device=device)
        )
    torch_positions_np = torch_positions.cpu().numpy()
    torch_directions_np = torch_directions.cpu().numpy()
    geometry_position_difference_mm = float(
        np.max(np.abs(torch_positions_np - matlab_positions)) * 10.0
    )
    direction_dot = np.sum(torch_directions_np * matlab_directions, axis=1)
    geometry_direction_difference_deg = float(
        np.max(np.rad2deg(np.arccos(np.clip(direction_dot, -1.0, 1.0))))
    )

    prior_shape = shape_metrics(matlab_positions, truth)
    prior_direction_error = summary(
        np.rad2deg(
            np.arccos(
                np.clip(np.sum(matlab_directions * measured_direction, axis=1), -1, 1)
            )
        )
    )
    configs = [
        InversionConfig(
            name=f"state_offset_{offset:g}_per_m".replace(".", "p"),
            max_state_offset_per_m=float(offset),
            steps=args.steps,
            learning_rate=args.learning_rate,
        )
        for offset in args.state_offsets_per_m
    ]

    candidate_results = []
    raw_results = []
    for config in configs:
        print(f"Optimizing {config.name} ...", flush=True)
        result = invert_physical_state(
            prior_state,
            truth[:, -1],
            measured_direction,
            config,
            device=device,
        )
        raw_results.append(result)
        metrics = result_metrics(result, truth)
        candidate_results.append({"config": asdict(config), **metrics})
        shape = metrics["estimated_shape"]["all_disks_error_mm"]
        orientation = metrics["estimated_orientation_error_deg"]
        print(
            f"  shape mean={shape['mean']:.3f} mm, P90={shape['p90']:.3f} mm, "
            f"max={shape['max']:.3f} mm, <=5.4={shape['fraction_le_target']:.3f}; "
            f"direction mean={orientation['mean']:.3f} deg",
            flush=True,
        )

    # This diagnostic selection uses only the observed terminal objective, never
    # intermediate-disk ground truth.  It is still labelled exploratory because
    # the same physical records are used for the comparison.
    selected_index = int(
        np.argmin(
            [item["terminal_objective"]["mean"] for item in candidate_results]
        )
    )
    selected = candidate_results[selected_index]
    selected_raw = raw_results[selected_index]
    best_scored_index = int(
        np.argmin(
            [
                item["estimated_shape"]["all_disks_error_mm"]["p90"]
                for item in candidate_results
            ]
        )
    )
    best_scored = candidate_results[best_scored_index]
    report = {
        "protocol": {
            "baseline": "historical chain-rule elastic-tendon physical model",
            "dataset": str(args.data_root.resolve()),
            "num_cases": int(len(pulls)),
            "trained_model_used": False,
            "training_performed": False,
            "physical_commands_held_fixed": True,
            "physical_parameters_held_fixed": True,
            "optimized_variable": (
                "bounded correction to the 10 x 3 segment curvature/torsion state "
                "after the chain-rule equilibrium solve"
            ),
            "observations_used_by_gradient": [
                "measured terminal 3-D position",
                "measured terminal unit direction",
            ],
            "intermediate_disks_used_by_gradient": False,
            "intermediate_disks_used_for_offline_scoring_only": True,
            "selection": (
                "exploratory candidate selected by mean terminal objective only; "
                "intermediate disks are not used"
            ),
            "target": f"pooled moving-disk position error P90 <= {TARGET_MM} mm",
            "matlab_prior_file": str(args.priors_mat.resolve()),
            "matlab_solver_exitflags": exitflags.tolist(),
            "matlab_total_solve_seconds": float(
                np.sum(np.asarray(priors["solve_times_s"]).reshape(-1))
            ),
            "device": str(device),
        },
        "implementation_validation": {
            "max_matlab_vs_pytorch_position_difference_mm": geometry_position_difference_mm,
            "max_matlab_vs_pytorch_direction_difference_deg": geometry_direction_difference_deg,
        },
        "prior_physical_model": {
            "state_per_m": summary(prior_state.reshape(-1)),
            "absolute_state_per_m": summary(np.abs(prior_state).reshape(-1)),
            "shape": prior_shape,
            "orientation_error_deg": prior_direction_error,
        },
        "exploratory_selected_config_name": selected["config"]["name"],
        "exploratory_selected": selected,
        "offline_oracle_best_p90_warning": (
            "This diagnostic uses intermediate-disk ground truth and must not be "
            "reported as an online selection result."
        ),
        "offline_oracle_best_p90": best_scored,
        "candidates": candidate_results,
        "record_ids": arrays["record_ids"],
    }
    if args.comparison_0930.exists():
        comparison = json.loads(args.comparison_0930.read_text(encoding="utf-8"))
        neural_metrics = comparison["metrics"]
        physical_metric = selected["estimated_shape"]["all_disks_error_mm"]
        neural_metric = neural_metrics["estimated_shape"]["all_disks_error_mm"]
        report["comparison_to_0930"] = {
            "report": str(args.comparison_0930.resolve()),
            "same_0429_protocol": True,
            "0930_h0_adam": {
                "shape": neural_metrics["estimated_shape"],
                "orientation_error_deg": neural_metrics[
                    "estimated_orientation_error_deg"
                ],
            },
            "selected_physics_minus_0930": {
                "all_disk_mean_error_mm": float(
                    physical_metric["mean"] - neural_metric["mean"]
                ),
                "all_disk_p90_error_mm": float(
                    physical_metric["p90"] - neural_metric["p90"]
                ),
                "all_disk_max_error_mm": float(
                    physical_metric["max"] - neural_metric["max"]
                ),
                "fraction_le_5p4mm": float(
                    physical_metric["fraction_le_target"]
                    - neural_metric["fraction_le_target"]
                ),
            },
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.arrays_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.arrays_output,
        record_ids=np.asarray(arrays["record_ids"]),
        truth_cm=truth,
        measured_direction=measured_direction,
        prior_state_per_m=prior_state,
        prior_shape_cm=matlab_positions,
        prior_direction=matlab_directions,
        estimated_state_per_m=selected_raw["estimated_state_per_m"],
        estimated_shape_cm=selected_raw["estimated_shape_cm"],
        estimated_direction=selected_raw["estimated_direction"],
        state_correction_per_m=selected_raw["state_correction_per_m"],
    )

    prior_metric = prior_shape["all_disks_error_mm"]
    selected_metric = selected["estimated_shape"]["all_disks_error_mm"]
    print(
        f"Prior chain-rule: mean={prior_metric['mean']:.3f} mm, "
        f"P90={prior_metric['p90']:.3f} mm, max={prior_metric['max']:.3f} mm, "
        f"<=5.4={prior_metric['fraction_le_target']:.3f}"
    )
    print(
        f"Selected {selected['config']['name']}: mean={selected_metric['mean']:.3f} mm, "
        f"P90={selected_metric['p90']:.3f} mm, max={selected_metric['max']:.3f} mm, "
        f"<=5.4={selected_metric['fraction_le_target']:.3f}"
    )
    print(f"Report: {args.output.resolve()}")
    print(f"Arrays: {args.arrays_output.resolve()}")


if __name__ == "__main__":
    main()
