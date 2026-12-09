#!/usr/bin/env python3
"""Simulation-selected test-time adaptation methods for the 0930 Transformer.

The Transformer backbone is always frozen.  Method hyperparameters are chosen
on the new-physics simulation validation split and then frozen before the 0429
physical evaluation.  Only terminal position and terminal direction enter the
online objective; intermediate disks are used for simulation selection and
final offline scoring only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare_legacy_transformer_uiuc_gatech import (
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from compare_post_input_latent_inversion_uiuc_gatech import LegacyHiddenAdapter
from estimate_state_from_tip_pose import EstimatorConfig, angular_error_deg
from evaluate_legacy_position_only_hidden_inversion import (
    recreate_splits,
    select_subset,
)
from evaluate_large_transformer_real_datasets import load_0429
from train_static_shape_transformer import DatasetArrays, load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)
from validate_uiuc_gatech_tip_pose import summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "0930_legacy_transformer_orientation"
    / "0930_model.pt"
)
DEFAULT_OLD_CSV = PROJECT_ROOT / "data/simulation/static_1mm_voxel_filtered.csv"
DEFAULT_NEW_CSV = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv"
)
DEFAULT_NEW_SPLIT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer_large_voxel1mm"
    / "split_indices.npz"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "0930_structured_test_time_adaptation.json"
)
DEFAULT_BASIS = (
    PROJECT_ROOT
    / "models"
    / "0930_legacy_transformer_orientation"
    / "h0_feature_pca_basis.npz"
)

POSITION_SIGMA_CM = 0.10
ORIENTATION_SIGMA_DEG = 3.0
LATENT_WEIGHT = 0.10
SMOOTHNESS_WEIGHT = 0.10
OUTPUT_PRIOR_WEIGHT = 0.02


@dataclass(frozen=True)
class LowRankConfig:
    rank: int
    coefficient_bound: float
    steps: int = 300
    learning_rate: float = 0.05


@dataclass(frozen=True)
class AffineConfig:
    mode: str
    bound: float
    steps: int = 300
    learning_rate: float = 0.05


@dataclass(frozen=True)
class LMConfig:
    rank: int
    coefficient_bound: float
    initial_damping: float
    iterations: int = 10


LOW_RANK_CANDIDATES = tuple(
    LowRankConfig(rank=rank, coefficient_bound=bound)
    for rank in (4, 8, 16)
    for bound in (0.5, 1.0, 2.0)
)
AFFINE_CANDIDATES = tuple(
    AffineConfig(mode=mode, bound=bound)
    for mode in ("film", "layernorm_residual")
    for bound in (0.02, 0.05, 0.10, 0.20)
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--old-csv", type=Path, default=DEFAULT_OLD_CSV)
    parser.add_argument("--new-csv", type=Path, default=DEFAULT_NEW_CSV)
    parser.add_argument("--new-split", type=Path, default=DEFAULT_NEW_SPLIT)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--pca-samples", type=int, default=8192)
    parser.add_argument("--selection-samples", type=int, default=128)
    parser.add_argument("--lm-selection-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--basis-output", type=Path, default=DEFAULT_BASIS)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def arrays_from_dataset(data: DatasetArrays, indices: np.ndarray) -> dict:
    return {
        "pulls": data.lact_m[indices],
        "angles": data.angles_deg[indices],
        "truth": data.positions_cm[indices],
        "directions": data.orientations[indices],
    }


def to_tensors(adapter: LegacyHiddenAdapter, arrays: dict) -> dict[str, torch.Tensor]:
    device = adapter.device
    return {
        "pulls": torch.as_tensor(arrays["pulls"], dtype=torch.float32, device=device),
        "angles": torch.as_tensor(arrays["angles"], dtype=torch.float32, device=device),
        "truth": torch.as_tensor(arrays["truth"], dtype=torch.float32, device=device),
        "directions": F.normalize(
            torch.as_tensor(
                arrays["directions"], dtype=torch.float32, device=device
            ),
            dim=1,
        ),
    }


def initial_context(adapter: LegacyHiddenAdapter, tensors: dict) -> dict:
    with torch.no_grad():
        hidden = adapter.initial_hidden(tensors["pulls"], tensors["angles"]).detach()
        prior_shape, prior_direction = adapter.decode(hidden)
    return {
        "hidden": hidden,
        "prior_shape": prior_shape,
        "prior_direction": prior_direction,
    }


def pose_losses(
    shape: torch.Tensor,
    direction: torch.Tensor,
    target_shape: torch.Tensor,
    target_direction: torch.Tensor,
    prior_shape: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    position = ((shape[:, -1] - target_shape[:, -1]) / POSITION_SIGMA_CM).square().sum(dim=1)
    chord_sigma = max(
        2.0 * math.sin(math.radians(ORIENTATION_SIGMA_DEG) / 2.0), 1e-6
    )
    dot = (direction * target_direction).sum(dim=1).clamp(-1.0, 1.0)
    orientation = 2.0 * (1.0 - dot) / (chord_sigma * chord_sigma)
    output_prior = OUTPUT_PRIOR_WEIGHT * (shape - prior_shape).square().mean(
        dim=(1, 2)
    )
    return position + orientation + output_prior, {
        "position": position,
        "orientation": orientation,
        "output_prior": output_prior,
    }


def result_metrics(
    prior_shape: torch.Tensor,
    prior_direction: torch.Tensor,
    shape: torch.Tensor,
    direction: torch.Tensor,
    tensors: dict,
    runtime_seconds: float,
    extra: dict | None = None,
) -> dict:
    truth_np = tensors["truth"].detach().cpu().numpy()
    target_direction = tensors["directions"]
    tip_error_mm = torch.linalg.vector_norm(
        shape[:, -1] - tensors["truth"][:, -1], dim=1
    ) * 10.0
    result = {
        "direct_forward": {
            "shape": shape_metrics(prior_shape.detach().cpu().numpy(), truth_np),
            "orientation_error_deg": summary(
                angular_error_deg(prior_direction, target_direction).detach().cpu().numpy()
            ),
        },
        "estimated": {
            "shape": shape_metrics(shape.detach().cpu().numpy(), truth_np),
            "tip_position_error_mm": summary(tip_error_mm.detach().cpu().numpy()),
            "orientation_error_deg": summary(
                angular_error_deg(direction, target_direction).detach().cpu().numpy()
            ),
        },
        "runtime_seconds": float(runtime_seconds),
    }
    if extra:
        result.update(extra)
    return result


def p90(result: dict) -> float:
    return float(result["estimated"]["shape"]["all_disks_error_mm"]["p90"])


def compute_h0_pca_basis(
    adapter: LegacyHiddenAdapter,
    old_data: DatasetArrays,
    indices: np.ndarray,
    max_rank: int,
    batch_size: int = 512,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    device = adapter.device
    feature_sum = torch.zeros(320, dtype=torch.float64, device=device)
    feature_cross = torch.zeros((320, 320), dtype=torch.float64, device=device)
    count = 0
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        pulls = torch.as_tensor(
            old_data.lact_m[batch_indices], dtype=torch.float32, device=device
        )
        angles = torch.as_tensor(
            old_data.angles_deg[batch_indices], dtype=torch.float32, device=device
        )
        with torch.no_grad():
            hidden = adapter.initial_hidden(pulls, angles).reshape(-1, 320).double()
        feature_sum += hidden.sum(dim=0)
        feature_cross += hidden.T @ hidden
        count += len(hidden)
    mean = feature_sum / count
    covariance = feature_cross / count - torch.outer(mean, mean)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order].clamp_min(0.0)
    basis = eigenvectors[:, order[:max_rank]].float()
    ratios = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
    return (
        basis,
        mean.float().cpu().numpy(),
        ratios.float().cpu().numpy(),
    )


def optimize_low_rank_adam(
    adapter: LegacyHiddenAdapter,
    arrays: dict,
    basis_all: torch.Tensor,
    config: LowRankConfig,
) -> dict:
    tensors = to_tensors(adapter, arrays)
    context = initial_context(adapter, tensors)
    initial = context["hidden"]
    basis = basis_all[:, : config.rank]
    raw = torch.zeros(
        (len(initial), initial.shape[1], config.rank),
        dtype=torch.float32,
        device=adapter.device,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([raw], lr=config.learning_rate)
    best_loss = torch.full((len(initial),), float("inf"), device=adapter.device)
    best_raw = torch.zeros_like(raw)
    start = time.perf_counter()
    for _ in range(config.steps):
        coefficients = config.coefficient_bound * torch.tanh(raw)
        correction = coefficients @ basis.T
        shape, direction = adapter.decode(initial + correction)
        loss, _ = pose_losses(
            shape,
            direction,
            tensors["truth"],
            tensors["directions"],
            context["prior_shape"],
        )
        latent = LATENT_WEIGHT * (
            coefficients / config.coefficient_bound
        ).square().mean(dim=(1, 2))
        smooth = SMOOTHNESS_WEIGHT * (
            (coefficients[:, 1:] - coefficients[:, :-1])
            / config.coefficient_bound
        ).square().mean(dim=(1, 2))
        total = loss + latent + smooth
        with torch.no_grad():
            improved = total < best_loss
            best_loss = torch.where(improved, total, best_loss)
            best_raw[improved] = raw[improved]
        optimizer.zero_grad(set_to_none=True)
        total.mean().backward()
        torch.nn.utils.clip_grad_norm_([raw], 10.0)
        optimizer.step()
    runtime = time.perf_counter() - start
    with torch.no_grad():
        coefficients = config.coefficient_bound * torch.tanh(best_raw)
        correction = coefficients @ basis.T
        shape, direction = adapter.decode(initial + correction)
    return result_metrics(
        context["prior_shape"],
        context["prior_direction"],
        shape,
        direction,
        tensors,
        runtime,
        {
            "config": asdict(config),
            "coefficient_absolute_normalized": summary(
                (coefficients / config.coefficient_bound).abs().cpu().numpy()
            ),
            "correction_l2_per_token": summary(
                torch.linalg.vector_norm(correction, dim=2).cpu().numpy()
            ),
        },
    )


def affine_correction(
    initial: torch.Tensor,
    raw_scale: torch.Tensor,
    raw_shift: torch.Tensor,
    config: AffineConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = config.bound * torch.tanh(raw_scale)
    shift = config.bound * torch.tanh(raw_shift)
    if config.mode == "film":
        correction = initial * scale[:, None, :] + shift[:, None, :]
    elif config.mode == "layernorm_residual":
        normalized = F.layer_norm(initial, (initial.shape[-1],))
        correction = normalized * scale[:, None, :] + shift[:, None, :]
    else:
        raise ValueError(config.mode)
    return correction, scale, shift


def optimize_affine(
    adapter: LegacyHiddenAdapter,
    arrays: dict,
    config: AffineConfig,
) -> dict:
    tensors = to_tensors(adapter, arrays)
    context = initial_context(adapter, tensors)
    initial = context["hidden"]
    raw_scale = torch.zeros(
        (len(initial), initial.shape[-1]),
        dtype=torch.float32,
        device=adapter.device,
        requires_grad=True,
    )
    raw_shift = torch.zeros_like(raw_scale, requires_grad=True)
    optimizer = torch.optim.Adam(
        [raw_scale, raw_shift], lr=config.learning_rate
    )
    best_loss = torch.full((len(initial),), float("inf"), device=adapter.device)
    best_scale = torch.zeros_like(raw_scale)
    best_shift = torch.zeros_like(raw_shift)
    start = time.perf_counter()
    for _ in range(config.steps):
        correction, scale, shift = affine_correction(
            initial, raw_scale, raw_shift, config
        )
        shape, direction = adapter.decode(initial + correction)
        loss, _ = pose_losses(
            shape,
            direction,
            tensors["truth"],
            tensors["directions"],
            context["prior_shape"],
        )
        parameter_prior = LATENT_WEIGHT * 0.5 * (
            (scale / config.bound).square().mean(dim=1)
            + (shift / config.bound).square().mean(dim=1)
        )
        total = loss + parameter_prior
        with torch.no_grad():
            improved = total < best_loss
            best_loss = torch.where(improved, total, best_loss)
            best_scale[improved] = raw_scale[improved]
            best_shift[improved] = raw_shift[improved]
        optimizer.zero_grad(set_to_none=True)
        total.mean().backward()
        torch.nn.utils.clip_grad_norm_([raw_scale, raw_shift], 10.0)
        optimizer.step()
    runtime = time.perf_counter() - start
    with torch.no_grad():
        correction, scale, shift = affine_correction(
            initial, best_scale, best_shift, config
        )
        shape, direction = adapter.decode(initial + correction)
    return result_metrics(
        context["prior_shape"],
        context["prior_direction"],
        shape,
        direction,
        tensors,
        runtime,
        {
            "config": asdict(config),
            "scale_absolute_normalized": summary(
                (scale / config.bound).abs().cpu().numpy()
            ),
            "shift_absolute_normalized": summary(
                (shift / config.bound).abs().cpu().numpy()
            ),
        },
    )


def lm_regularization_matrices(
    rank: int, bound: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    variables = 11 * rank
    identity = torch.eye(variables, dtype=torch.float32, device=device)
    difference = torch.zeros(
        (10 * rank, variables), dtype=torch.float32, device=device
    )
    for token in range(10):
        for feature in range(rank):
            row = token * rank + feature
            difference[row, token * rank + feature] = -1.0
            difference[row, (token + 1) * rank + feature] = 1.0
    latent_hessian = LATENT_WEIGHT / (variables * bound * bound) * identity
    smooth_hessian = (
        SMOOTHNESS_WEIGHT
        / (10 * rank * bound * bound)
        * (difference.T @ difference)
    )
    return latent_hessian, smooth_hessian


def lm_residual(
    adapter: LegacyHiddenAdapter,
    initial: torch.Tensor,
    prior_shape: torch.Tensor,
    target_shape: torch.Tensor,
    target_direction: torch.Tensor,
    basis: torch.Tensor,
    flat_coefficients: torch.Tensor,
) -> torch.Tensor:
    rank = basis.shape[1]
    coefficients = flat_coefficients.reshape(11, rank)
    hidden = initial + (coefficients @ basis.T).unsqueeze(0)
    shape, direction = adapter.decode(hidden)
    chord_sigma = max(
        2.0 * math.sin(math.radians(ORIENTATION_SIGMA_DEG) / 2.0), 1e-6
    )
    position = (shape[0, -1] - target_shape[-1]) / POSITION_SIGMA_CM
    orientation = (direction[0] - target_direction) / chord_sigma
    output_prior = math.sqrt(OUTPUT_PRIOR_WEIGHT / 30.0) * (
        shape[0] - prior_shape
    ).reshape(-1)
    return torch.cat([position, orientation, output_prior])


def lm_objective(
    residual: torch.Tensor,
    coefficients: torch.Tensor,
    latent_hessian: torch.Tensor,
    smooth_hessian: torch.Tensor,
) -> torch.Tensor:
    regularizer = coefficients @ (latent_hessian + smooth_hessian) @ coefficients
    return residual.square().sum() + regularizer


def optimize_low_rank_lm(
    adapter: LegacyHiddenAdapter,
    arrays: dict,
    basis_all: torch.Tensor,
    config: LMConfig,
) -> dict:
    tensors = to_tensors(adapter, arrays)
    context = initial_context(adapter, tensors)
    basis = basis_all[:, : config.rank]
    latent_hessian, smooth_hessian = lm_regularization_matrices(
        config.rank, config.coefficient_bound, adapter.device
    )
    regularization_hessian = latent_hessian + smooth_hessian
    identity = torch.eye(
        11 * config.rank, dtype=torch.float32, device=adapter.device
    )
    final_coefficients = []
    accepted_steps = []
    start = time.perf_counter()
    for sample in range(len(tensors["pulls"])):
        coefficients = torch.zeros(
            11 * config.rank, dtype=torch.float32, device=adapter.device
        )
        damping = float(config.initial_damping)
        accepted = 0

        def residual_function(values: torch.Tensor) -> torch.Tensor:
            return lm_residual(
                adapter,
                context["hidden"][sample : sample + 1],
                context["prior_shape"][sample],
                tensors["truth"][sample],
                tensors["directions"][sample],
                basis,
                values,
            )

        for _ in range(config.iterations):
            coefficients = coefficients.detach().requires_grad_(True)
            residual = residual_function(coefficients)
            try:
                jacobian = torch.autograd.functional.jacobian(
                    residual_function,
                    coefficients,
                    vectorize=True,
                    create_graph=False,
                )
            except RuntimeError:
                jacobian = torch.autograd.functional.jacobian(
                    residual_function,
                    coefficients,
                    vectorize=False,
                    create_graph=False,
                )
            current = lm_objective(
                residual.detach(),
                coefficients.detach(),
                latent_hessian,
                smooth_hessian,
            )
            gradient = (
                jacobian.T @ residual.detach()
                + regularization_hessian @ coefficients.detach()
            )
            hessian = (
                jacobian.T @ jacobian
                + regularization_hessian
                + damping * identity
            )
            try:
                step = torch.linalg.solve(hessian, -gradient)
            except RuntimeError:
                step = torch.linalg.lstsq(hessian, -gradient.unsqueeze(1)).solution[:, 0]
            candidate = (coefficients.detach() + step).clamp(
                -config.coefficient_bound, config.coefficient_bound
            )
            with torch.no_grad():
                candidate_residual = residual_function(candidate)
                candidate_loss = lm_objective(
                    candidate_residual,
                    candidate,
                    latent_hessian,
                    smooth_hessian,
                )
            if candidate_loss < current:
                coefficients = candidate
                damping = max(damping / 3.0, 1e-7)
                accepted += 1
            else:
                coefficients = coefficients.detach()
                damping = min(damping * 10.0, 1e7)
        final_coefficients.append(coefficients.detach().reshape(11, config.rank))
        accepted_steps.append(accepted)
    runtime = time.perf_counter() - start
    coefficient_tensor = torch.stack(final_coefficients)
    correction = coefficient_tensor @ basis.T
    with torch.no_grad():
        shape, direction = adapter.decode(context["hidden"] + correction)
    return result_metrics(
        context["prior_shape"],
        context["prior_direction"],
        shape,
        direction,
        tensors,
        runtime,
        {
            "config": asdict(config),
            "accepted_steps": summary(np.asarray(accepted_steps, dtype=np.float32)),
            "coefficient_absolute_normalized": summary(
                (coefficient_tensor / config.coefficient_bound).abs().cpu().numpy()
            ),
        },
    )


def choose_best(candidates: list[dict]) -> int:
    return min(
        range(len(candidates)),
        key=lambda index: (
            p90(candidates[index]),
            candidates[index]["estimated"]["shape"]["all_disks_error_mm"]["mean"],
        ),
    )


def print_result(prefix: str, result: dict) -> None:
    shape = result["estimated"]["shape"]["all_disks_error_mm"]
    orientation = result["estimated"]["orientation_error_deg"]
    print(
        f"{prefix}: mean={shape['mean']:.3f} mm, P90={shape['p90']:.3f} mm, "
        f"max={shape['max']:.3f} mm, <=5.4={shape['fraction_le_target']:.3f}, "
        f"ori-P90={orientation['p90']:.3f} deg, "
        f"time={result['runtime_seconds']:.2f} s",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    estimator = LegacyTipPoseGradientStateEstimator(
        args.checkpoint,
        device=args.device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=0)

    print("loading old simulation data for the H0 PCA basis", flush=True)
    old_data = load_dataset(args.old_csv)
    old_train, _, _ = recreate_splits(len(old_data.lact_m), seed=42)
    pca_indices = select_subset(old_train, args.pca_samples, rng)
    basis, feature_mean, variance_ratio = compute_h0_pca_basis(
        adapter,
        old_data,
        pca_indices,
        max_rank=max(config.rank for config in LOW_RANK_CANDIDATES),
    )
    args.basis_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.basis_output,
        basis=basis.cpu().numpy(),
        feature_mean=feature_mean,
        explained_variance_ratio=variance_ratio,
        sample_indices=pca_indices,
    )
    del old_data
    print(
        "PCA cumulative variance: "
        + ", ".join(
            f"r{rank}={variance_ratio[:rank].sum():.4f}"
            for rank in (4, 8, 16)
        ),
        flush=True,
    )

    print("loading new-physics simulation validation data", flush=True)
    new_data = load_dataset(args.new_csv)
    split = np.load(args.new_split)
    selection_indices = select_subset(
        split["validation_indices"], args.selection_samples, rng
    )
    selection = arrays_from_dataset(new_data, selection_indices)
    lm_count = min(args.lm_selection_samples, len(selection_indices))
    lm_selection = arrays_from_dataset(new_data, selection_indices[:lm_count])
    del new_data

    low_rank_candidates = []
    for config in LOW_RANK_CANDIDATES:
        result = optimize_low_rank_adam(adapter, selection, basis, config)
        low_rank_candidates.append(result)
        print_result(
            f"select low-rank Adam r={config.rank}, c={config.coefficient_bound}",
            result,
        )
    best_low_rank_index = choose_best(low_rank_candidates)
    selected_low_rank = LowRankConfig(
        **low_rank_candidates[best_low_rank_index]["config"]
    )

    lm_candidates = []
    for damping in (0.001, 0.01, 0.1, 1.0):
        config = LMConfig(
            rank=selected_low_rank.rank,
            coefficient_bound=selected_low_rank.coefficient_bound,
            initial_damping=damping,
        )
        result = optimize_low_rank_lm(adapter, lm_selection, basis, config)
        lm_candidates.append(result)
        print_result(f"select LM damping={damping}", result)
    best_lm_index = choose_best(lm_candidates)
    selected_lm = LMConfig(**lm_candidates[best_lm_index]["config"])

    affine_candidates = []
    for config in AFFINE_CANDIDATES:
        result = optimize_affine(adapter, selection, config)
        affine_candidates.append(result)
        print_result(f"select {config.mode} bound={config.bound}", result)
    best_affine_index = choose_best(affine_candidates)
    selected_affine = AffineConfig(
        **affine_candidates[best_affine_index]["config"]
    )
    selected_affine_by_mode = {}
    selected_affine_indices_by_mode = {}
    for mode in ("film", "layernorm_residual"):
        mode_indices = [
            index
            for index, result in enumerate(affine_candidates)
            if result["config"]["mode"] == mode
        ]
        local_best = choose_best([affine_candidates[index] for index in mode_indices])
        global_best = mode_indices[local_best]
        selected_affine_indices_by_mode[mode] = global_best
        selected_affine_by_mode[mode] = AffineConfig(
            **affine_candidates[global_best]["config"]
        )

    print("loading frozen 0429 physical evaluation", flush=True)
    physical = load_0429(args.data_0429_root, args.orientation_utils)
    physical_arrays = {
        "pulls": physical["pulls"],
        "angles": physical["angles"],
        "truth": physical["truth"],
        "directions": physical["directions"],
    }
    physical_low_rank = optimize_low_rank_adam(
        adapter, physical_arrays, basis, selected_low_rank
    )
    print_result("0429 low-rank Adam", physical_low_rank)
    physical_lm = optimize_low_rank_lm(
        adapter, physical_arrays, basis, selected_lm
    )
    print_result("0429 low-rank LM", physical_lm)
    physical_affine_by_mode = {}
    for mode, config in selected_affine_by_mode.items():
        result = optimize_affine(adapter, physical_arrays, config)
        physical_affine_by_mode[mode] = result
        print_result(f"0429 {mode}", result)

    report = {
        "protocol": {
            "checkpoint": str(args.checkpoint.resolve()),
            "model_name": "0930",
            "network_weights_frozen": True,
            "physical_controls_frozen": True,
            "online_observations": [
                "terminal 3-D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_online": False,
            "method_selection": "new-physics simulation validation only",
            "physical_data_used_for_method_selection": False,
            "pca_source": "old-physics simulation training split only",
            "pca_samples": len(pca_indices),
            "simulation_selection_samples": len(selection_indices),
            "lm_simulation_selection_samples": lm_count,
            "physical_cases": len(physical_arrays["pulls"]),
            "seed": args.seed,
        },
        "pca": {
            "basis_file": str(args.basis_output.resolve()),
            "cumulative_explained_variance": {
                f"rank_{rank}": float(variance_ratio[:rank].sum())
                for rank in (4, 8, 16)
            },
        },
        "simulation_selection": {
            "low_rank_adam": {
                "selected_config": asdict(selected_low_rank),
                "selected_index": best_low_rank_index,
                "candidates": low_rank_candidates,
            },
            "levenberg_marquardt": {
                "selected_config": asdict(selected_lm),
                "selected_index": best_lm_index,
                "candidates": lm_candidates,
            },
            "film_or_layernorm": {
                "selected_config": asdict(selected_affine),
                "selected_index": best_affine_index,
                "selected_config_by_mode": {
                    mode: asdict(config)
                    for mode, config in selected_affine_by_mode.items()
                },
                "selected_index_by_mode": selected_affine_indices_by_mode,
                "candidates": affine_candidates,
            },
        },
        "frozen_0429_evaluation": {
            "record_ids": physical["record_ids"],
            "low_rank_adam": physical_low_rank,
            "levenberg_marquardt": physical_lm,
            "film": physical_affine_by_mode["film"],
            "layernorm_residual": physical_affine_by_mode[
                "layernorm_residual"
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
