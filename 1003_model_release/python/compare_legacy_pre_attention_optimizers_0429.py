#!/usr/bin/env python3
"""Compare H0 inverse-gradient optimizers on the 0429 physical data.

The legacy surrogate and commanded controls remain frozen.  Every strategy
updates only the bounded [sample, 11, 320] correction immediately after input
projection and before the first self-attention layer.  The objective observes
only terminal position and direction; intermediate disks are scoring-only.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from compare_post_input_latent_inversion_uiuc_gatech import LegacyHiddenAdapter
from estimate_state_from_tip_pose import EstimatorConfig, angular_error_deg
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
    load_records,
)
from validate_uiuc_gatech_tip_pose import summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "legacy_pre_attention_optimizer_comparison_0429.json"
BOUND = 0.20
LATENT_WEIGHT = 0.10
SMOOTHNESS_WEIGHT = 0.10
OUTPUT_PRIOR_WEIGHT = 0.02
TIP_POSITION_SIGMA_CM = 0.10
TIP_ORIENTATION_SIGMA_DEG = 3.0


@dataclass(frozen=True)
class Strategy:
    name: str
    family: str
    steps: int
    learning_rate: float
    parameterization: str = "tanh"
    cosine: bool = False
    adam_steps: int = 0
    lbfgs_steps: int = 0


STRATEGIES = (
    Strategy("adam_baseline", "adam", 300, 0.05),
    Strategy("adam_cosine", "adam", 500, 0.08, cosine=True),
    Strategy("nadam", "nadam", 400, 0.05),
    Strategy("radam", "radam", 500, 0.05),
    Strategy(
        "adam_lbfgs",
        "adam_lbfgs",
        230,
        0.05,
        adam_steps=150,
        lbfgs_steps=80,
    ),
    Strategy(
        "projected_adam",
        "adam",
        500,
        0.025,
        parameterization="projected",
        cosine=True,
    ),
)


def correction_from_parameter(parameter: torch.Tensor, strategy: Strategy) -> torch.Tensor:
    if strategy.parameterization == "projected":
        return parameter
    return BOUND * torch.tanh(parameter)


def objective_terms(
    adapter: LegacyHiddenAdapter,
    initial: torch.Tensor,
    parameter: torch.Tensor,
    strategy: Strategy,
    prior_shape: torch.Tensor,
    target_tip: torch.Tensor,
    target_direction: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    correction = correction_from_parameter(parameter, strategy)
    shape, direction = adapter.decode(initial + correction)
    position_loss = (
        (shape[:, -1] - target_tip) / TIP_POSITION_SIGMA_CM
    ).square().sum(dim=1)
    chord_sigma = max(
        2.0 * math.sin(math.radians(TIP_ORIENTATION_SIGMA_DEG) / 2.0), 1e-6
    )
    dot = (direction * target_direction).sum(dim=1).clamp(-1.0, 1.0)
    orientation_loss = 2.0 * (1.0 - dot) / (chord_sigma * chord_sigma)
    latent_loss = LATENT_WEIGHT * (correction / BOUND).square().mean(dim=(1, 2))
    smoothness_loss = SMOOTHNESS_WEIGHT * (
        (correction[:, 1:] - correction[:, :-1]) / BOUND
    ).square().mean(dim=(1, 2))
    output_prior_loss = OUTPUT_PRIOR_WEIGHT * (shape - prior_shape).square().mean(
        dim=(1, 2)
    )
    per_sample = (
        position_loss
        + orientation_loss
        + latent_loss
        + smoothness_loss
        + output_prior_loss
    )
    terms = {
        "position": position_loss,
        "orientation": orientation_loss,
        "latent": latent_loss,
        "smoothness": smoothness_loss,
        "output_prior": output_prior_loss,
    }
    return per_sample, shape, direction, terms


def make_optimizer(parameter: torch.Tensor, strategy: Strategy):
    if strategy.family == "nadam":
        return torch.optim.NAdam([parameter], lr=strategy.learning_rate)
    if strategy.family == "radam":
        return torch.optim.RAdam([parameter], lr=strategy.learning_rate)
    return torch.optim.Adam([parameter], lr=strategy.learning_rate)


def run_first_order(
    adapter: LegacyHiddenAdapter,
    initial: torch.Tensor,
    prior_shape: torch.Tensor,
    target_tip: torch.Tensor,
    target_direction: torch.Tensor,
    strategy: Strategy,
    steps: int | None = None,
    parameter: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    if parameter is None:
        parameter = torch.zeros_like(initial, requires_grad=True)
    optimizer = make_optimizer(parameter, strategy)
    total_steps = strategy.steps if steps is None else steps
    scheduler = None
    if strategy.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=strategy.learning_rate * 0.01
        )
    best_loss = torch.full((len(initial),), float("inf"), device=initial.device)
    best_parameter = parameter.detach().clone()
    start = time.perf_counter()
    for _ in range(total_steps):
        per_sample, _, _, _ = objective_terms(
            adapter,
            initial,
            parameter,
            strategy,
            prior_shape,
            target_tip,
            target_direction,
        )
        with torch.no_grad():
            improved = per_sample < best_loss
            best_loss = torch.where(improved, per_sample, best_loss)
            best_parameter[improved] = parameter[improved]
        optimizer.zero_grad(set_to_none=True)
        per_sample.mean().backward()
        torch.nn.utils.clip_grad_norm_([parameter], 10.0)
        optimizer.step()
        if strategy.parameterization == "projected":
            with torch.no_grad():
                parameter.clamp_(-BOUND, BOUND)
        if scheduler is not None:
            scheduler.step()
    return best_parameter, best_loss, time.perf_counter() - start


def run_adam_lbfgs(
    adapter: LegacyHiddenAdapter,
    initial: torch.Tensor,
    prior_shape: torch.Tensor,
    target_tip: torch.Tensor,
    target_direction: torch.Tensor,
    strategy: Strategy,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    warm = Strategy(
        name="adam_warm_start",
        family="adam",
        steps=strategy.adam_steps,
        learning_rate=strategy.learning_rate,
    )
    best_parameter, best_loss, elapsed = run_first_order(
        adapter,
        initial,
        prior_shape,
        target_tip,
        target_direction,
        warm,
    )
    parameter = best_parameter.detach().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [parameter],
        lr=0.8,
        max_iter=strategy.lbfgs_steps,
        max_eval=strategy.lbfgs_steps * 2,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
    )
    start = time.perf_counter()

    def closure():
        nonlocal best_parameter, best_loss
        optimizer.zero_grad(set_to_none=True)
        per_sample, _, _, _ = objective_terms(
            adapter,
            initial,
            parameter,
            strategy,
            prior_shape,
            target_tip,
            target_direction,
        )
        with torch.no_grad():
            improved = per_sample < best_loss
            best_loss = torch.where(improved, per_sample, best_loss)
            best_parameter[improved] = parameter[improved]
        per_sample.mean().backward()
        return per_sample.mean()

    optimizer.step(closure)
    elapsed += time.perf_counter() - start
    return best_parameter, best_loss, elapsed


def score_strategy(
    adapter: LegacyHiddenAdapter,
    initial: torch.Tensor,
    prior_shape: torch.Tensor,
    target_tip: torch.Tensor,
    target_direction: torch.Tensor,
    truth: np.ndarray,
    strategy: Strategy,
) -> dict:
    if strategy.family == "adam_lbfgs":
        best_parameter, best_loss, elapsed = run_adam_lbfgs(
            adapter,
            initial,
            prior_shape,
            target_tip,
            target_direction,
            strategy,
        )
    else:
        best_parameter, best_loss, elapsed = run_first_order(
            adapter,
            initial,
            prior_shape,
            target_tip,
            target_direction,
            strategy,
        )
    with torch.no_grad():
        _, shape, direction, terms = objective_terms(
            adapter,
            initial,
            best_parameter,
            strategy,
            prior_shape,
            target_tip,
            target_direction,
        )
        tip_error_mm = torch.linalg.vector_norm(shape[:, -1] - target_tip, dim=1) * 10.0
        orientation_error = angular_error_deg(direction, target_direction)
        correction = correction_from_parameter(best_parameter, strategy)
    return {
        "strategy": asdict(strategy),
        "shape": shape_metrics(shape.cpu().numpy(), truth),
        "tip_position_error_mm": summary(tip_error_mm.cpu().numpy()),
        "orientation_error_deg": summary(orientation_error.cpu().numpy()),
        "objective": summary(best_loss.cpu().numpy()),
        "objective_terms_mean": {
            name: float(value.mean().item()) for name, value in terms.items()
        },
        "hidden_correction": {
            "absolute_normalized": summary((correction / BOUND).abs().cpu().numpy()),
            "fraction_at_bound": float((correction.abs() >= BOUND * 0.999).float().mean()),
        },
        "runtime_seconds": elapsed,
    }


def main() -> None:
    records = load_records(DEFAULT_DATA_ROOT, DEFAULT_ORIENTATION_UTILS)
    pulls = np.asarray([[record["pull_m"]] for record in records], dtype=np.float32)
    angles = np.stack([record["angles_deg"] for record in records])
    truth = np.stack([record["measured_disks_cm"] for record in records])
    directions = np.stack([record["tip_direction"] for record in records])

    estimator = LegacyTipPoseGradientStateEstimator(
        DEFAULT_LEGACY_POSITION_CHECKPOINT,
        device="auto",
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=0)
    device = adapter.device
    pull_t = torch.as_tensor(pulls, dtype=torch.float32, device=device)
    angle_t = torch.as_tensor(angles, dtype=torch.float32, device=device)
    tip_t = torch.as_tensor(truth[:, -1], dtype=torch.float32, device=device)
    direction_t = F.normalize(
        torch.as_tensor(directions, dtype=torch.float32, device=device), dim=1
    )
    with torch.no_grad():
        initial = adapter.initial_hidden(pull_t, angle_t).detach()
        prior_shape, prior_direction = adapter.decode(initial)

    results = []
    for strategy in STRATEGIES:
        result = score_strategy(
            adapter,
            initial,
            prior_shape,
            tip_t,
            direction_t,
            truth,
            strategy,
        )
        results.append(result)
        metric = result["shape"]["all_disks_error_mm"]
        print(
            f"{strategy.name}: mean={metric['mean']:.4f} mm, "
            f"P90={metric['p90']:.4f} mm, max={metric['max']:.4f} mm, "
            f"<=5.4={metric['fraction_le_target']:.4f}, "
            f"runtime={result['runtime_seconds']:.3f} s",
            flush=True,
        )

    best_index = min(
        range(len(results)),
        key=lambda index: (
            results[index]["shape"]["all_disks_error_mm"]["p90"],
            results[index]["shape"]["all_disks_error_mm"]["mean"],
        ),
    )
    report = {
        "protocol": {
            "checkpoint": str(DEFAULT_LEGACY_POSITION_CHECKPOINT.resolve()),
            "dataset": str(DEFAULT_DATA_ROOT.resolve()),
            "num_cases": len(records),
            "network_training_performed": False,
            "network_weights_frozen": True,
            "physical_controls_frozen": True,
            "optimized_variable": "H0 correction [sample, 11, 320] before first self-attention",
            "observations_used_by_objective": [
                "terminal 3-D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_by_objective": False,
            "intermediate_disks_used_for_scoring_only": True,
            "fixed_bound": BOUND,
            "exploratory_warning": (
                "optimizer comparison is scored on the same 0429 physical set; "
                "a publication choice must be frozen using simulation-only validation"
            ),
        },
        "prior": {
            "shape": shape_metrics(prior_shape.cpu().numpy(), truth),
            "orientation_error_deg": summary(
                angular_error_deg(prior_direction, direction_t).cpu().numpy()
            ),
        },
        "best_exploratory_strategy": results[best_index]["strategy"]["name"],
        "results": results,
    }
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"best exploratory strategy: {report['best_exploratory_strategy']}")
    print(f"report: {DEFAULT_OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
