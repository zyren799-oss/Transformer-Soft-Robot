#!/usr/bin/env python3
"""State estimation by optimizing the first hidden state of plain_mlp.

Only simulated validation shapes select the inversion configuration.  Once
selected, the configuration is frozen for the held-out simulated test set,
independent SOFA equilibria, and 0429 physical captures.  Every inversion uses
only terminal position and terminal direction; intermediate disks are scoring
targets and never enter the objective.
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

from compare_legacy_transformer_uiuc_gatech import shape_metrics
from evaluate_large_transformer_real_datasets import load_0429
from evaluate_plain_mlp_forward import PlainMLPEstimator, robust_angle_deg
from train_0930d_encoder_decoder import distribution
from train_static_shape_transformer import load_dataset
from validate_encoder1_latent_inversion_on_0429 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models/plain_mlp/plain_mlp.pt"
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
DEFAULT_SPLIT = PROJECT_ROOT / "models/plain_mlp/split_indices.npz"
DEFAULT_SOFA = (
    WORKSPACE_ROOT
    / "cosserat_robot_model_project/sofa_softrobot_validation/output/sofa_heldout_50.npz"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/plain_mlp_state_estimation"


@dataclass(frozen=True)
class PlainStateConfig:
    name: str
    steps: int
    learning_rate: float
    max_hidden_offset: float
    hidden_prior_weight: float
    output_prior_weight: float
    tip_position_sigma_cm: float = 0.10
    tip_orientation_sigma_deg: float = 3.0


CANDIDATES = tuple(
    PlainStateConfig(
        name=f"h1_offset_{str(offset).replace('.', 'p')}",
        steps=300,
        learning_rate=0.05,
        max_hidden_offset=offset,
        hidden_prior_weight=0.10,
        output_prior_weight=0.02,
    )
    for offset in (0.02, 0.05, 0.10, 0.20, 0.50, 1.00)
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--sofa", type=Path, default=DEFAULT_SOFA)
    parser.add_argument("--data-0429-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--selection-samples", type=int, default=512)
    parser.add_argument("--selection-seed", type=int, default=1003)
    parser.add_argument("--inversion-batch-size", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


class PlainH1Adapter:
    """Expose the 858-D activation after hidden layer 1 as inverse state."""

    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        self.estimator = PlainMLPEstimator(checkpoint, device)
        self.model = self.estimator.model
        self.device = device
        if len(self.model.hidden) != 12:
            raise ValueError("expected four Linear/GELU/Dropout hidden blocks")

    def initial_state(
        self, pulls: np.ndarray, angles: np.ndarray
    ) -> torch.Tensor:
        tokens = self.estimator.normalized_tokens(pulls, angles)
        flat = tokens.flatten(start_dim=1)
        hidden = flat
        for module in self.model.hidden[:3]:
            hidden = module(hidden)
        return hidden

    def decode(self, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = h1
        for module in self.model.hidden[3:]:
            hidden = module(hidden)
        normalized_positions = self.model.position_head(hidden).view(-1, 10, 3)
        normalized_direction = self.model.orientation_head(hidden)
        positions = (
            normalized_positions * self.estimator.y_std + self.estimator.y_mean
        )
        direction_components = (
            normalized_direction * self.estimator.orientation_std
            + self.estimator.orientation_mean
        )
        return positions, F.normalize(direction_components, dim=1)


def invert_batch(
    adapter: PlainH1Adapter,
    pulls: np.ndarray,
    angles: np.ndarray,
    measured_tip_cm: np.ndarray,
    measured_direction: np.ndarray,
    config: PlainStateConfig,
) -> dict[str, np.ndarray | float]:
    tip_target = torch.as_tensor(
        measured_tip_cm, dtype=torch.float32, device=adapter.device
    )
    direction_target = F.normalize(
        torch.as_tensor(
            measured_direction, dtype=torch.float32, device=adapter.device
        ),
        dim=1,
    )
    with torch.inference_mode():
        initial = adapter.initial_state(pulls, angles)
        prior_shape, prior_direction = adapter.decode(initial)
    initial = initial.detach()
    raw_delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([raw_delta], lr=config.learning_rate)
    best_loss = torch.full(
        (len(pulls),), float("inf"), dtype=torch.float32, device=adapter.device
    )
    best_raw = torch.zeros_like(raw_delta)
    chord_sigma = max(
        2.0 * math.sin(math.radians(config.tip_orientation_sigma_deg) / 2.0),
        1e-6,
    )
    started = time.perf_counter()
    for _ in range(config.steps):
        normalized_delta = torch.tanh(raw_delta)
        correction = config.max_hidden_offset * normalized_delta
        shape, direction = adapter.decode(initial + correction)
        position_loss = (
            (shape[:, -1] - tip_target) / config.tip_position_sigma_cm
        ).square().sum(dim=1)
        dot = (direction * direction_target).sum(dim=1).clamp(-1.0, 1.0)
        orientation_loss = 2.0 * (1.0 - dot) / (chord_sigma * chord_sigma)
        hidden_prior = config.hidden_prior_weight * normalized_delta.square().mean(
            dim=1
        )
        output_prior = config.output_prior_weight * (
            shape - prior_shape
        ).square().mean(dim=(1, 2))
        loss = position_loss + orientation_loss + hidden_prior + output_prior
        with torch.no_grad():
            improved = loss < best_loss
            best_loss = torch.where(improved, loss, best_loss)
            best_raw[improved] = raw_delta[improved]
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_([raw_delta], 10.0)
        optimizer.step()
    runtime = time.perf_counter() - started
    with torch.inference_mode():
        normalized_delta = torch.tanh(best_raw)
        correction = config.max_hidden_offset * normalized_delta
        estimated_shape, estimated_direction = adapter.decode(initial + correction)
    return {
        "prior_shape_cm": prior_shape.cpu().numpy(),
        "prior_direction": prior_direction.cpu().numpy(),
        "estimated_shape_cm": estimated_shape.cpu().numpy(),
        "estimated_direction": estimated_direction.cpu().numpy(),
        "normalized_correction_abs": normalized_delta.abs().cpu().numpy(),
        "final_objective": best_loss.cpu().numpy(),
        "runtime_seconds": runtime,
    }


def invert_dataset(
    adapter: PlainH1Adapter,
    arrays: dict[str, np.ndarray],
    config: PlainStateConfig,
    batch_size: int,
) -> dict[str, np.ndarray | float]:
    collected: dict[str, list[np.ndarray]] = {
        "prior_shape_cm": [],
        "prior_direction": [],
        "estimated_shape_cm": [],
        "estimated_direction": [],
        "normalized_correction_abs": [],
        "final_objective": [],
    }
    runtime = 0.0
    for start in range(0, len(arrays["pulls"]), batch_size):
        stop = start + batch_size
        result = invert_batch(
            adapter,
            arrays["pulls"][start:stop],
            arrays["angles"][start:stop],
            arrays["truth"][start:stop, -1],
            arrays["directions"][start:stop],
            config,
        )
        runtime += float(result["runtime_seconds"])
        for key in collected:
            collected[key].append(np.asarray(result[key]))
    return {
        **{key: np.concatenate(values) for key, values in collected.items()},
        "runtime_seconds": runtime,
    }


def result_metrics(result: dict, truth: np.ndarray, directions: np.ndarray) -> dict:
    prior_direction_error = robust_angle_deg(result["prior_direction"], directions)
    estimated_direction_error = robust_angle_deg(
        result["estimated_direction"], directions
    )
    tip_error_mm = (
        np.linalg.norm(result["estimated_shape_cm"][:, -1] - truth[:, -1], axis=1)
        * 10.0
    )
    correction = np.asarray(result["normalized_correction_abs"])
    return {
        "prior_shape": shape_metrics(result["prior_shape_cm"], truth),
        "estimated_shape": shape_metrics(result["estimated_shape_cm"], truth),
        "prior_orientation_error_deg": distribution(prior_direction_error),
        "estimated_orientation_error_deg": distribution(
            estimated_direction_error
        ),
        "terminal_position_residual_mm": distribution(tip_error_mm),
        "hidden_correction": {
            "absolute_normalized": distribution(correction),
            "fraction_at_99pct_bound": float(np.mean(correction >= 0.99)),
        },
        "terminal_objective": distribution(result["final_objective"]),
        "runtime_seconds": float(result["runtime_seconds"]),
        "runtime_ms_per_case": float(
            1000.0 * result["runtime_seconds"] / len(truth)
        ),
    }


def simulation_arrays(
    data, indices: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        "ids": np.asarray(data.sample_ids)[indices],
        "pulls": np.asarray(data.lact_m)[indices],
        "angles": np.asarray(data.angles_deg)[indices],
        "truth": np.asarray(data.positions_cm)[indices],
        "directions": np.asarray(data.orientations)[indices],
    }


def sofa_arrays(path: Path) -> dict[str, np.ndarray]:
    source = np.load(path)
    valid = np.asarray(source["valid"], dtype=bool)
    return {
        "ids": np.asarray(source["sample_ids"])[valid],
        "pulls": np.asarray(source["pulls_m"])[valid],
        "angles": np.asarray(source["angles_deg"])[valid],
        "truth": np.asarray(source["positions_cm"])[valid, 1:],
        "directions": np.asarray(source["terminal_directions"])[valid],
    }


def physical_arrays(data_root: Path, orientation_utils: Path) -> dict[str, np.ndarray]:
    source = load_0429(data_root, orientation_utils)
    return {
        "ids": np.asarray(source["record_ids"]),
        "pulls": np.asarray(source["pulls"]),
        "angles": np.asarray(source["angles"]),
        "truth": np.asarray(source["truth"]),
        "directions": np.asarray(source["directions"]),
    }


def save_result_arrays(
    path: Path, arrays: dict[str, np.ndarray], result: dict
) -> None:
    error_mm = (
        np.linalg.norm(result["estimated_shape_cm"] - arrays["truth"], axis=2)
        * 10.0
    )
    np.savez_compressed(
        path,
        ids=arrays["ids"],
        pulls_m=arrays["pulls"],
        angles_deg=arrays["angles"],
        truth_cm=arrays["truth"],
        measured_terminal_position_cm=arrays["truth"][:, -1],
        measured_terminal_direction=arrays["directions"],
        prior_shape_cm=result["prior_shape_cm"],
        prior_direction=result["prior_direction"],
        estimated_shape_cm=result["estimated_shape_cm"],
        estimated_direction=result["estimated_direction"],
        disk_error_mm=error_mm,
        terminal_error_mm=error_mm[:, -1],
        direction_error_deg=robust_angle_deg(
            result["estimated_direction"], arrays["directions"]
        ),
        normalized_correction_abs=result["normalized_correction_abs"],
        final_objective=result["final_objective"],
    )


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    adapter = PlainH1Adapter(args.checkpoint, device)
    data = load_dataset(args.csv)
    split = np.load(args.split)
    if not np.array_equal(np.asarray(data.sample_ids), split["sample_ids"]):
        raise ValueError("simulation CSV SampleIDs do not match the fixed split")
    validation_indices = np.asarray(split["validation"], dtype=np.int64)
    rng = np.random.default_rng(args.selection_seed)
    if args.selection_samples < len(validation_indices):
        selection_indices = np.sort(
            rng.choice(
                validation_indices,
                size=args.selection_samples,
                replace=False,
            )
        )
    else:
        selection_indices = validation_indices
    selection_arrays = simulation_arrays(data, selection_indices)

    candidates = []
    candidate_results = []
    for config in CANDIDATES:
        result = invert_dataset(
            adapter,
            selection_arrays,
            config,
            args.inversion_batch_size,
        )
        metrics = result_metrics(
            result, selection_arrays["truth"], selection_arrays["directions"]
        )
        candidates.append({"config": asdict(config), "metrics": metrics})
        candidate_results.append(result)
        error = metrics["estimated_shape"]["all_disks_error_mm"]
        print(
            f"select {config.name}: mean={error['mean']:.3f} mm, "
            f"P90={error['p90']:.3f} mm, max={error['max']:.3f} mm",
            flush=True,
        )
    selected_index = min(
        range(len(CANDIDATES)),
        key=lambda index: (
            candidates[index]["metrics"]["estimated_shape"][
                "all_disks_error_mm"
            ]["p90"],
            candidates[index]["metrics"]["estimated_shape"][
                "all_disks_error_mm"
            ]["mean"],
        ),
    )
    selected_config = CANDIDATES[selected_index]
    print(f"selected={selected_config.name} using simulation validation only")

    evaluation_arrays = {
        "simulation_test": simulation_arrays(
            data, np.asarray(split["test"], dtype=np.int64)
        ),
        "sofa": sofa_arrays(args.sofa),
        "physical_0429": physical_arrays(
            args.data_0429_root, args.orientation_utils
        ),
    }
    frozen = {}
    frozen_results = {}
    for name, arrays in evaluation_arrays.items():
        result = invert_dataset(
            adapter,
            arrays,
            selected_config,
            args.inversion_batch_size,
        )
        frozen_results[name] = result
        frozen[name] = {
            "num_cases": int(len(arrays["pulls"])),
            "metrics": result_metrics(result, arrays["truth"], arrays["directions"]),
        }
        error = frozen[name]["metrics"]["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{name}: mean={error['mean']:.3f} mm, P90={error['p90']:.3f} mm, "
            f"max={error['max']:.3f} mm, <=5.4mm={error['fraction_le_target']:.3f}",
            flush=True,
        )

    report = {
        "protocol": {
            "model": "plain_mlp",
            "checkpoint": str(args.checkpoint.resolve()),
            "optimized_state": "h1 after first Linear+GELU [sample,858]",
            "decoder_frozen": "remaining three hidden layers and both output heads",
            "physical_controls_held_fixed": True,
            "gradient_reaches_physical_controls": False,
            "observations_used_by_optimizer": [
                "terminal 3-D position",
                "terminal unit direction",
            ],
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_scoring_only": True,
            "regularization": [
                "elementwise bounded h1 correction",
                "global hidden-vector L2 prior",
                "output-shape prior",
            ],
            "token_or_disk_smoothness_regularization": False,
            "configuration_selection_data": "simulation validation only",
            "physical_or_sofa_data_used_for_configuration_selection": False,
            "selection_rule": "minimum all-disk Euclidean position-error P90; mean as tie-breaker",
            "selection_samples": int(len(selection_indices)),
            "selection_seed": args.selection_seed,
            "device": str(device),
        },
        "selection": {
            "selected_config": asdict(selected_config),
            "candidates": candidates,
        },
        "frozen_evaluation": frozen,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.output_dir / "selection_indices.npz",
        row_indices=selection_indices,
        sample_ids=np.asarray(data.sample_ids)[selection_indices],
    )
    for name, arrays in evaluation_arrays.items():
        save_result_arrays(
            args.output_dir / f"{name}_predictions_and_errors.npz",
            arrays,
            frozen_results[name],
        )
    print(f"saved={report_path}")


if __name__ == "__main__":
    main()
