"""Generate a large NPZ dataset with parallel Cosserat forward solves."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import qmc

from .model import (
    CosseratForwardKinematics,
    PhysicalParameters,
    SolverOptions,
    load_configuration,
)


def _solve_chunk(task: dict[str, Any]) -> dict[str, np.ndarray]:
    parameters = PhysicalParameters.from_dict(task["parameters"])
    options = SolverOptions.from_dict(task["solver_options"])
    model = CosseratForwardKinematics(
        parameters,
        options,
        task["base_position_m"],
        np.asarray(task["base_rotation"], dtype=float),
    )
    indices = np.asarray(task["indices"], dtype=int)
    pulls = np.asarray(task["pulls_m"], dtype=float)
    angles = np.asarray(task["angles_rad"], dtype=float)
    n_rows, n_disks = len(indices), parameters.n_disks
    positions = np.full((n_rows, n_disks, 3), np.nan)
    orientations = (
        np.full((n_rows, n_disks, 3, 3), np.nan)
        if task["save_orientations"]
        else np.empty((0,), dtype=float)
    )
    effective_pull = np.full(n_rows, np.nan)
    tension = np.full(n_rows, np.nan)
    residual = np.full(n_rows, np.inf)
    success = np.zeros(n_rows, dtype=bool)
    previous = None

    for row, (pull, disk_angles) in enumerate(zip(pulls, angles)):
        try:
            result = model.forward(
                pull, disk_angles, previous=previous, raise_on_failure=False
            )
            # A distant warm start can occasionally land on a bad branch.
            # Retry from the straight state and keep the lower-residual solve.
            if not result.success and previous is not None:
                retry = model.forward(
                    pull, disk_angles, previous=None, raise_on_failure=False
                )
                if retry.residual_norm < result.residual_norm:
                    result = retry
            effective_pull[row] = result.effective_pull_length_m
            tension[row] = result.tendon_tension_n
            residual[row] = result.residual_norm
            success[row] = result.success
            if result.success:
                positions[row] = result.positions_m
                if task["save_orientations"]:
                    orientations[row] = result.orientations
                previous = result
            else:
                previous = None
        except (RuntimeError, ValueError, FloatingPointError):
            previous = None

    return {
        "indices": indices,
        "positions_m": positions,
        "orientations": orientations,
        "effective_pull_lengths_m": effective_pull,
        "tendon_tensions_n": tension,
        "residual_norms": residual,
        "success": success,
    }


def _sample_commands(
    count: int,
    pull_min_mm: float,
    pull_max_mm: float,
    angle_min_deg: float,
    angle_max_deg: float,
    n_angles: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    sampler = qmc.LatinHypercube(d=1 + n_angles, seed=seed)
    unit = sampler.random(count)
    pulls_mm = pull_min_mm + unit[:, 0] * (pull_max_mm - pull_min_mm)
    angles_deg = angle_min_deg + unit[:, 1:] * (angle_max_deg - angle_min_deg)
    return pulls_mm * 1e-3, np.deg2rad(angles_deg)


def _load_csv(path: Path, n_angles: int) -> tuple[np.ndarray, np.ndarray]:
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    if table.ndim == 0:
        table = table.reshape(1)
    expected = ["pull_mm"] + [f"disk{i}_deg" for i in range(1, n_angles + 1)]
    missing = [name for name in expected if name not in (table.dtype.names or ())]
    if missing:
        raise ValueError(f"command CSV is missing columns: {', '.join(missing)}")
    pulls = np.asarray(table["pull_mm"], dtype=float) * 1e-3
    angles = np.column_stack([table[f"disk{i}_deg"] for i in range(1, n_angles + 1)])
    return pulls, np.deg2rad(angles)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate cable-pull/disk-angle to disk-position training data."
    )
    parser.add_argument("--output", type=Path, required=True, help="output .npz file")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "config" / "default_parameters.json",
    )
    parser.add_argument("--commands-csv", type=Path, help="optional explicit command table")
    parser.add_argument("--samples", type=int, default=1000, help="ignored with --commands-csv")
    parser.add_argument("--pull-min-mm", type=float, default=0.0)
    parser.add_argument("--pull-max-mm", type=float, default=20.0)
    parser.add_argument("--angle-min-deg", type=float, default=-90.0)
    parser.add_argument("--angle-max-deg", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
        help="parallel worker processes",
    )
    parser.add_argument("--save-orientations", action="store_true")
    args = parser.parse_args()

    parameters, options, base_position, base_rotation = load_configuration(args.config)
    if args.commands_csv:
        pulls, angles = _load_csv(args.commands_csv, parameters.n_actuated_disks)
        command_source = str(args.commands_csv.resolve())
    else:
        if args.samples < 1:
            raise ValueError("--samples must be positive")
        if args.pull_min_mm < 0 or args.pull_max_mm <= args.pull_min_mm:
            raise ValueError("invalid pull range")
        if args.angle_max_deg <= args.angle_min_deg:
            raise ValueError("invalid angle range")
        pulls, angles = _sample_commands(
            args.samples,
            args.pull_min_mm,
            args.pull_max_mm,
            args.angle_min_deg,
            args.angle_max_deg,
            parameters.n_actuated_disks,
            args.seed,
        )
        command_source = "Latin-hypercube sampling"

    count = len(pulls)
    workers = max(1, min(args.workers, count))
    # One continuation chain per worker.  Sorting by pull reduces the largest
    # actuator jump while result rows are restored to their original indices.
    order = np.argsort(pulls, kind="stable")
    chunks = [chunk for chunk in np.array_split(order, workers) if len(chunk)]
    common = {
        "parameters": asdict(parameters),
        "solver_options": asdict(options),
        "base_position_m": base_position.tolist(),
        "base_rotation": base_rotation.tolist(),
        "save_orientations": args.save_orientations,
    }
    tasks = [
        {
            **common,
            "indices": chunk,
            "pulls_m": pulls[chunk],
            "angles_rad": angles[chunk],
        }
        for chunk in chunks
    ]

    positions = np.full((count, parameters.n_disks, 3), np.nan)
    orientations = (
        np.full((count, parameters.n_disks, 3, 3), np.nan)
        if args.save_orientations
        else None
    )
    effective_pull = np.full(count, np.nan)
    tension = np.full(count, np.nan)
    residual = np.full(count, np.inf)
    success = np.zeros(count, dtype=bool)

    completed = 0
    if workers == 1:
        results = map(_solve_chunk, tasks)
        for result in results:
            idx = result["indices"]
            positions[idx] = result["positions_m"]
            if orientations is not None:
                orientations[idx] = result["orientations"]
            effective_pull[idx] = result["effective_pull_lengths_m"]
            tension[idx] = result["tendon_tensions_n"]
            residual[idx] = result["residual_norms"]
            success[idx] = result["success"]
            completed += len(idx)
            print(f"[cosserat-fk] {completed}/{count} solved")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_solve_chunk, task) for task in tasks]
            for future in as_completed(futures):
                result = future.result()
                idx = result["indices"]
                positions[idx] = result["positions_m"]
                if orientations is not None:
                    orientations[idx] = result["orientations"]
                effective_pull[idx] = result["effective_pull_lengths_m"]
                tension[idx] = result["tendon_tensions_n"]
                residual[idx] = result["residual_norms"]
                success[idx] = result["success"]
                completed += len(idx)
                print(f"[cosserat-fk] {completed}/{count} solved")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "commanded_pull_lengths_m": pulls,
        "effective_pull_lengths_m": effective_pull,
        "disk_angles_rad": angles,
        "positions_m": positions,
        "moving_disk_positions_m": positions[:, 1:, :],
        "tendon_tensions_n": tension,
        "residual_norms": residual,
        "success": success,
    }
    if orientations is not None:
        arrays["orientations"] = orientations
    np.savez_compressed(args.output, **arrays)

    metadata = {
        "format": "cosserat_forward_kinematics_npz_v1",
        "sample_count": count,
        "successful_samples": int(success.sum()),
        "failed_samples": int((~success).sum()),
        "command_source": command_source,
        "seed": args.seed,
        "workers": workers,
        "physical_parameters": asdict(parameters),
        "solver_options": asdict(options),
        "array_shapes": {name: list(value.shape) for name, value in arrays.items()},
        "notes": [
            "positions_m includes fixed base disk0; moving_disk_positions_m contains disks1..10.",
            "Failed rows are marked success=False and their position arrays contain NaN.",
            "Angles are independent guide-disk rotations, not serial robot-joint rotations.",
        ],
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rate = 100.0 * success.mean()
    print(
        f"[cosserat-fk] wrote {args.output.resolve()} "
        f"({success.sum()}/{count}, {rate:.1f}% successful)"
    )
    print(f"[cosserat-fk] metadata {metadata_path.resolve()}")


if __name__ == "__main__":
    main()
