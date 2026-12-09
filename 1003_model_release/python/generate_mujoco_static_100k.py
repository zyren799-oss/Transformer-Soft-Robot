#!/usr/bin/env python3
"""Generate a 100k nominal-MuJoCo training set from the legacy commands.

The command rows are read verbatim from the complete historical 100k CSV, so
SampleID, tendon pull, disk ordering, and all ten disk angles match the dataset
used by model 1003.  Only the shape and terminal-direction labels are replaced
by equilibria from the nominal rotating-disk MuJoCo model.

Generation is process-parallel and resumable.  Intermediate arrays are memory
mapped under ``--work-dir``; rerunning the same command schedules only rows that
are not marked complete.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from generate_report1_mujoco_validation import (
    NUM_SEGMENTS,
    RotatingDiskMuJoCo,
    physical_parameters,
    read_commands,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMMANDS = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/mujoco/static_100k_nominal.csv"
DEFAULT_ARRAYS = PROJECT_ROOT / "data/mujoco/static_100k_nominal.npz"
DEFAULT_REPORT = PROJECT_ROOT / "data/mujoco/static_100k_nominal.json"
DEFAULT_WORK_DIR = PROJECT_ROOT / "data/mujoco/static_100k_nominal_work"

_SIMULATOR: RotatingDiskMuJoCo | None = None
_SOLVE_OPTIONS: dict[str, float] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commands-csv", type=Path, default=DEFAULT_COMMANDS)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-arrays", type=Path, default=DEFAULT_ARRAYS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 1))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--timestep", type=float, default=0.0005)
    parser.add_argument("--ramp-time", type=float, default=0.6)
    parser.add_argument("--max-time", type=float, default=4.0)
    parser.add_argument("--stable-time", type=float, default=0.10)
    parser.add_argument("--velocity-tolerance", type=float, default=2.0e-4)
    parser.add_argument("--progress-every", type=int, default=1000)
    return parser.parse_args()


def _init_worker(options: dict[str, float]) -> None:
    global _SIMULATOR, _SOLVE_OPTIONS
    _SOLVE_OPTIONS = options
    _SIMULATOR = RotatingDiskMuJoCo(options["timestep_s"])


def _solve_batch(
    indices: np.ndarray,
    pulls: np.ndarray,
    angles: np.ndarray,
) -> dict[str, np.ndarray]:
    if _SIMULATOR is None:
        raise RuntimeError("MuJoCo worker was not initialized")
    count = len(indices)
    positions = np.empty((count, NUM_SEGMENTS + 1, 3), dtype=np.float64)
    directions = np.empty((count, 3), dtype=np.float64)
    converged = np.empty(count, dtype=np.bool_)
    steps = np.empty(count, dtype=np.int32)
    maximum_velocity = np.empty(count, dtype=np.float64)
    tendon_force = np.empty(count, dtype=np.float64)
    maximum_angle = np.empty(count, dtype=np.float64)
    for row, (pull, disk_angles) in enumerate(zip(pulls, angles)):
        result = _SIMULATOR.solve(
            float(pull),
            np.asarray(disk_angles, dtype=np.float64),
            ramp_time_s=_SOLVE_OPTIONS["ramp_time_s"],
            max_time_s=_SOLVE_OPTIONS["max_time_s"],
            velocity_tolerance=_SOLVE_OPTIONS["velocity_tolerance"],
            stable_time_s=_SOLVE_OPTIONS["stable_time_s"],
        )
        positions[row] = result["positions_cm"]
        directions[row] = result["terminal_direction"]
        converged[row] = result["converged"]
        steps[row] = result["steps"]
        maximum_velocity[row] = result["max_abs_qvel"]
        tendon_force[row] = result["tendon_force_n"]
        maximum_angle[row] = result["max_abs_joint_angle_rad"]
    return {
        "indices": indices,
        "positions_cm": positions,
        "terminal_directions": directions,
        "converged": converged,
        "steps": steps,
        "max_abs_qvel": maximum_velocity,
        "tendon_force_n": tendon_force,
        "max_abs_joint_angle_rad": maximum_angle,
    }


def _open_memmap(
    path: Path,
    *,
    dtype: np.dtype | str,
    shape: tuple[int, ...],
) -> np.memmap:
    if path.exists():
        array = np.lib.format.open_memmap(path, mode="r+")
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise ValueError(
                f"resume array mismatch for {path}: "
                f"got {array.shape}/{array.dtype}, expected {shape}/{np.dtype(dtype)}"
            )
        return array
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _write_training_csv(
    path: Path,
    sample_ids: np.ndarray,
    pulls: np.ndarray,
    angles: np.ndarray,
    positions_with_base: np.ndarray,
    directions: np.ndarray,
) -> None:
    header = ["SampleID", "Lact(m)"]
    header.extend(f"Disk{disk}_deg" for disk in range(2, 12))
    for disk in range(1, 11):
        header.extend(f"Rot_Disk{disk}_{axis}(cm)" for axis in "XYZ")
    header.extend(f"Rot_EndDiskOri{axis}" for axis in "XYZ")
    matrix = np.column_stack(
        [
            sample_ids,
            pulls,
            angles,
            positions_with_base[:, 1:].reshape(len(sample_ids), -1),
            directions,
        ]
    )
    # Seventeen significant digits round-trip the original float64 commands.
    # Exact command equality matters when comparing the MuJoCo labels against
    # the historical dataset row by row.
    formats = ["%d"] + ["%.17g"] * (matrix.shape[1] - 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        matrix,
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt=formats,
    )


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.batch_size < 1:
        raise ValueError("workers and batch-size must be positive")
    sample_ids, pulls, angles = read_commands(args.commands_csv)
    if 0 < args.max_samples < len(sample_ids):
        sample_ids = sample_ids[: args.max_samples]
        pulls = pulls[: args.max_samples]
        angles = angles[: args.max_samples]
    count = len(sample_ids)
    if count == 0:
        raise ValueError("no command rows were loaded")
    if len(np.unique(sample_ids)) != count:
        raise ValueError("command CSV contains duplicate SampleID values")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    positions = _open_memmap(
        args.work_dir / "positions_cm.npy",
        dtype=np.float64,
        shape=(count, NUM_SEGMENTS + 1, 3),
    )
    directions = _open_memmap(
        args.work_dir / "terminal_directions.npy",
        dtype=np.float64,
        shape=(count, 3),
    )
    converged = _open_memmap(
        args.work_dir / "converged.npy", dtype=np.bool_, shape=(count,)
    )
    steps = _open_memmap(
        args.work_dir / "steps.npy", dtype=np.int32, shape=(count,)
    )
    maximum_velocity = _open_memmap(
        args.work_dir / "max_abs_qvel.npy", dtype=np.float64, shape=(count,)
    )
    tendon_force = _open_memmap(
        args.work_dir / "tendon_force_n.npy", dtype=np.float64, shape=(count,)
    )
    maximum_angle = _open_memmap(
        args.work_dir / "max_abs_joint_angle_rad.npy",
        dtype=np.float64,
        shape=(count,),
    )
    completed = _open_memmap(
        args.work_dir / "completed.npy", dtype=np.bool_, shape=(count,)
    )

    pending = np.flatnonzero(~np.asarray(completed))
    options = {
        "timestep_s": float(args.timestep),
        "ramp_time_s": float(args.ramp_time),
        "max_time_s": float(args.max_time),
        "stable_time_s": float(args.stable_time),
        "velocity_tolerance": float(args.velocity_tolerance),
    }
    print(
        f"MuJoCo static generation: rows={count}, already_complete={count-len(pending)}, "
        f"pending={len(pending)}, workers={args.workers}, batch={args.batch_size}",
        flush=True,
    )
    started = time.perf_counter()
    last_reported = count - len(pending)
    if len(pending):
        batches = [
            pending[start : start + args.batch_size]
            for start in range(0, len(pending), args.batch_size)
        ]
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(options,),
        ) as executor:
            future_to_size = {
                executor.submit(
                    _solve_batch,
                    batch,
                    pulls[batch],
                    angles[batch],
                ): len(batch)
                for batch in batches
            }
            completed_this_run = 0
            for future in as_completed(future_to_size):
                result = future.result()
                index = result["indices"]
                positions[index] = result["positions_cm"]
                directions[index] = result["terminal_directions"]
                converged[index] = result["converged"]
                steps[index] = result["steps"]
                maximum_velocity[index] = result["max_abs_qvel"]
                tendon_force[index] = result["tendon_force_n"]
                maximum_angle[index] = result["max_abs_joint_angle_rad"]
                completed[index] = True
                completed_this_run += len(index)
                total_complete = count - len(pending) + completed_this_run
                if (
                    total_complete == count
                    or total_complete - last_reported >= args.progress_every
                ):
                    elapsed = time.perf_counter() - started
                    rate = completed_this_run / max(elapsed, 1e-9)
                    remaining = count - total_complete
                    eta_minutes = remaining / max(rate, 1e-9) / 60.0
                    print(
                        f"{total_complete:6d}/{count} ({100*total_complete/count:5.1f}%) "
                        f"rate={rate:6.1f} rows/s ETA={eta_minutes:6.1f} min",
                        flush=True,
                    )
                    for array in (
                        positions,
                        directions,
                        converged,
                        steps,
                        maximum_velocity,
                        tendon_force,
                        maximum_angle,
                        completed,
                    ):
                        array.flush()
                    last_reported = total_complete

    if not np.all(completed):
        raise RuntimeError("generation ended with incomplete rows")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(directions)):
        raise RuntimeError("MuJoCo output contains non-finite labels")

    wall_seconds = time.perf_counter() - started
    args.output_arrays.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_arrays,
        sample_ids=sample_ids,
        pulls_m=pulls,
        angles_deg=angles,
        positions_cm=np.asarray(positions),
        terminal_directions=np.asarray(directions),
        converged=np.asarray(converged),
        steps=np.asarray(steps),
        max_abs_qvel=np.asarray(maximum_velocity),
        tendon_force_n=np.asarray(tendon_force),
        max_abs_joint_angle_rad=np.asarray(maximum_angle),
    )
    _write_training_csv(
        args.output_csv,
        sample_ids,
        pulls,
        angles,
        np.asarray(positions),
        np.asarray(directions),
    )
    report = {
        "protocol": {
            "label_source": "nominal rotating-disk MuJoCo equilibrium",
            "command_source": str(args.commands_csv.resolve()),
            "same_commands_as_model_1003_dataset": True,
            "num_samples": int(count),
            "workers": int(args.workers),
            "worker_batch_size": int(args.batch_size),
            **options,
        },
        "physical_parameters": physical_parameters(),
        "commands": {
            "pull_m_min": float(np.min(pulls)),
            "pull_m_max": float(np.max(pulls)),
            "angle_deg_min": float(np.min(angles)),
            "angle_deg_max": float(np.max(angles)),
        },
        "quality": {
            "converged_count": int(np.count_nonzero(converged)),
            "converged_fraction": float(np.mean(converged)),
            "max_final_abs_qvel": float(np.max(maximum_velocity)),
            "max_abs_joint_angle_rad": float(np.max(maximum_angle)),
            "joint_limit_rad": 0.6,
            "joint_limit_hit": bool(np.any(maximum_angle >= 0.599)),
            "terminal_direction_norm_min": float(
                np.linalg.norm(directions, axis=1).min()
            ),
            "terminal_direction_norm_max": float(
                np.linalg.norm(directions, axis=1).max()
            ),
        },
        "runtime": {
            "wall_seconds_this_run": float(wall_seconds),
            "rows_generated_this_run": int(len(pending)),
        },
        "files": {
            "training_csv": str(args.output_csv.resolve()),
            "arrays": str(args.output_arrays.resolve()),
            "resume_work_dir": str(args.work_dir.resolve()),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.output_csv}", flush=True)
    print(f"Saved {args.output_arrays}", flush=True)
    print(f"Saved {args.report}", flush=True)
    print(json.dumps(report["quality"], indent=2), flush=True)


if __name__ == "__main__":
    main()
