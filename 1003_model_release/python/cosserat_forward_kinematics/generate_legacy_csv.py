"""Generate a CSV compatible with Data_random_Lact_rotations_100000_1.

This script intentionally uses independent uniform disk angles.  It does not
apply the later adjacent-angle-difference filter.  ``Lact(m)`` is passed to the
model as the effective tendon shortening, matching the MATLAB dataset's
meaning; the motor transmission ratio in the interactive configuration is not
applied here.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import queue
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from .model import (
    CosseratForwardKinematics,
    ForwardResult,
    PhysicalParameters,
    SolverOptions,
    load_configuration,
)


def _legacy_header(n_actuated_disks: int) -> list[str]:
    header = ["SampleID", "Lact(m)"]
    # MATLAB disk1 is the fixed base; its ten moving disks are numbered 2..11.
    header += [f"Disk{i}_deg" for i in range(2, n_actuated_disks + 2)]
    header += ["Rot_EndX(cm)", "Rot_EndY(cm)", "Rot_EndZ(cm)"]
    header += ["Static_EndX(cm)", "Static_EndY(cm)", "Static_EndZ(cm)"]
    for disk in range(n_actuated_disks + 1):
        header += [
            f"Rot_Disk{disk}_X(cm)",
            f"Rot_Disk{disk}_Y(cm)",
            f"Rot_Disk{disk}_Z(cm)",
        ]
    for disk in range(n_actuated_disks + 1):
        header += [
            f"Static_Disk{disk}_X(cm)",
            f"Static_Disk{disk}_Y(cm)",
            f"Static_Disk{disk}_Z(cm)",
        ]
    header += ["Rot_EndDiskOriX", "Rot_EndDiskOriY", "Rot_EndDiskOriZ"]
    header += ["Static_EndDiskOriX", "Static_EndDiskOriY", "Static_EndDiskOriZ"]
    return header


def _prefer_retry(
    model: CosseratForwardKinematics,
    lact_m: float,
    angles_rad: np.ndarray,
    previous: ForwardResult | None,
) -> ForwardResult:
    result = model.forward_effective_pull(
        lact_m, angles_rad, previous=previous, raise_on_failure=False
    )
    if not result.success and previous is not None:
        retry = model.forward_effective_pull(
            lact_m, angles_rad, previous=None, raise_on_failure=False
        )
        if retry.residual_norm < result.residual_norm:
            result = retry
    return result


def _unit_tip_axis(result: ForwardResult) -> np.ndarray:
    axis = result.orientations[-1, :, 2].copy()
    norm = np.linalg.norm(axis)
    return axis / norm if norm > 1e-12 else np.full(3, np.nan)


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
    lact = np.asarray(task["lact_m"], dtype=float)
    angles_deg = np.asarray(task["angles_deg"], dtype=float)
    n = parameters.n_actuated_disks
    n_columns = len(_legacy_header(n))
    rows = np.full((len(indices), n_columns), np.nan)
    success = np.zeros(len(indices), dtype=bool)
    rotated_residual = np.full(len(indices), np.inf)
    static_residual = np.full(len(indices), np.inf)
    rotated_tension = np.full(len(indices), np.nan)
    static_tension = np.full(len(indices), np.nan)
    previous_rotated: ForwardResult | None = None
    previous_static: ForwardResult | None = None
    zero_angles = np.zeros(n)
    progress_queue = task.get("progress_queue")

    # The main process supplies each chunk in ascending Lact order, improving
    # continuation for both the rotating and zero-rotation solves.
    for local_row, (global_index, lact_i, angles_i_deg) in enumerate(
        zip(indices, lact, angles_deg)
    ):
        row = rows[local_row]
        row[0] = global_index + 1  # MATLAB-compatible one-based SampleID
        row[1] = lact_i
        row[2 : 2 + n] = angles_i_deg
        try:
            rotated = _prefer_retry(
                model,
                float(lact_i),
                np.deg2rad(angles_i_deg),
                previous_rotated,
            )
            static = _prefer_retry(
                model,
                float(lact_i),
                zero_angles,
                previous_static,
            )
            rotated_residual[local_row] = rotated.residual_norm
            static_residual[local_row] = static.residual_norm
            rotated_tension[local_row] = rotated.tendon_tension_n
            static_tension[local_row] = static.tendon_tension_n
            success[local_row] = rotated.success and static.success

            if rotated.success:
                previous_rotated = rotated
            else:
                previous_rotated = None
            if static.success:
                previous_static = static
            else:
                previous_static = None

            if not success[local_row]:
                continue

            rot_cm = rotated.positions_m * 100.0
            static_cm = static.positions_m * 100.0
            cursor = 2 + n
            row[cursor : cursor + 3] = rot_cm[-1]
            cursor += 3
            row[cursor : cursor + 3] = static_cm[-1]
            cursor += 3
            row[cursor : cursor + 3 * (n + 1)] = rot_cm.reshape(-1)
            cursor += 3 * (n + 1)
            row[cursor : cursor + 3 * (n + 1)] = static_cm.reshape(-1)
            cursor += 3 * (n + 1)
            row[cursor : cursor + 3] = _unit_tip_axis(rotated)
            cursor += 3
            row[cursor : cursor + 3] = _unit_tip_axis(static)
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
            previous_rotated = None
            previous_static = None
        finally:
            if progress_queue is not None:
                progress_queue.put(1)

    return {
        "indices": indices,
        "rows": rows,
        "success": success,
        "rotated_residual": rotated_residual,
        "static_residual": static_residual,
        "rotated_tension": rotated_tension,
        "static_tension": static_tension,
    }


def _format_eta(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    value = int(round(seconds))
    hours, remainder = divmod(value, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the 90-column CSV layout used by "
            "Data_random_Lact_rotations_100000_1."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "config" / "default_parameters.json",
    )
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--lact-min-m", type=float, default=0.0)
    parser.add_argument("--lact-max-m", type=float, default=0.04)
    parser.add_argument("--angle-min-deg", type=float, default=-180.0)
    parser.add_argument("--angle-max-deg", type=float, default=180.0)
    parser.add_argument(
        "--tendon-azimuth-deg",
        type=float,
        default=0.0,
        help="zero makes the zero-rotation arm bend in the XZ plane",
    )
    parser.add_argument("--seed", type=int, default=20260314)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100,
        help="samples per worker task; smaller values report progress more often",
    )
    args = parser.parse_args()

    if args.samples < 1:
        raise ValueError("--samples must be positive")
    if not 0.0 <= args.lact_min_m < args.lact_max_m:
        raise ValueError("expected 0 <= lact-min < lact-max")
    if args.angle_min_deg >= args.angle_max_deg:
        raise ValueError("angle-min must be less than angle-max")
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")

    parameters, options, _, _ = load_configuration(args.config)
    if parameters.n_actuated_disks != 10:
        raise ValueError("legacy CSV layout requires exactly ten actuated disks")
    # The referenced MATLAB dataset has alpha_static=zeros, so zero rotation
    # bends in XZ.  This override is explicit in metadata and does not modify
    # the user's general-purpose JSON configuration.
    parameters = replace(
        parameters,
        tendon_rest_azimuth_rad=float(np.deg2rad(args.tendon_azimuth_deg)),
    )
    parameters.validate()
    # Match the referenced MATLAB CSV coordinate convention exactly: disk0 at
    # the origin and the unloaded arm extending along +Z.  MATLAB displayed Z
    # downward using ZDir='reverse', but the stored coordinates remain +Z.
    base_position = np.zeros(3)
    base_rotation = np.eye(3)

    rng = np.random.default_rng(args.seed)
    lact_m = rng.uniform(args.lact_min_m, args.lact_max_m, size=args.samples)
    angles_deg = rng.uniform(
        args.angle_min_deg,
        args.angle_max_deg,
        size=(args.samples, parameters.n_actuated_disks),
    )
    # Same input domain as the original raw dataset: no adjacent-angle filter.
    order = np.argsort(lact_m, kind="stable")
    index_chunks = [
        order[start : start + args.chunk_size]
        for start in range(0, args.samples, args.chunk_size)
    ]
    common = {
        "parameters": asdict(parameters),
        "solver_options": asdict(options),
        "base_position_m": base_position.tolist(),
        "base_rotation": base_rotation.tolist(),
    }
    tasks = [
        {
            **common,
            "indices": indices,
            "lact_m": lact_m[indices],
            "angles_deg": angles_deg[indices],
        }
        for indices in index_chunks
    ]

    header = _legacy_header(parameters.n_actuated_disks)
    data = np.full((args.samples, len(header)), np.nan)
    success = np.zeros(args.samples, dtype=bool)
    rotated_residual = np.full(args.samples, np.inf)
    static_residual = np.full(args.samples, np.inf)
    rotated_tension = np.full(args.samples, np.nan)
    static_tension = np.full(args.samples, np.nan)
    workers = max(1, min(args.workers, len(tasks)))
    start_time = time.monotonic()
    completed = 0

    print(
        f"[cosserat-fk] starting {args.samples} samples with {workers} workers; "
        f"Lact=[{args.lact_min_m:g}, {args.lact_max_m:g}] m; "
        f"angles=[{args.angle_min_deg:g}, {args.angle_max_deg:g}] deg",
        flush=True,
    )

    def absorb(result: dict[str, np.ndarray], print_chunk_progress: bool) -> None:
        nonlocal completed
        indices = result["indices"]
        data[indices] = result["rows"]
        success[indices] = result["success"]
        rotated_residual[indices] = result["rotated_residual"]
        static_residual[indices] = result["static_residual"]
        rotated_tension[indices] = result["rotated_tension"]
        static_tension[indices] = result["static_tension"]
        completed += len(indices)
        if print_chunk_progress:
            elapsed = time.monotonic() - start_time
            rate = completed / max(elapsed, 1e-9)
            eta = (args.samples - completed) / max(rate, 1e-9)
            print(
                f"[cosserat-fk] {completed}/{args.samples} "
                f"({100.0 * completed / args.samples:.2f}%) | "
                f"{rate:.2f} samples/s | ETA {_format_eta(eta)}",
                flush=True,
            )

    if workers == 1:
        for task in tasks:
            absorb(_solve_chunk(task), print_chunk_progress=True)
    else:
        # Workers report every finished sample through a lightweight queue.
        # The main process refreshes one global progress line once per second,
        # independent of the larger result chunk size used for efficiency.
        with multiprocessing.Manager() as manager:
            progress_queue = manager.Queue()
            parallel_tasks = [
                {**task, "progress_queue": progress_queue} for task in tasks
            ]
            with ProcessPoolExecutor(max_workers=workers) as executor:
                pending = {
                    executor.submit(_solve_chunk, task) for task in parallel_tasks
                }
                reported = 0
                last_print = 0.0
                while pending:
                    try:
                        reported += int(progress_queue.get(timeout=0.5))
                    except queue.Empty:
                        pass
                    while True:
                        try:
                            reported += int(progress_queue.get_nowait())
                        except queue.Empty:
                            break

                    done, pending = wait(
                        pending, timeout=0.0, return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        absorb(future.result(), print_chunk_progress=False)

                    now = time.monotonic()
                    if now - last_print >= 1.0 or not pending:
                        elapsed = now - start_time
                        rate = reported / max(elapsed, 1e-9)
                        eta = (
                            (args.samples - reported) / rate
                            if rate > 0.0
                            else float("inf")
                        )
                        print(
                            f"\r[cosserat-fk] {reported}/{args.samples} "
                            f"({100.0 * reported / args.samples:.3f}%) | "
                            f"{rate:.2f} samples/s | ETA {_format_eta(eta)}",
                            end="",
                            flush=True,
                        )
                        last_print = now
                # Drain reports that arrived with the last completed futures.
                while True:
                    try:
                        reported += int(progress_queue.get_nowait())
                    except queue.Empty:
                        break
                print(
                    f"\r[cosserat-fk] {reported}/{args.samples} "
                    f"({100.0 * reported / args.samples:.3f}%) | solving complete",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output,
        data,
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.15g",
    )
    diagnostics_path = args.output.with_suffix(".diagnostics.npz")
    np.savez_compressed(
        diagnostics_path,
        success=success,
        rotated_residual_norm=rotated_residual,
        static_residual_norm=static_residual,
        rotated_tension_n=rotated_tension,
        static_tension_n=static_tension,
    )
    metadata = {
        "format": "Data_random_Lact_rotations_100000_1-compatible CSV",
        "rows": args.samples,
        "columns": len(header),
        "successful_rows": int(success.sum()),
        "failed_rows": int((~success).sum()),
        "sampling": "independent uniform random",
        "adjacent_angle_filter": None,
        "lact_is_effective_tendon_shortening": True,
        "lact_range_m": [args.lact_min_m, args.lact_max_m],
        "disk_angle_range_deg": [args.angle_min_deg, args.angle_max_deg],
        "seed": args.seed,
        "workers": workers,
        "tendon_azimuth_deg": args.tendon_azimuth_deg,
        "physical_parameters": asdict(parameters),
        "solver_options": asdict(options),
        "output_frame": {
            "base_position_m": base_position.tolist(),
            "base_rotation": base_rotation.tolist(),
        },
        "diagnostics_file": diagnostics_path.name,
        "failed_sample_ids_first_1000": (np.flatnonzero(~success)[:1000] + 1).tolist(),
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[cosserat-fk] CSV: {args.output.resolve()}")
    print(f"[cosserat-fk] diagnostics: {diagnostics_path.resolve()}")
    print(f"[cosserat-fk] metadata: {metadata_path.resolve()}")
    if not success.all():
        print(
            f"[cosserat-fk] WARNING: {(~success).sum()} failed rows contain NaN; "
            "inspect the diagnostics before training."
        )


if __name__ == "__main__":
    main()
