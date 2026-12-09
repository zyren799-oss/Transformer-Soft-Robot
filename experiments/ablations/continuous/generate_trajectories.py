"""Generate a pilot dataset of continuous MuJoCo pull trajectories."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "1003_model_release" / "python"))
from generate_report1_mujoco_validation import (  # noqa: E402
    REFERENCE_TENDON_LENGTH_M,
    RotatingDiskMuJoCo,
    physical_parameters,
)

DT = 0.0005
STRIDE = 20
FRAME_DT = DT * STRIDE
ROUTINGS = {
    "parallel": {},
    "d6": {6: -90},
    "d6_d9": {6: -90, 9: 90},
}
AXES = "xyz"


def frame(sim):
    # Refresh the derived geometry for the state after integration.
    mujoco.mj_forward(sim.model, sim.data)
    pos = sim.data.site_xpos[sim.center_ids].copy()
    pos = (pos - pos[0]) * [1000, 1000, -1000]
    rotation = sim.data.xmat[sim.tip_body_id].reshape(3, 3)
    axis = -rotation[:, 2] * [1, 1, -1]
    return pos, axis / np.linalg.norm(axis), np.max(np.abs(sim.data.qvel))


def compare_at_20(rows, up, down, name):
    error = np.linalg.norm(rows[up][3][1:10] - rows[down][3][1:10], axis=-1)
    dot = np.dot(rows[up][4], rows[down][4])
    return {
        f"{name}_up_frame": up,
        f"{name}_down_frame": down,
        f"{name}_middle_mean_mm": float(error.mean()),
        f"{name}_middle_max_mm": float(error.max()),
        f"{name}_tip_distance_mm": float(np.linalg.norm(rows[up][3][-1] - rows[down][3][-1])),
        f"{name}_tip_angle_deg": float(np.rad2deg(np.arccos(np.clip(dot, -1, 1)))),
        f"{name}_up_max_abs_qvel_rad_s": float(rows[up][5]),
        f"{name}_down_max_abs_qvel_rad_s": float(rows[down][5]),
    }


def simulate(sim, angles, speed, upper, dwell):
    warm = sim.solve(
        0.010, angles, ramp_time_s=0.6, max_time_s=8.0,
        velocity_tolerance=0.0002, stable_time_s=0.1,
    )
    if not warm["converged"]:
        raise RuntimeError(f"Failed to stabilize at 10 mm: {angles}")
    start_time = float(sim.data.time)
    rows = [(0.0, 10.0, "start", *frame(sim))]
    anchors = {}
    previous = 10.0
    steps = 0
    segments = [
        (20, "pull_to_20", 0), (20, "hold_up_20", dwell),
        (upper, "pull_to_peak", 0), (upper, "hold_peak", 0.2),
        (20, "release_to_20", 0), (20, "hold_down_20", dwell),
        (10, "release_to_start", 0), (10, "hold_end", 1.0),
    ]
    for target, phase, hold in segments:
        seconds = hold if target == previous else abs(target - previous) / speed
        n_steps = int(round(seconds / FRAME_DT)) * STRIDE
        if n_steps == 0:
            continue
        for i in range(1, n_steps + 1):
            pull = target if i == n_steps else previous + (target - previous) * i / n_steps
            sim.data.ctrl[sim.actuator_id] = REFERENCE_TENDON_LENGTH_M - pull / 1000
            mujoco.mj_step(sim.model, sim.data)
            steps += 1
            if i % STRIDE == 0:
                if not np.isclose(sim.data.time - start_time, steps * DT, atol=1e-8, rtol=0):
                    raise RuntimeError("Simulation clock does not match the saved command")
                rows.append((steps * DT, pull, phase, *frame(sim)))
        anchors[phase] = len(rows) - 1
        previous = target
    checks = compare_at_20(rows, anchors["pull_to_20"], anchors["release_to_20"], "arrival")
    if dwell:
        checks.update(compare_at_20(rows, anchors["hold_up_20"], anchors["hold_down_20"], "hold_end"))
    return rows, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--random-routings", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3107)
    args = parser.parse_args()
    if args.random_routings < 0 or (args.random_routings and args.output is None):
        parser.error("Random routings require a separate --output directory")
    out = args.output or OUT
    if args.output and out.exists() and any(out.iterdir()):
        parser.error("Output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    sim = RotatingDiskMuJoCo(DT)
    routing_vectors = {name: [config.get(d, 0) for d in range(2, 12)]
                       for name, config in ROUTINGS.items()}
    if args.random_routings:
        rng = np.random.default_rng(args.seed)
        routing_vectors = {f"random_{i:03d}": angles.tolist() for i, angles in
                           enumerate(rng.uniform(-180, 180, (args.random_routings, 10)))}
        specs = itertools.product(routing_vectors, (10, 25), (25, 30), (0.0,))
    else:
        specs = itertools.product(routing_vectors, (5, 10, 25), (25, 30), (0.0, 2.0))
    all_rows = []
    summary = []
    for number, (routing, speed, upper, dwell) in enumerate(specs, 1):
        angles = np.array(routing_vectors[routing])
        rows, checks = simulate(sim, angles, speed, upper, dwell)
        time, pull, phase, positions, axis, qvel = map(np.asarray, zip(*rows))
        if (
            not all(np.isfinite(a).all() for a in (time, pull, positions, axis, qvel))
            or not np.allclose(np.diff(time), FRAME_DT)
            or not np.allclose(positions[:, 0], 0)
            or not np.allclose(np.linalg.norm(axis, axis=-1), 1)
        ):
            raise RuntimeError(f"Invalid trajectory {number}")
        traj_id = f"traj_{number:03d}"
        summary.append({
            "trajectory_id": traj_id, "routing": routing, "speed_mm_s": speed,
            "peak_pull_mm": upper, "dwell_at_20_s": dwell, "frame_count": len(rows),
            "duration_s": float(time[-1]), **checks,
        })
        for i, (t, p, ph, xyz, direction, vel) in enumerate(rows):
            all_rows.append((traj_id, i, t, ph, p, *angles, *xyz[-1], *direction, vel, *xyz.ravel()))
        print(f"{traj_id}: {routing}, {len(rows)} frames", flush=True)

    columns = ["trajectory_id", "frame_index", "time_s", "phase", "pull_mm"]
    columns += [f"disk{d}_deg" for d in range(2, 12)]
    columns += [f"tip_{a}_mm" for a in AXES] + [f"tip_axis_{a}" for a in AXES]
    columns += ["max_abs_qvel_rad_s"]
    columns += [f"disk{d}_{a}_mm" for d in range(1, 12) for a in AXES]
    with (out / "trajectories.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(all_rows)
    with (out / "matched_20mm.csv").open("w", newline="", encoding="utf-8") as file:
        fields = list(dict.fromkeys(k for row in summary for k in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    metadata = {
        "simulator": f"MuJoCo {mujoco.__version__}", "simulation_dt_s": DT,
        "saved_frame_dt_s": FRAME_DT, "trajectory_count": len(summary), "frame_count": len(all_rows),
        "units": {"positions": "mm", "disk_angles": "deg", "time": "s"},
        "frame": "robot base origin; +Z down",
        "routings_in_model_convention": ROUTINGS if not args.random_routings else routing_vectors,
        "routing_seed": args.seed if args.random_routings else None,
        "physical_parameters": physical_parameters(),
        "disk_numbering": "Disk1 is fixed base, Disk2..Disk10 are hidden labels, Disk11 is tip.",
        "split": "Pilot set, not split. Use whole trajectories, not shuffled frames, when splitting.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(summary)} trajectories, {len(all_rows)} frames in {out}")


if __name__ == "__main__":
    main()
