"""Measure how much earlier motion survives after identical pull commands."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments/ablations/continuous"))
from analyze_matched_pull import summary
from generate_trajectories import (
    DT, FRAME_DT, REFERENCE_TENDON_LENGTH_M, ROUTINGS, STRIDE,
    RotatingDiskMuJoCo, compare_at_20, frame,
)


def commands(speed, peak):
    def ramp(start, stop):
        count = round(abs(stop - start) / (speed * FRAME_DT))
        if not np.isclose(count * speed * FRAME_DT, abs(stop - start)):
            raise ValueError("Ramp does not land on the frame grid")
        return np.linspace(start, stop, count + 1)[1:]

    direct = ramp(10, 17)
    reversal = np.r_[ramp(10, peak), ramp(peak, 17)]
    prefix = np.stack((np.r_[np.full(len(reversal) - len(direct), 10), direct], reversal))
    shared = ramp(17, 20)
    moving = np.concatenate((np.full((2, 1), 10), prefix, np.tile(shared, (2, 1))), axis=1)
    anchors = {"at_17": prefix.shape[1], "at_20": moving.shape[1] - 1}
    for dt in (0.1, 0.5, 2.0):
        anchors[f"hold_{dt:g}s"] = anchors["at_20"] + round(dt / FRAME_DT)
    pull = np.concatenate((moving, np.full((2, round(2 / FRAME_DT)), 20)), axis=1)
    np.testing.assert_array_equal(pull[0, anchors["at_17"]:], pull[1, anchors["at_17"]:])
    assert np.isclose(pull[0, anchors["at_20"]] - pull[0, anchors["at_20"] - 1], speed * FRAME_DT)
    return pull, anchors


def simulate(sim, angles, pulls):
    warm = sim.solve(0.010, angles, ramp_time_s=0.6, max_time_s=8.0,
                     velocity_tolerance=0.0002, stable_time_s=0.1)
    if not warm["converged"]:
        raise RuntimeError(f"Failed to stabilize at 10 mm: {angles}")
    start = float(sim.data.time)
    rows = [(0.0, pulls[0], "", *frame(sim))]
    for i, (a, b) in enumerate(zip(pulls[:-1], pulls[1:], strict=True), 1):
        for step in range(1, STRIDE + 1):
            pull = b if step == STRIDE else a + (b - a) * step / STRIDE
            sim.data.ctrl[sim.actuator_id] = REFERENCE_TENDON_LENGTH_M - pull / 1000
            mujoco.mj_step(sim.model, sim.data)
        rows.append((i * FRAME_DT, b, "", *frame(sim)))
    np.testing.assert_allclose(sim.data.time - start, (len(pulls) - 1) * FRAME_DT, atol=1e-8, rtol=0)
    pos = np.stack([r[3] for r in rows])
    axis = np.stack([r[4] for r in rows])
    if not all(np.isfinite(a).all() for a in (pos, axis, [r[5] for r in rows])):
        raise RuntimeError("Non-finite simulation state")
    np.testing.assert_allclose(pos[:, 0], 0, atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(axis, axis=-1), 1, atol=1e-8)
    return rows, pos, axis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-routings", type=int, default=9)
    parser.add_argument("--seed", type=int, default=3112)
    args = parser.parse_args()
    if args.random_routings < 0:
        parser.error("--random-routings must be nonnegative")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty")
    named = {name: [config.get(d, 0) for d in range(2, 12)] for name, config in ROUTINGS.items()}
    rng = np.random.default_rng(args.seed)
    named.update({f"random_{i:02d}": angles for i, angles in enumerate(
        rng.uniform(-180, 180, (args.random_routings, 10)))})
    sim = RotatingDiskMuJoCo(DT)
    records = []
    pulls, positions, axes, velocities, lengths = [], [], [], [], []
    repeat_difference = None
    for name, (speed, peak) in itertools.product(named, itertools.product((5, 10, 25), (25, 30))):
        angles = np.asarray(named[name])
        pair, anchors = commands(speed, peak)
        a, b = [simulate(sim, angles, p) for p in pair]
        if repeat_difference is None:
            repeated = simulate(sim, angles, pair[0])
            repeat_difference = {
                "routing": name, "speed_mm_s": speed, "peak_mm": peak,
                "max_position_difference_mm": float(np.max(np.linalg.norm(a[1] - repeated[1], axis=-1))),
            }
        for anchor_name, anchor in anchors.items():
            key = "probe"
            observed = compare_at_20([a[0][anchor], b[0][anchor]], 0, 1, key)
            records.append({"routing": name, "speed_mm_s": speed, "peak_mm": peak,
                            "phase": anchor_name, "frame": anchor,
                            "time_since_17_s": (anchor - anchors["at_17"]) * FRAME_DT,
                            "middle_mean_mm": observed["probe_middle_mean_mm"],
                            "middle_max_mm": observed["probe_middle_max_mm"],
                            "tip_distance_mm": observed["probe_tip_distance_mm"],
                            "tip_angle_deg": observed["probe_tip_angle_deg"],
                            "max_joint_speed_rad_s": max(a[0][anchor][5], b[0][anchor][5])})
        for pull, (rows, pos, axis) in zip(pair, (a, b), strict=True):
            pulls.append(pull)
            positions.append(pos)
            axes.append(axis)
            velocities.append([r[5] for r in rows])
            lengths.append(len(pull))
        if speed == 25 and peak == 30:
            print(f"{name}: completed six pairs", flush=True)

    metrics = ("middle_mean_mm", "middle_max_mm", "tip_distance_mm",
               "tip_angle_deg", "max_joint_speed_rad_s")
    groups = {f"{speed}_mm_s/{phase}": summary([
        {key: r[key] for key in metrics} for r in records if r["speed_mm_s"] == speed and r["phase"] == phase
    ]) for speed, phase in itertools.product((5, 10, 25), anchors)}
    arrivals = [r for r in records if r["phase"] == "at_20"]
    # Sensitivity checks only: actual hardware tolerances must come from repeated measurements.
    sensitivity = []
    for mm, deg in ((0.1, 0.1), (0.25, 0.25), (0.5, 0.5), (1.0, 1.0)):
        subset = [r for r in arrivals if r["tip_distance_mm"] <= mm and r["tip_angle_deg"] <= deg]
        sensitivity.append({"tip_distance_limit_mm": mm, "tip_angle_limit_deg": deg,
                            "middle": summary([{"mean_disk_mm": r["middle_mean_mm"]} for r in subset])})
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "trajectories.npz", frame_dt_s=FRAME_DT, angles_deg=np.stack(list(named.values())),
        routing_names=list(named), trajectory_routing=np.repeat(np.arange(len(named)), 12),
        trajectory_offsets=np.r_[0, np.cumsum(lengths)],
        speed_peak=np.tile(np.repeat(list(itertools.product((5, 10, 25), (25, 30))), 2, axis=0),
                           (len(named), 1)),
        branch=np.tile(["direct", "reversal"], len(lengths) // 2),
        pull_mm=np.concatenate(pulls), positions_mm=np.concatenate(positions),
        tip_axis=np.concatenate(axes), max_abs_qvel_rad_s=np.concatenate(velocities),
    )
    report = {"simulator": f"MuJoCo {mujoco.__version__}", "seed": args.seed, "frame_dt_s": FRAME_DT,
              "routing_count": len(named), "pair_count": len(arrivals), "trajectory_count": len(lengths),
              "frame_count": sum(lengths), "repeat_control": repeat_difference,
              "groups": groups, "arrival_tip_match_sensitivity": sensitivity, "pairs": records}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    print(f"Saved {len(arrivals)} pairs and {sum(lengths)} frames to {args.output}", flush=True)


if __name__ == "__main__":
    main()
