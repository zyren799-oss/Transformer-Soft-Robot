"""Generate packed MuJoCo trajectories for the temporal shape benchmark."""

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments/ablations/continuous"))
from generate_trajectories import DT, FRAME_DT, RotatingDiskMuJoCo, physical_parameters, simulate

PROTOCOLS = tuple(product((10, 25), (25, 30)))
TARGET_STRIDE = 10
SPLIT_SEED = 3108
SIM = None


def init_worker():
    global SIM
    SIM = RotatingDiskMuJoCo(DT)


def run_routing(angles):
    result = []
    for speed, peak in PROTOCOLS:
        rows, checks = simulate(SIM, angles, speed, peak, 0.0)
        time, pull, _, positions, axis, qvel = map(np.asarray, zip(*rows, strict=True))
        anchors = np.array([checks[f"arrival_{direction}_frame"] for direction in ("up", "down")])
        if (not all(np.isfinite(a).all() for a in (time, pull, positions, axis, qvel))
                or not np.allclose(np.diff(time), FRAME_DT)
                or not np.allclose(positions[:, 0], 0)
                or not np.allclose(np.linalg.norm(axis, axis=-1), 1)
                or not np.allclose(pull[anchors], 20) or not (np.diff(pull)[anchors - 1] * [1, -1] > 0).all()):
            raise ValueError(f"Invalid trajectory: angles={angles}, speed={speed}, peak={peak}")
        result.append((pull, positions, axis, qvel, anchors))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "random_offset_100k")
    parser.add_argument("--routings", type=int, default=672)
    parser.add_argument("--seed", type=int, default=3109)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.routings < 12 or args.workers < 1:
        parser.error("Need at least 12 routings and one worker")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty")
    angles = np.random.default_rng(args.seed).uniform(-180, 180, (args.routings, 10))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        trajectories = []
        for count, result in enumerate(pool.map(run_routing, angles), 1):
            trajectories.extend(result)
            if count == args.routings or count % 24 == 0:
                print(f"{count}/{args.routings} routings complete", flush=True)
    pull, positions, axis, velocity, arrivals = zip(*trajectories, strict=True)
    lengths = np.array(list(map(len, pull)), dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths)]
    arrivals = np.stack(arrivals).astype(np.int32)
    target_indices = [np.union1d(np.arange(0, length, TARGET_STRIDE), target)
                      for length, target in zip(lengths, arrivals, strict=True)]
    target_counts = list(map(len, target_indices))
    route = np.repeat(np.arange(len(angles)), len(PROTOCOLS))
    order = np.random.default_rng(SPLIT_SEED).permutation(len(angles))
    holdout = len(angles) // 6
    split_by_route = np.zeros(len(angles), dtype=np.int8)
    split_by_route[order[-2 * holdout:-holdout]] = 1
    split_by_route[order[-holdout:]] = 2
    split = split_by_route[route]
    counts = {name: {"routings": int((split_by_route == i).sum()),
                     "trajectories": int((split == i).sum()),
                     "targets": int(np.asarray(target_counts)[split == i].sum())}
              for i, name in enumerate(("train", "validation", "test"))}

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "trajectories.npz", angles_deg=angles, trajectory_routing=route,
        trajectory_offsets=offsets, arrival_local_indices=arrivals, split_by_routing=split_by_route,
        speed_peak=np.tile(PROTOCOLS, (len(angles), 1)), frame_dt_s=FRAME_DT, target_stride=TARGET_STRIDE,
        pull_mm=np.concatenate(pull).astype(np.float32),
        positions_mm=np.concatenate(positions).astype(np.float32),
        tip_axis=np.concatenate(axis).astype(np.float32),
        max_abs_qvel_rad_s=np.concatenate(velocity).astype(np.float32),
        target_offsets=np.r_[0, np.cumsum(target_counts)], target_local_indices=np.concatenate(target_indices),
    )
    metadata = {
        "simulator": f"MuJoCo {mujoco.__version__}", "simulation_dt_s": DT,
        "saved_frame_dt_s": FRAME_DT, "target_interval_s": FRAME_DT * TARGET_STRIDE,
        "routing_seed": args.seed, "split_seed": SPLIT_SEED,
        "routing_count": len(angles), "trajectory_count": len(lengths),
        "frame_count": int(offsets[-1]), "target_count": sum(target_counts), "split_counts": counts,
        "protocols_speed_mm_s_peak_mm": PROTOCOLS, "physical_parameters": physical_parameters(),
        "coordinates": "robot base origin, +Z down, mm",
        "note": "Nominal simulation. Splits are disjoint by angle vector; trajectories share four motion protocols.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata["split_counts"], indent=2), flush=True)
    print(f"Saved {metadata['target_count']:,} targets and {offsets[-1]:,} frames to {out}", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
