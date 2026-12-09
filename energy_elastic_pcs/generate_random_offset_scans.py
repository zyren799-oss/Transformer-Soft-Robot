"""Generate nominal PCS scans with independent continuous routing angles."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from generate_scans import HERE, REFERENCE, TOL, reference_check, write_csv
from pcs_solver import NOMINAL_E_PA, NOMINAL_NU, solve

MAX_PULL = 35.0
STEP = 5.0
OFFSETS = np.arange(7) * STEP


def solve_scan(pulls, angles):
    state = None
    frames = []
    for j, pull in enumerate(pulls):
        state, pos, axes, tension, residual = solve(
            float(pull), angles, state, young_modulus_pa=NOMINAL_E_PA, poisson_ratio=NOMINAL_NU)
        if not np.isfinite(np.r_[state, pos.ravel(), axes.ravel(), tension, residual]).all():
            return None, (j, "nonfinite")
        if residual > TOL:
            return None, (j, "residual")
        if tension < 0:
            return None, (j, "negative_tension")
        if not np.allclose(np.linalg.norm(axes, axis=-1), 1):
            return None, (j, "axis_norm")
        frames.append((pos * 1000, axes, tension, residual))
    return tuple(map(np.asarray, zip(*frames))), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "random_offset_2000")
    parser.add_argument("--scans", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--extend-from", type=Path, help="Existing scans.npz; keep its splits and add only train scans")
    args = parser.parse_args()
    if args.scans < 10 or args.scans % 10:
        parser.error("--scans must be a positive multiple of 10")
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {out}")
    check = reference_check(loadmat(REFERENCE))
    print(f"MATLAB cross-check: {check}", flush=True)
    rng = np.random.default_rng(args.seed)
    scans = []
    rejected = []
    seen = set()
    base_split = None
    if args.extend_from:
        with np.load(args.extend_from, allow_pickle=False) as base:
            keys = ("anchor_pull_mm", "pull_mm", "angles_deg", "positions_mm",
                    "disk_axes", "tension_n", "residual_norm")
            pulls = base["pull_mm"]
            if (pulls.ndim != 2 or pulls.shape[1] != 7
                    or not np.allclose(np.diff(pulls, axis=1), STEP)
                    or np.any((pulls <= 0) | (pulls >= MAX_PULL))):
                parser.error("--extend-from must be a seven-state random-offset dataset")
            scans = list(zip(*(base[k] for k in keys), strict=True))
            base_split = base["split"]
            base_ids = base["scan_ids"].tolist()
            seen = {tuple(scan[2]) for scan in scans}
            if len(seen) != len(scans) or len(base_split) != len(scans) or len(base_ids) != len(scans):
                parser.error("Invalid seed dataset")
            if len(scans) >= args.scans:
                parser.error("--scans must exceed the number of existing scans")
    base_count = len(scans)
    for candidate in range(1, 5 * (args.scans - base_count) + 1):
        angles = rng.uniform(-180, 180, size=10)
        anchor = float(rng.uniform(0, MAX_PULL))
        phase = anchor % STEP
        # Exact multiples would include both boundaries and give eight rows.
        if not 0 < phase < STEP or phase + OFFSETS[-1] >= MAX_PULL:
            rejected.append((candidate, anchor, "", "boundary", *angles))
            continue
        key = tuple(angles)
        if key in seen:
            rejected.append((candidate, anchor, "", "duplicate", *angles))
            continue
        seen.add(key)
        pulls = anchor + (np.arange(7) - int(anchor // STEP)) * STEP
        data, failure = solve_scan(pulls, angles)
        if failure:
            j, why = failure
            rejected.append((candidate, anchor, pulls[j], why, *angles))
            continue
        scans.append((anchor, pulls, angles, *data))
        if len(scans) % 100 == 0:
            print(f"{len(scans)}/{args.scans} scans; rejected={len(rejected)}", flush=True)
        if len(scans) == args.scans:
            break
    if len(scans) != args.scans:
        raise RuntimeError(f"Only {len(scans)} complete scans generated")

    anchor, pulls, angles, positions, axes, tension, residual = map(np.asarray, zip(*scans))
    n = len(scans)
    steps = pulls.shape[1]
    if base_split is None:
        ids = [f"scan_{i+1:04d}" for i in range(n)]
        split = np.repeat(["train", "validation", "test"], [8*n//10, n//10, n//10])
        np.random.default_rng(args.seed + 1).shuffle(split)
    else:
        ids = base_ids + [f"scan_ext_{i+1:05d}" for i in range(n - base_count)]
        if len(set(ids)) != n:
            raise ValueError("Export scan IDs are not unique")
        split = np.concatenate((base_split, np.repeat("train", n - base_count)))
    split_indices = {f"{s}_scan_indices": np.flatnonzero(split == s)
                     for s in ("train", "validation", "test")}
    out.mkdir(parents=True, exist_ok=True)
    disk_angles = [f"d{d}_angle_deg" for d in range(2, 12)]
    disk_positions = [f"d{d}_{a}_mm" for d in range(1, 12) for a in "xyz"]
    disk_axes = [f"d{d}_axis_{a}" for d in range(1, 12) for a in "xyz"]
    write_csv(out / "scans.csv", ["scan_id", "split", "anchor_pull_mm", *disk_angles],
              ((sid, split[i], anchor[i], *angles[i]) for i, sid in enumerate(ids)))
    write_csv(
        out / "states.csv",
        ["state_id", "previous_state_id", "scan_id", "split", "step_index", "pull_mm",
         *disk_angles, *disk_positions, *disk_axes, "tension_n", "residual_norm"],
        (
            (f"{sid}_{j:02d}", "" if j == 0 else f"{sid}_{j-1:02d}", sid, split[i], j,
             pulls[i, j], *angles[i], *positions[i, j].ravel(), *axes[i, j].ravel(),
             tension[i, j], residual[i, j])
            for i, sid in enumerate(ids) for j in range(steps)
        ),
    )
    write_csv(out / "rejected_scans.csv",
              ["candidate", "anchor_pull_mm", "failed_pull_mm", "reason", *disk_angles], rejected)
    s, j = np.meshgrid(np.arange(n), np.arange(1, steps), indexing="ij")
    s, j = s.ravel(), j.ravel()
    common = j >= 3
    np.savez_compressed(
        out / "scans.npz", scan_ids=ids, split=split, anchor_pull_mm=anchor,
        pull_mm=pulls, angles_deg=angles, positions_mm=positions, disk_axes=axes,
        tip_position_mm=positions[:, :, -1], tip_axis=axes[:, :, -1],
        tension_n=tension, residual_norm=residual,
        h1_scan_idx=s, h1_target_idx=j, h1_history_idx=j-1,
        common_scan_idx=s[common], common_target_idx=j[common],
        common_h3_history_idx=j[common, None]-np.array([3, 2, 1]), **split_indices,
    )
    metadata = {
        "model": "Nominal MATLAB chain-rule PCS equations, Python solver",
        "scan_count": n, "states_per_scan": steps, "state_count": n*steps,
        "seed": args.seed, "split_seed": args.seed + 1 if base_split is None else None,
        "extended_from": str(args.extend_from) if args.extend_from else None,
        "existing_scan_count": base_count, "new_scan_count": n - base_count,
        "split_policy": "new scans train only" if base_split is not None else "shuffled 80/10/10",
        "angles_deg": {"distribution": "independent continuous uniform",
                       "range": [-180, 180], "adjacent_angle_filter": None},
        "pull_mm": {"anchor_distribution": "continuous uniform", "bounds": [0, MAX_PULL],
                    "step": STEP, "extreme_float_boundary_candidates_resampled": True},
        "nominal_parameters_only": True, "coordinates": "base origin, +Z down, mm",
        "split_counts": {s: int(np.count_nonzero(split == s)) for s in np.unique(split)},
        "rejected_scan_count": len(rejected), "cross_check": check,
        "max_residual_norm": float(residual.max()),
        "note": "Quasistatic equilibria, not measured time histories.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {n} scans and {n*steps} equilibria to {out}", flush=True)


if __name__ == "__main__":
    main()
