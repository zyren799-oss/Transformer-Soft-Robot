"""Generate fixed-routing, 5 mm quasistatic PCS scans and history indices."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from pcs_solver import NOMINAL_E_PA, NOMINAL_NU, solve

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "1003_model_release/reports/chain_rule_0429_priors.mat"
PULLS = np.arange(5, 31, 5)
QUOTAS = {"sparse": 300, "moderate": 150, "complex": 50}
ACTIVE = {"sparse": (1, 2, 3), "moderate": (4, 5, 6), "complex": (7, 8, 9, 10)}
TOL = 1e-8


def reference_check(ref):
    positions = []
    axes = []
    for pull, angles in zip(ref["pulls_m"].ravel(), ref["angles_deg"]):
        _, p, d, _, r = solve(pull * 1000, angles, young_modulus_pa=NOMINAL_E_PA, poisson_ratio=NOMINAL_NU)
        if not np.isfinite(r) or r > TOL:
            raise RuntimeError("Archived MATLAB command failed to solve")
        positions.append(p[1:] * 100)
        axes.append(d[-1])
    p_error = float(np.linalg.norm(10*(np.asarray(positions) - ref["positions_cm"]), axis=-1).max())
    d_error = float(np.linalg.norm(np.asarray(axes) - ref["directions"], axis=-1).max())
    if p_error > 0.01 or d_error > 1e-4:
        raise RuntimeError(f"MATLAB cross-check failed: {p_error=} {d_error=}")
    return {"cases": len(positions), "max_disk_error_mm": p_error, "max_tip_axis_vector_error": d_error}


def sample_angles(rng, tier):
    angles = np.zeros(10, dtype=int)
    count = rng.choice(ACTIVE[tier])
    idx = rng.choice(10, size=count, replace=False)
    # Favor moderate routing changes and keep a few larger rotations.
    magnitudes = [30, 60, 90] if tier == "sparse" else [30, 60, 90, 120]
    weights = [.30, .30, .40] if tier == "sparse" else [.30, .25, .35, .10]
    angles[idx] = rng.choice(magnitudes, count, p=weights) * rng.choice([-1, 1], count)
    return angles


def solve_scan(angles):
    state = None
    rows = []
    for pull in PULLS:
        state, p, axes, tension, residual = solve(
            int(pull), angles, state, young_modulus_pa=NOMINAL_E_PA, poisson_ratio=NOMINAL_NU)
        if not np.isfinite(np.r_[state, p.ravel(), axes.ravel(), tension, residual]).all():
            return None
        if residual > TOL or tension < 0:
            return None
        rows.append((p*1000, axes, tension, residual))
    p, axes, tension, residual = map(np.asarray, zip(*rows))
    if not np.allclose(p[:, 0], 0) or not np.allclose(np.linalg.norm(axes, axis=-1), 1):
        raise RuntimeError("Invalid geometry")
    return p, axes, tension, residual


def write_csv(path, header, data):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {out}. Choose a new --output directory.")
    ref = loadmat(REFERENCE)
    verification = reference_check(ref)
    print(f"MATLAB cross-check: {verification}", flush=True)
    # Exclude archived experimental angle vectors, including the all-zero routing.
    reserved = {tuple(row) for row in ref["angles_deg"].astype(int).tolist()}
    seen = set(reserved)
    sampling_rng = np.random.default_rng(42)
    split_rng = np.random.default_rng(43)
    scans = []
    rejected = Counter()
    for tier, count in QUOTAS.items():
        splits = np.repeat(["train", "validation", "test"], [count*8//10, count//10, count//10])
        split_rng.shuffle(splits)
        accepted = 0
        for _ in range(count * 100):
            if accepted == count:
                break
            angles = sample_angles(sampling_rng, tier)
            adjacent = np.diff(np.r_[0, angles])
            if np.max(np.abs((adjacent + 180) % 360 - 180)) > 120:
                rejected["adjacent_angle_rule"] += 1
                continue
            key = tuple(angles)
            if key in seen:
                rejected["duplicate_or_reserved"] += 1
                continue
            seen.add(key)
            data = solve_scan(angles)
            if data is None:
                rejected["incomplete_equilibrium_scan"] += 1
                continue
            scans.append((tier, splits[accepted], angles, *data))
            accepted += 1
            if accepted % 50 == 0:
                print(f"{tier}: {accepted}/{count}", flush=True)
        if accepted != count:
            raise RuntimeError(f"Only generated {accepted} complete {tier} scans")

    tier, split, angles, p, axes, tension, residual = map(np.asarray, zip(*scans))
    ids = [f"scan_{i+1:04}" for i in range(len(scans))]
    out.mkdir(parents=True, exist_ok=True)
    disk_angles = [f"d{d}_angle_deg" for d in range(2, 12)]
    xyz = "xyz"
    disk_positions = [f"d{d}_{a}_mm" for d in range(1, 12) for a in xyz]
    disk_axes = [f"d{d}_axis_{a}" for d in range(1, 12) for a in xyz]
    write_csv(out / "scans.csv", ["scan_id", "split", "tier", *disk_angles],
              ((sid, split[i], tier[i], *angles[i]) for i, sid in enumerate(ids)))
    write_csv(
        out / "states.csv",
        ["state_id", "previous_state_id", "scan_id", "split", "step_index", "pull_mm",
         *disk_angles, *disk_positions, *disk_axes, "tension_n", "residual_norm"],
        (
            (f"{sid}_{pull:02}mm", "" if j == 0 else f"{sid}_{PULLS[j-1]:02}mm",
             sid, split[i], j, pull, *angles[i], *p[i, j].ravel(), *axes[i, j].ravel(),
             tension[i, j], residual[i, j])
            for i, sid in enumerate(ids) for j, pull in enumerate(PULLS)
        ),
    )
    scan_idx, step_idx = np.meshgrid(np.arange(len(ids)), np.arange(1, len(PULLS)), indexing="ij")
    scan_idx, step_idx = scan_idx.ravel(), step_idx.ravel()
    common = step_idx >= 3
    train_indices = {f"{s}_scan_indices": np.flatnonzero(split == s)
                     for s in ("train", "validation", "test")}
    np.savez_compressed(
        out / "scans.npz", scan_ids=ids, split=split, tier=tier, pull_mm=PULLS,
        angles_deg=angles, positions_mm=p, disk_axes=axes, tip_position_mm=p[:, :, -1],
        tip_axis=axes[:, :, -1], tension_n=tension, residual_norm=residual,
        h1_scan_idx=scan_idx, h1_target_idx=step_idx, h1_history_idx=step_idx-1,
        common_scan_idx=scan_idx[common], common_target_idx=step_idx[common],
        common_h3_history_idx=step_idx[common, None]-np.array([3, 2, 1]), **train_indices,
    )
    metadata = {
        "model": "Nominal MATLAB chain-rule PCS equations, Python solver",
        "scan_count": len(ids), "state_count": len(ids)*len(PULLS),
        "pull_mm": PULLS.tolist(), "nominal_parameters_only": True,
        "coordinates": "origin at base, +Z down, positions in mm",
        "sampling": {"seed": 42, "angle_increment_deg": 30, "max_adjacent_circular_difference_deg": 120,
                     "tier_counts": dict(Counter(tier)), "reserved_0429_angles_deg": sorted(reserved),
                     "rejected_candidates": dict(rejected)},
        "split_counts": dict(Counter(split)), "split_seed": 43,
        "cross_check": verification, "max_residual_norm": float(residual.max()),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(ids)} scans and {len(ids)*len(PULLS)} states to {out}", flush=True)


if __name__ == "__main__":
    main()
