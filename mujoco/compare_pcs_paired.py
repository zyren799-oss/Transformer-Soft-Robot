"""Recompute 100 matched PCS and MuJoCo equilibria from large PCS commands."""

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from evaluate_0429_physics import ROOT, RELEASE, RotatingDiskMuJoCo, errors, summarize

sys.path.insert(0, str(ROOT / "energy_elastic_pcs"))
from pcs_solver import NOMINAL_E_PA, NOMINAL_NU, solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Expected an empty output directory")

    data_path = ROOT / "energy_elastic_pcs/random_offset_15000/scans.npz"
    rng = np.random.default_rng(args.seed)
    edges = np.arange(0, 36, 7)
    bands = list(zip(edges[:-1], edges[1:], strict=True))
    with np.load(data_path, allow_pickle=False) as data:
        grid = data["pull_mm"]
        selected, used = [], set()
        for lo, hi in bands:
            candidates = rng.permutation(np.argwhere((grid >= lo) & (grid < hi)))
            chosen = []
            for scan, step in candidates:
                if scan not in used:
                    chosen.append((scan, step))
                    used.add(scan)
                if len(chosen) == 20:
                    break
            if len(chosen) != 20:
                raise ValueError(f"Not enough distinct scans in [{lo}, {hi})")
            selected.extend(chosen)
        scans, steps = np.asarray(selected).T
        pulls = grid[scans, steps]
        angles, scan_ids = data["angles_deg"][scans], data["scan_ids"][scans]
        archived_xyz = data["positions_mm"][scans, steps, 1:]

    protocol = json.loads((RELEASE / "reports/mujoco100k_1003/summary.json").read_text(
        encoding="utf-8"))["data_generation"]["protocol"]
    options = {k: protocol[k] for k in ("ramp_time_s", "max_time_s", "stable_time_s", "velocity_tolerance")}
    simulator = RotatingDiskMuJoCo(protocol["timestep_s"])
    pcs_xyz, pcs_axis, mj_xyz, mj_axis, converged, residuals = [], [], [], [], [], []
    for i, (pull, theta) in enumerate(zip(pulls, angles, strict=True), start=1):
        _, xyz, axis, tension, residual = solve(
            float(pull), theta, young_modulus_pa=NOMINAL_E_PA, poisson_ratio=NOMINAL_NU)
        if not np.isfinite([tension, residual]).all() or tension < 0 or residual > 1e-8:
            raise ValueError(f"PCS equilibrium failed for case {i}: {residual=}, {tension=}")
        result = simulator.solve(float(pull) / 1000, theta, **options)
        pcs_xyz.append(xyz[1:] * 1000)
        pcs_axis.append(axis[-1])
        mj_xyz.append(result["positions_cm"][1:] * 10)
        mj_axis.append(result["terminal_direction"])
        converged.append(result["converged"])
        residuals.append(residual)
        if i % 20 == 0:
            print(f"Computed {i}/100 matched cases", flush=True)

    pcs_xyz, pcs_axis, mj_xyz, mj_axis = map(np.asarray, (pcs_xyz, pcs_axis, mj_xyz, mj_axis))
    converged = np.asarray(converged)
    if not np.isfinite(mj_xyz).all() or not np.isfinite(pcs_xyz).all():
        raise ValueError("Nonfinite positions")
    for axis in (pcs_axis, mj_axis):
        np.testing.assert_allclose(np.linalg.norm(axis, axis=-1), 1, atol=1e-8)
    archive_difference = np.linalg.norm(pcs_xyz - archived_xyz, axis=-1).max()
    if archive_difference > .01:
        raise ValueError(f"Recomputed PCS disagrees with archived PCS by {archive_difference} mm")
    distance, angle = errors(mj_xyz, mj_axis, pcs_xyz, pcs_axis)

    def stats(mask):
        return {"count": int(mask.sum()), "mujoco_converged": int(converged[mask].sum()),
                **summarize(distance[mask], angle[mask])}

    report = {
        "source": str(data_path.relative_to(ROOT)), "seed": args.seed,
        "sampling": "20 per pull band; distinct angle scans; no selection on output or convergence",
        "mujoco_version": mujoco.__version__, "protocol": {"timestep_s": protocol["timestep_s"], **options},
        "max_pcs_archive_difference_mm": float(archive_difference),
        "all": stats(np.ones(len(pulls), dtype=bool)),
        "converged_only": stats(converged) if converged.any() else None,
        "by_pull_mm": {f"{lo}-{hi}": stats((pulls >= lo) & (pulls < hi)) for lo, hi in bands},
        "worst_tip_case": {"case_id": int(distance[:, -1].argmax()) + 1,
                           "distance_mm": float(distance[:, -1].max())},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output / "report.json").write_text(text, encoding="utf-8")
    delta = mj_xyz - pcs_xyz
    np.savez_compressed(args.output / "paired.npz", scan_id=scan_ids, step=steps,
                        pull_mm=pulls, angles_deg=angles, pcs_xyz_mm=pcs_xyz, mujoco_xyz_mm=mj_xyz,
                        pcs_tip_axis=pcs_axis, mujoco_tip_axis=mj_axis, delta_xyz_mm=delta,
                        disk_distance_mm=distance, tip_axis_difference_deg=angle,
                        mujoco_converged=converged, pcs_residual_norm=residuals)
    with (args.output / "per_case.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "scan_id", "step", "pull_mm", "mujoco_converged",
                         *(f"disk{n}_rotation_deg" for n in range(2, 12)),
                         "mean_ten_mm", "mean_interior_mm", "tip_mm", "tip_axis_deg"])
        for i in range(len(pulls)):
            writer.writerow([i + 1, scan_ids[i], steps[i], pulls[i], converged[i], *angles[i],
                             distance[i].mean(), distance[i, :-1].mean(), distance[i, -1], angle[i]])
    with (args.output / "per_disk.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "disk", *(f"{k}_{a}_mm" for k in ("pcs", "mujoco", "delta") for a in "xyz"),
                         "distance_mm"])
        for i, j in np.ndindex(distance.shape):
            writer.writerow([i + 1, j + 2, *pcs_xyz[i, j], *mj_xyz[i, j], *delta[i, j], distance[i, j]])
    print(text)


if __name__ == "__main__":
    main()
