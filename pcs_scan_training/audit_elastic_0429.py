"""Rebuild 0429 coordinates and test base-fixed alignment of nominal elastic PCS."""

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

from pcs_solver import NOMINAL_E_PA, NOMINAL_NU, solve

ROOT = Path(__file__).resolve().parents[1]
PHYSICAL = ROOT / "1003_model_release/data/physical"
POINT = re.compile(r"Point\s+(\d+):\s*\[([^]]+)\]")


def points(text):
    rows = [(int(i), [float(v) for v in xyz.split(",")]) for i, xyz in POINT.findall(text)]
    if [i for i, _ in rows] != list(range(11)) or any(len(p) != 3 for _, p in rows):
        raise ValueError("Expected exactly Point 00 through Point 10")
    return np.asarray([p for _, p in rows])


def rotate(p, q):
    u, _, vt = np.linalg.svd(p.reshape(-1, 3).T @ q.reshape(-1, 3))
    u[:, -1] *= np.linalg.det(u @ vt)
    return u @ vt


def angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def metrics(p, q):
    d = np.linalg.norm(p[:, 1:] - q[:, 1:], axis=-1)
    return {"ten_mm": float(d.mean()), "interior_mm": float(d[:, :-1].mean()),
            "tip_mm": float(d[:, -1].mean()), "tip_p90_mm": float(np.percentile(d[:, -1], 90))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Expected an empty output directory")
    spec = importlib.util.spec_from_file_location("orientation_0429", PHYSICAL / "0429_orientation_utils.py")
    orientation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orientation)
    elastic = ROOT / "chain_rule_elastic_energy_extended"
    archive = ROOT / "1003_model_release/matlab_physics"
    core = ("solve_tendon_pose_energy.m", "residualsN_full_tendon_energy.m",
            "oneSegmentPose_withJacob.m", "strainspaceToNodes.m")
    if not all((elastic / f).read_bytes() == (archive / f).read_bytes() for f in core):
        raise ValueError("Elastic core differs from the archived solver; do not substitute Python")

    ids, groups, pulls, predicted, measured, deviations = [], [], [], [], [], []
    for group in sorted(p for p in (PHYSICAL / "0429").glob("*_0429") if p.is_dir()):
        theta = orientation.parse_folder_angles_deg(group.name, negate=True)
        for i, capture in enumerate(orientation.list_dataset_captures(group)):
            pull = 0.0 if i == 0 else orientation.lact_mm_for_capture_index(i)
            if pull is None:
                continue
            transformed = orientation.find_transformed_log(capture)
            raw = transformed.with_name("reconstruction_log.txt").read_text(encoding="utf-8")
            xyz = points(raw.split("[3D Points]", 1)[1].split("[Camera Positions]", 1)[0])
            r, s = orientation.parse_small_arm_transform_from_log(transformed)
            logged = points(transformed.read_text(encoding="utf-8")) * 10
            rebuilt = (xyz - xyz[0]) @ r.T * (10 * s)
            deviations.append(np.linalg.norm(rebuilt - logged, axis=-1).max())
            _, p, _, tension, residual = solve(pull, theta, young_modulus_pa=NOMINAL_E_PA, poisson_ratio=NOMINAL_NU)
            if not np.isfinite(p).all() or not np.isfinite(residual) or residual > 1e-8 or tension < 0:
                raise ValueError(f"Invalid PCS solve: {capture}, {pull} mm")
            ids.append(f"{group.name}/{capture.name}")
            groups.append(group.name)
            pulls.append(pull)
            predicted.append(p * 1000)
            measured.append(rebuilt)
    groups, pulls, p, q = map(np.asarray, (groups, pulls, predicted, measured))
    test = pulls > 0
    if max(deviations) > 0.03 or len(p) != 41 or test.sum() != 35:
        raise ValueError(f"Unexpected raw rebuild: {len(p)} captures, {max(deviations)} mm difference")
    with np.load(ROOT / "output/mujoco_0429_physics/predictions.npz") as previous:
        np.testing.assert_array_equal(np.asarray(ids)[test], previous["record_id"])
        old_delta = np.linalg.norm(p[test, 1:] - previous["pcs_xyz_mm"], axis=-1).max()
        np.testing.assert_allclose(p[test, 1:], previous["pcs_xyz_mm"], atol=1e-5, rtol=0)
    r = rotate(p[~test], q[~test])
    methods = {"original": p, "flip_z": p * [1, 1, -1], "shared_first_capture_rotation": p @ r,
               "same_group_first_capture_rotation": p.copy(), "per_target_base_fixed_oracle": p.copy()}
    rotation_by_group = {}
    for group in np.unique(groups):
        mask = groups == group
        rr = rotate(p[mask & ~test], q[mask & ~test])
        methods["same_group_first_capture_rotation"][mask] = p[mask] @ rr
        rotation_by_group[group] = angle(rr)
    for i in np.flatnonzero(test):
        methods["per_target_base_fixed_oracle"][i] = p[i] @ rotate(p[i], q[i])
    report = {
        "solver": "Python equivalent of the archived MATLAB elastic model; not native MATLAB execution",
        "captures": len(p), "scored_captures": int(test.sum()), "reference_captures": int((~test).sum()),
        "pull_protocol": "Nominal index-based ladder; first capture treated as 0 mm for diagnostics only",
        "max_raw_rebuild_vs_transformed_mm": float(max(deviations)),
        "max_recomputed_vs_prior_prediction_mm": float(old_delta),
        "shared_reference_rotation_deg": angle(r), "reference_rotation_by_group_deg": rotation_by_group,
        "results": {name: metrics(a[test], q[test]) for name, a in methods.items()},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(text + "\n", encoding="utf-8")
    with (args.output / "per_disk.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["record_id", "nominal_pull_mm", "point", "real_x_mm", "real_y_mm", "real_z_mm",
                         *(f"{name}_{k}" for name in methods for k in ("x_mm", "y_mm", "z_mm", "error_mm"))])
        for i, j in np.ndindex(len(p), 11):
            writer.writerow([ids[i], pulls[i], j, *q[i, j],
                             *(v for a in methods.values() for v in (*a[i, j], np.linalg.norm(a[i, j] - q[i, j])))])
    print(text)


if __name__ == "__main__":
    main()
