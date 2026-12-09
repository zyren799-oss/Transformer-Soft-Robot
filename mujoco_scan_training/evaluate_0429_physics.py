"""Evaluate MuJoCo with the shared PCS calibration on the measured 0429 records."""

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "1003_model_release"
sys.path.insert(0, str(RELEASE / "python"))

from generate_report1_mujoco_validation import RotatingDiskMuJoCo


def errors(xyz, axis, truth, truth_axis):
    distance = np.linalg.norm(xyz - truth, axis=-1)
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(axis, truth_axis), axis=-1),
                                  (axis * truth_axis).sum(axis=-1)))
    return distance, angle


def summarize(distance, angle):
    return {
        key: {"mean": float(values.mean()), "p90": float(np.percentile(values, 90))}
        for key, values in (("ten_mm", distance), ("interior_mm", distance[:, :-1]),
                            ("tip_mm", distance[:, -1]), ("tip_axis_deg", angle))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--nominal", action="store_true", help="Reproduce the archived bending-only MuJoCo baseline")
    parser.add_argument("--pcs-profile", type=Path, default=ROOT / "output/pcs_system_0429_parallel/report.json",
                        help="PCS system calibration report used unless --nominal is passed")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Expected an empty output directory")

    # These commands and measurements were already paired in the PCS comparison.
    from evaluate_large_transformer_real_datasets import load_0429

    physical = RELEASE / "data/physical"
    real = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    ids = np.asarray(real["record_ids"])
    pulls = real["pulls"].ravel() * 1000
    truth, truth_axis = real["truth"] * 10, real["directions"]
    with np.load(ROOT / "output/pcs_target_pull_0429_physics/predictions.npz") as prior:
        for key, expected in (("record_id", ids), ("pull_mm", pulls),
                              ("all_truth_xyz_mm", truth), ("all_truth_tip_axis", truth_axis)):
            np.testing.assert_array_equal(prior[key], expected)
        pcs, pcs_axis = prior["all_pcs_xyz_mm"], prior["all_pcs_axes"][:, -1]
        is_target = np.isin(ids, prior["target_id"])

    archive = json.loads((RELEASE / "reports/mujoco100k_1003/summary.json").read_text(encoding="utf-8"))
    protocol = archive["data_generation"]["protocol"]
    options = {key: protocol[key] for key in ("ramp_time_s", "max_time_s", "stable_time_s", "velocity_tolerance")}
    calibration = None
    if args.nominal:
        simulator = RotatingDiskMuJoCo(protocol["timestep_s"])
        results = [simulator.solve(float(pull) / 1000, theta, **options)
                   for pull, theta in zip(pulls, real["angles"], strict=True)]
        rows = [(r["positions_cm"][1:] * 10, r["terminal_direction"], r["converged"], r["max_abs_qvel"],
                 r["tendon_force_n"], pull) for r, pull in zip(results, pulls, strict=True)]
    else:
        from transfer_pcs_0429 import load_setting, run_case, transferred_simulator

        profile, selected, radius = load_setting(args.pcs_profile)
        simulator = transferred_simulator(protocol["timestep_s"], profile["backbone_gpa"] * 1e9,
                                          profile["poisson_ratio"], radius, torsion=True)
        rows = []
        for pull, theta in zip(pulls, real["angles"], strict=True):
            xyz_i, axis_i, stable_i, force_i, effective_i = run_case(
                simulator, pull, theta, selected, profile["nominal_tendon_ea_n"], options)
            rows.append((xyz_i, axis_i, stable_i, np.max(np.abs(simulator.data.qvel)), force_i, effective_i))
        calibration = {"source": str(args.pcs_profile), "family": profile["best_family"], "fit_on_0429": True,
                       "young_modulus_gpa": profile["backbone_gpa"], "poisson_ratio": profile["poisson_ratio"],
                       "backbone_radius_m": radius, "axial_torsion_enabled": True,
                       "tendon_ea_n": profile["nominal_tendon_ea_n"] * selected["parameters"]["ea_ratio"],
                       "pull_scale": selected["parameters"]["pull_scale"],
                       "pull_offset_mm": selected["parameters"]["pull_offset_mm"], "rotation": selected["rotation"]}
    xyz, axis, stable, qvel, force, effective = (np.stack(values) for values in zip(*rows, strict=True))
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite MuJoCo positions")
    np.testing.assert_allclose(np.linalg.norm(axis, axis=-1), 1, atol=1e-8)
    model_errors = {name: errors(pos, direction, truth, truth_axis)
                    for name, pos, direction in (("pcs", pcs, pcs_axis), ("mujoco", xyz, axis))}

    def comparison(mask):
        return {"records": int(mask.sum()), "mujoco_converged": int(stable[mask].sum()),
                **{name: summarize(d[mask], a[mask]) for name, (d, a) in model_errors.items()}}

    report = {"mujoco_version": mujoco.__version__,
              "mujoco_configuration": "nominal" if args.nominal else "pcs_0429_calibrated",
              "pcs_calibration": calibration,
              "protocol": {"timestep_s": protocol["timestep_s"], **options},
              "all_0429": comparison(np.ones(len(ids), dtype=bool)),
              "paired_target_0429": comparison(is_target),
              "by_pull_mm": {str(float(pull)): comparison(pulls == pull) for pull in np.unique(pulls)}}
    args.output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output / "report.json").write_text(text, encoding="utf-8")
    np.savez_compressed(args.output / "predictions.npz", record_id=ids, pull_mm=pulls, is_target=is_target,
                        truth_xyz_mm=truth, truth_tip_axis=truth_axis, pcs_xyz_mm=pcs,
                        pcs_tip_axis=pcs_axis, mujoco_xyz_mm=xyz, mujoco_tip_axis=axis, converged=stable,
                        effective_pull_mm=effective, tendon_force_n=force)
    with (args.output / "per_record.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record_id", "pull_mm", "converged", "mujoco_max_abs_qvel",
                         *[f"{name}_{metric}" for name in model_errors
                           for metric in ("ten_mm", "interior_mm", "tip_mm", "tip_axis_deg")]])
        for i, record in enumerate(ids):
            writer.writerow([record, pulls[i], stable[i], qvel[i],
                             *[value for d, a in model_errors.values()
                               for value in (d[i].mean(), d[i, :-1].mean(), d[i, -1], a[i])]])
    print(json.dumps({k: report[k] for k in ("mujoco_configuration", "pcs_calibration", "all_0429",
                                             "paired_target_0429")}, indent=2))


if __name__ == "__main__":
    main()
