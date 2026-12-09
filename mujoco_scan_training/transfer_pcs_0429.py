"""Replay the PCS 0429 calibration in MuJoCo without refitting it."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from evaluate_0429_physics import RELEASE, ROOT, RotatingDiskMuJoCo, errors, mujoco, np, summarize
from generate_report1_mujoco_validation import (
    BACKBONE_RADIUS_M, REFERENCE_TENDON_LENGTH_M, SUBLINK_LENGTH_M, make_model_xml,
)


def transferred_simulator(timestep, modulus, poisson, radius, torsion, *, disk_gravity_only=False):
    sim = RotatingDiskMuJoCo(timestep)
    xml = ET.fromstring(make_model_xml(timestep))
    bend = modulus * math.pi * radius**4 / (4 * SUBLINK_LENGTH_M)
    twist = bend / (1 + poisson)
    default = xml.find("./default/joint")
    default.set("stiffness", str(bend))
    default.set("damping", str(0.035 * bend))
    for joint in xml.findall(".//worldbody//joint"):
        if torsion and joint.get("name").endswith("_y"):
            body_name = joint.get("name").removesuffix("_y").replace("joint_", "link_", 1)
            body = xml.find(f".//body[@name='{body_name}']")
            body.insert(list(body).index(joint) + 1, ET.Element("joint", {
                "name": joint.get("name").removesuffix("_y") + "_z",
                "axis": "0 0 1", "stiffness": str(twist), "damping": str(0.035 * twist),
            }))
    for geom in xml.findall(".//worldbody//geom"):
        if geom.get("name").startswith("backbone_"):
            geom.set("size", str(radius))
    if disk_gravity_only:
        for body in xml.findall(".//worldbody//body"):
            capsule = body.find("./geom[@type='capsule']")
            if capsule is not None:
                if body.find("./geom[@type='cylinder']") is None:
                    body.set("gravcomp", "1")
                else:
                    capsule.set("mass", "0")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for kind, ids in ((mujoco.mjtObj.mjOBJ_SITE, [*sim.route_ids, *sim.center_ids]),
                      (mujoco.mjtObj.mjOBJ_BODY, [sim.tip_body_id]),
                      (mujoco.mjtObj.mjOBJ_ACTUATOR, [sim.actuator_id]),
                      (mujoco.mjtObj.mjOBJ_TENDON, [sim.tendon_id])):
        for obj_id in ids:
            assert mujoco.mj_id2name(model, kind, obj_id) == mujoco.mj_id2name(sim.model, kind, obj_id)
    sim.model, sim.data = model, mujoco.MjData(model)
    return sim


def run_equilibrium(sim, pull_mm, angles, setting, nominal_ea, options):
    params = setting["parameters"]
    pull_m = (float(pull_mm) * params["pull_scale"] + params["pull_offset_mm"]) / 1000
    target_length = REFERENCE_TENDON_LENGTH_M - pull_m
    lo, hi = sim.model.actuator_ctrlrange[sim.actuator_id]
    if not lo <= target_length <= hi:
        raise ValueError(f"Tendon target {target_length} m outside actuator control range")
    # Match the PCS static tension law at this command: T = EA*(length-target)/target.
    kp = nominal_ea * params["ea_ratio"] / target_length
    sim.model.actuator_gainprm[sim.actuator_id, 0] = kp
    sim.model.actuator_biasprm[sim.actuator_id, 1] = -kp
    result = sim.solve(pull_m, angles, **options)
    force_lo, force_hi = -sim.model.actuator_forcerange[sim.actuator_id, ::-1]
    expected = np.clip(kp * (result["final_tendon_length_m"] - target_length), force_lo, force_hi)
    np.testing.assert_allclose(result["tendon_force_n"], expected, atol=1e-4, rtol=0)
    return result, pull_m * 1000


def run_case(sim, pull_mm, angles, setting, nominal_ea, options):
    result, effective = run_equilibrium(sim, pull_mm, angles, setting, nominal_ea, options)
    rotation = np.asarray(setting["rotation"])
    return (result["positions_cm"][1:] @ rotation * 10, result["terminal_direction"] @ rotation,
            result["converged"], result["tendon_force_n"], effective)


def load_setting(path):
    profile = json.loads(path.read_bytes())
    radius = profile.get("backbone_radius_mm", BACKBONE_RADIUS_M * 1000) / 1000
    return profile, profile["families"][profile["best_family"]], radius


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pcs-profile", type=Path, default=ROOT / "output/pcs_system_0429_parallel/report.json")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Expected an empty output directory")

    from evaluate_large_transformer_real_datasets import load_0429
    sys.path.insert(0, str(ROOT / "pcs_scan_training"))
    from pcs_solver import R as PCS_RADIUS, solve as solve_pcs

    physical = RELEASE / "data/physical"
    real = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    ids = np.asarray(real["record_ids"])
    pulls = real["pulls"].ravel() * 1000
    groups = np.asarray([i.split("/")[0] for i in ids])
    truth, truth_axis = real["truth"] * 10, real["directions"]
    pcs_bytes = args.pcs_profile.read_bytes()
    profile = json.loads(pcs_bytes)
    family = profile["best_family"]
    full = profile["families"][family]
    folds = profile["folds"][family]
    with np.load(args.pcs_profile.with_name("predictions.npz")) as pcs:
        np.testing.assert_array_equal(ids, pcs["record_id"])
        np.testing.assert_array_equal(pulls, pcs["pull_mm"])
        np.testing.assert_allclose(truth, pcs["truth_xyz_mm"][:, 1:], atol=2e-5, rtol=0)
        saved_pcs = {"full": pcs[f"{family}_all_data_xyz_mm"][:, 1:],
                     "held_out": pcs[f"{family}_held_out_xyz_mm"][:, 1:]}
    with np.load(ROOT / "output/mujoco_0429_physics/predictions.npz") as old:
        np.testing.assert_array_equal(ids, old["record_id"])
        archived = old["mujoco_xyz_mm"].copy()

    archive = json.loads((RELEASE / "reports/mujoco100k_1003/summary.json").read_text(encoding="utf-8"))
    protocol = archive["data_generation"]["protocol"]
    timestep = protocol["timestep_s"]
    options = {key: protocol[key] for key in ("ramp_time_s", "max_time_s", "stable_time_s", "velocity_tolerance")}
    native = RotatingDiskMuJoCo(timestep)
    baseline = [native.solve(p / 1000, theta, **options) for p, theta in zip(pulls, real["angles"], strict=True)]
    results = {"nominal": [(r["positions_cm"][1:] * 10, r["terminal_direction"], r["converged"],
                           r["tendon_force_n"], p) for r, p in zip(baseline, pulls, strict=True)]}
    nominal_xyz = np.stack([r[0] for r in results["nominal"]])
    np.testing.assert_allclose(nominal_xyz, archived, atol=1e-5, rtol=0)
    radius = profile.get("backbone_radius_mm", BACKBONE_RADIUS_M * 1000) / 1000
    if not math.isclose(radius, PCS_RADIUS, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Profile radius must match the PCS solver radius")
    for label, torsion in (("native_transfer", False), ("torsion_transfer", True)):
        sim = transferred_simulator(timestep, profile["backbone_gpa"] * 1e9, profile["poisson_ratio"],
                                    radius, torsion)
        for mode in ("full", "held_out"):
            results[f"{label}_{mode}"] = [
                run_case(sim, p, theta, full if mode == "full" else folds[group], profile["nominal_tendon_ea_n"], options)
                for p, theta, group in zip(pulls, real["angles"], groups, strict=True)]

    for mode in ("full", "held_out"):
        rows = []
        for pull, theta, group in zip(pulls, real["angles"], groups, strict=True):
            setting = full if mode == "full" else folds[group]
            params, rotation = setting["parameters"], np.asarray(setting["rotation"])
            effective = float(pull) * params["pull_scale"] + params["pull_offset_mm"]
            _, pos, axis, force, residual = solve_pcs(
                effective, theta, young_modulus_pa=profile["backbone_gpa"] * 1e9,
                poisson_ratio=profile["poisson_ratio"], tendon_ea_n=profile["nominal_tendon_ea_n"] * params["ea_ratio"])
            if not np.isfinite(force + residual) or force < 0 or residual > 1e-8:
                raise ValueError(f"Invalid PCS equilibrium for {group} at {effective:.3f} mm")
            rows.append((pos[1:] @ rotation * 1000, axis[-1] @ rotation, True, force, effective))
        np.testing.assert_allclose(np.stack([row[0] for row in rows]), saved_pcs[mode], atol=1e-5, rtol=0)
        results[f"pcs_{mode}"] = rows

    arrays, scores, per_record = {}, {}, {}
    for name, rows in results.items():
        xyz, axis, stable, force, effective = (np.stack(values) for values in zip(*rows, strict=True))
        distance, angle = errors(xyz, axis, truth, truth_axis)
        np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 1, atol=1e-8)
        scores[name] = {
            "converged": int(stable.sum()), "all": summarize(distance, angle),
            "by_group": {g: summarize(distance[groups == g], angle[groups == g]) for g in sorted(set(groups))},
        }
        for field, values in (("xyz_mm", xyz), ("tip_axis", axis), ("converged", stable),
                              ("tendon_force_n", force), ("effective_pull_mm", effective)):
            arrays[f"{name}_{field}"] = values
        per_record[name] = zip(stable, distance.mean(axis=1), distance[:, -1], angle, strict=True)
    paired = {}
    for mode in ("full", "held_out"):
        mj, pcs = f"torsion_transfer_{mode}", f"pcs_{mode}"
        np.testing.assert_allclose(arrays[f"{mj}_effective_pull_mm"], arrays[f"{pcs}_effective_pull_mm"],
                                   atol=1e-10, rtol=0)
        distance, angle = errors(arrays[f"{mj}_xyz_mm"], arrays[f"{mj}_tip_axis"],
                                 arrays[f"{pcs}_xyz_mm"], arrays[f"{pcs}_tip_axis"])
        paired[mode] = {"all": summarize(distance, angle),
                        "by_group": {g: summarize(distance[groups == g], angle[groups == g])
                                     for g in sorted(set(groups))}}
        arrays[f"mujoco_vs_pcs_{mode}_distance_mm"] = distance
        arrays[f"mujoco_vs_pcs_{mode}_tip_axis_deg"] = angle
    report = {
        "mujoco_version": mujoco.__version__, "pcs_profile_sha256": hashlib.sha256(pcs_bytes).hexdigest(),
        "pcs_profile": profile, "backbone_radius_m": radius, "records": len(ids),
        "protocol": {"timestep_s": timestep, **options},
        "nominal_archive_max_component_delta_mm": float(np.max(np.abs(nominal_xyz - archived))),
        "transfer": "No MuJoCo refit. Full reuses all-data PCS parameters; held_out reuses each PCS fold. "
                    "Native transfer has no twist; torsion transfer adds GJ/L sublink hinges. "
                    "One PCS rotation per profile maps both positions and axes after simulation.",
        "results": scores,
        "mujoco_vs_pcs": paired,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "predictions.npz", record_id=ids, pull_mm=pulls,
                        truth_xyz_mm=truth, truth_tip_axis=truth_axis, **arrays)
    with (args.output / "per_record.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["record_id", "pull_mm", *(f"{name}_{key}" for name in results
                                                   for key in ("converged", "ten_mm", "tip_mm", "tip_axis_deg")),
                         *(f"mujoco_vs_pcs_{mode}_{key}" for mode in paired
                           for key in ("ten_mm", "tip_mm", "tip_axis_deg"))])
        for i, (record, pull, *values) in enumerate(zip(ids, pulls, *per_record.values(), strict=True)):
            deltas = []
            for mode in paired:
                d = arrays[f"mujoco_vs_pcs_{mode}_distance_mm"][i]
                deltas.extend((d.mean(), d[-1], arrays[f"mujoco_vs_pcs_{mode}_tip_axis_deg"][i]))
            writer.writerow([record, pull, *(v for row in values for v in row), *deltas])
    print(json.dumps({k: {"converged": v["converged"], **v["all"]} for k, v in scores.items()}, indent=2))


if __name__ == "__main__":
    main()
