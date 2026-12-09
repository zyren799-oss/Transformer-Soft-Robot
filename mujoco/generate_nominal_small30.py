"""Generate paired nominal Energy Elastic PCS and MuJoCo equilibrium scans."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

from transfer_pcs_0429 import ROOT, mujoco, np, run_equilibrium, transferred_simulator
from generate_report1_mujoco_validation import (
    DISK_MASS_KG, NUM_SEGMENTS, SEGMENT_LENGTH_M, TENDON_DIAMETER_M,
    TENDON_ROUTING_RADIUS_M, TENDON_YOUNG_MODULUS_PA, SUBLINK_LENGTH_M,
)

sys.path.insert(0, str(ROOT / "energy_elastic_pcs"))
from generate_random_offset_scans import solve_scan
from pcs_solver import NOMINAL_E_PA, NOMINAL_NU, R, TENDON_EA

SPLITS = ("train", "validation", "test")
SETTING = {"parameters": {"pull_scale": 1.0, "pull_offset_mm": 0.0, "ea_ratio": 1.0}}
OPTIONS = dict(ramp_time_s=0.6, max_time_s=4.0, stable_time_s=0.1, velocity_tolerance=0.0002)
DT = 0.0005
SIM = None


def init_worker():
    global SIM
    SIM = transferred_simulator(DT, NOMINAL_E_PA, NOMINAL_NU, R, True, disk_gravity_only=True)
    model = SIM.model
    bend = NOMINAL_E_PA * np.pi * R**4 / (4 * SUBLINK_LENGTH_M)
    np.testing.assert_allclose(model.jnt_stiffness.reshape(-1, 3),
                               np.tile([bend, bend, bend / (1 + NOMINAL_NU)], (model.njnt // 3, 1)))
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
    np.testing.assert_allclose(np.sort(model.body_mass[model.body_gravcomp == 0])[-NUM_SEGMENTS:],
                               DISK_MASS_KG, atol=1e-12, rtol=0)


def solve_pair(job):
    sid, angles, pulls = job
    pcs, failure = solve_scan(pulls, angles)
    if failure is not None:
        raise RuntimeError(f"PCS {sid}: {failure}")
    frames = []
    for pull in pulls:
        result, _ = run_equilibrium(SIM, pull, angles, SETTING, TENDON_EA, OPTIONS)
        if not result["converged"]:
            result, _ = run_equilibrium(SIM, pull, angles, SETTING, TENDON_EA,
                                        OPTIONS | {"max_time_s": 12.0})
        if not result["converged"]:
            raise RuntimeError(f"MuJoCo {sid} at {pull:.5f} mm did not settle")
        tensile = TENDON_EA * (result["final_tendon_length_m"] - result["target_tendon_length_m"]
                               ) / result["target_tendon_length_m"]
        np.testing.assert_allclose(result["tendon_force_n"], tensile, atol=1e-4, rtol=0)
        axes = SIM.data.site_xmat[SIM.center_ids].reshape(-1, 3, 3)[:, :, 2] * [-1, -1, 1]
        np.testing.assert_allclose(axes[-1], result["terminal_direction"], atol=1e-9)
        if np.any(SIM.data.efc_type[:SIM.data.nefc] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
            raise RuntimeError(f"MuJoCo {sid} at {pull:.5f} mm hit a joint limit")
        frames.append((result["positions_cm"] * 10, axes, result["tendon_force_n"], result["max_abs_qvel"]))
    return pcs, tuple(map(np.asarray, zip(*frames, strict=True)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--scans", type=int, default=200)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    if args.scans < 10 or args.scans % 10 or args.workers < 1:
        cli.error("Use a positive multiple of ten scans and at least one worker")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a new or empty output directory")
    source = ROOT / "energy_elastic_pcs/random_offset_2000/scans.npz"
    rng = np.random.default_rng(args.seed)
    quotas = dict(zip(SPLITS, (args.scans * 8 // 10, args.scans // 10, args.scans // 10), strict=True))
    with np.load(source, allow_pickle=False) as data:
        idx = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(data["split"] == s), size=quotas[s], replace=False) for s in SPLITS
        ]))
        fields = {k: data[k][idx] for k in ("scan_ids", "split", "angles_deg", "pull_mm")}
        if np.any(fields["pull_mm"][:, -1] <= 30):
            raise ValueError("Expected exactly one command above 30 mm per route")
        fields["pull_mm"] = fields["pull_mm"][:, :6].copy()
        fields["anchor_pull_mm"] = fields["pull_mm"][:, 0].copy()
        reference_xyz = data["positions_mm"][idx, :6]
    pulls = fields["pull_mm"]
    n, steps = pulls.shape
    if not np.all((pulls > 0) & (pulls <= 30)) or not np.allclose(np.diff(pulls, axis=1), 5):
        raise ValueError("Expected six ascending +5 mm commands within 30 mm")
    scan, target = np.indices((n, steps - 1)).reshape(2, -1)
    target += 1
    common = target >= 3
    fields.update(h1_scan_idx=scan, h1_target_idx=target, h1_history_idx=target - 1,
                  common_scan_idx=scan[common], common_target_idx=target[common],
                  common_h3_history_idx=target[common, None] - [3, 2, 1],
                  **{f"{s}_scan_indices": np.flatnonzero(fields["split"] == s) for s in SPLITS})
    jobs = zip(fields["scan_ids"], fields["angles_deg"], pulls, strict=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for pair in pool.map(solve_pair, jobs):
            results.append(pair)
            if len(results) % 10 == 0 or len(results) == n:
                print(f"{len(results)}/{n} matched scans solved", flush=True)
    metadata = {
        "command_source": str(source), "seed": args.seed, "scan_counts": quotas,
        "pair_counts": {s: count * (steps - 1) for s, count in quotas.items()},
        "states_per_scan": steps, "min_pull_mm": float(pulls.min()), "max_pull_mm": float(pulls.max()),
        "physics": {"backbone_gpa": NOMINAL_E_PA / 1e9, "poisson_ratio": NOMINAL_NU,
                    "backbone_radius_m": R, "num_segments": NUM_SEGMENTS, "segment_length_m": SEGMENT_LENGTH_M,
                    "disk_mass_kg": DISK_MASS_KG, "routing_radius_m": TENDON_ROUTING_RADIUS_M,
                    "tendon_young_modulus_pa": TENDON_YOUNG_MODULUS_PA, "tendon_diameter_m": TENDON_DIAMETER_M,
                    "tendon_ea_n": TENDON_EA, "gravity_m_per_s2": 9.81},
        "calibration": None,
        "coordinates": "Native base-relative mm; +Z downward, no fitted rotation",
    }
    for sim, frames in zip(("pcs", "mujoco"), zip(*results, strict=True), strict=True):
        xyz, axes, tension, diagnostics = map(np.stack, zip(*frames, strict=True))
        if xyz.shape != (n, steps, 11, 3) or not all(np.isfinite(a).all() for a in (xyz, axes, tension, diagnostics)):
            raise ValueError(f"Invalid poses for {sim}")
        np.testing.assert_allclose(np.linalg.norm(axes, axis=-1), 1, atol=1e-9)
        np.testing.assert_allclose(xyz[:, :, 0], 0, atol=1e-9)
        info = metadata | {"simulator": sim}
        if sim == "pcs":
            np.testing.assert_allclose(xyz, reference_xyz, atol=1e-5, rtol=0)
            info["implementation"] = "Python equivalent of original MATLAB Energy Elastic"
            diagnostic_key = "residual_norm"
        else:
            info["implementation"] = f"MuJoCo {mujoco.__version__}, torsional joints, EA/target_length"
            info["protocol"] = {"timestep_s": DT, **OPTIONS, "retry_max_time_s": 12.0}
            diagnostic_key = "max_abs_qvel_rad_s"
        out = args.output / sim / "data"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "scans.npz", **fields, positions_mm=xyz, disk_axes=axes,
                            tip_position_mm=xyz[:, :, -1], tip_axis=axes[:, :, -1], tension_n=tension,
                            **{diagnostic_key: diagnostics})
        (out / "metadata.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
