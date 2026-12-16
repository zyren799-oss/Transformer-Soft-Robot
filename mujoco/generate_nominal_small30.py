"""Generate paired nominal Energy Elastic PCS and MuJoCo equilibrium scans."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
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
LOCAL = threading.local()


def init_worker():
    LOCAL.sim = transferred_simulator(DT, NOMINAL_E_PA, NOMINAL_NU, R, True, disk_gravity_only=True)
    model = LOCAL.sim.model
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
    return pcs, solve_mujoco(job)


def solve_mujoco(job):
    sid, angles, pulls = job
    sim = LOCAL.sim
    frames = []
    for pull in pulls:
        result, _ = run_equilibrium(sim, pull, angles, SETTING, TENDON_EA, OPTIONS)
        if not result["converged"]:
            result, _ = run_equilibrium(sim, pull, angles, SETTING, TENDON_EA,
                                        OPTIONS | {"max_time_s": 12.0})
        if not result["converged"]:
            raise RuntimeError(f"MuJoCo {sid} at {pull:.5f} mm did not settle")
        tensile = TENDON_EA * (result["final_tendon_length_m"] - result["target_tendon_length_m"]
                               ) / result["target_tendon_length_m"]
        np.testing.assert_allclose(result["tendon_force_n"], tensile, atol=1e-4, rtol=0)
        axes = sim.data.site_xmat[sim.center_ids].reshape(-1, 3, 3)[:, :, 2] * [-1, -1, 1]
        np.testing.assert_allclose(axes[-1], result["terminal_direction"], atol=1e-9)
        if np.any(sim.data.efc_type[:sim.data.nefc] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
            raise RuntimeError(f"MuJoCo {sid} at {pull:.5f} mm hit a joint limit")
        frames.append((result["positions_cm"] * 10, axes, result["tendon_force_n"], result["max_abs_qvel"]))
    return tuple(map(np.asarray, zip(*frames, strict=True)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--scans", type=int, default=200)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--workers", type=int, default=8)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--reuse-small", action="store_true",
                      help="Reuse the original matched poses and PCS source pool for all 2000 routes")
    mode.add_argument("--sample-commands", action="store_true",
                      help="Generate new matched commands without the archived PCS source pool")
    args = cli.parse_args()
    if args.scans < 10 or args.scans % 10 or args.workers < 1:
        cli.error("Use a positive multiple of ten scans and at least one worker")
    if args.reuse_small and args.scans != 2000:
        cli.error("--reuse-small is for the full 2000-route benchmark")
    if args.reuse_small:
        small_info = json.loads(
            (ROOT / "simulation_datasets/mujoco/metadata.json").read_text(encoding="utf-8"))
        if not small_info["implementation"].startswith(f"MuJoCo {mujoco.__version__},"):
            cli.error(f"--reuse-small requires {small_info['implementation'].split(',')[0]}")
    if args.output.exists() and any(args.output.iterdir()) and not (
            args.reuse_small and not (args.output / "mujoco/data/scans.npz").exists()):
        cli.error("Use a new or empty output directory")
    source = ROOT / "energy_elastic_pcs/random_offset_2000/scans.npz"
    rng = np.random.default_rng(args.seed)
    quotas = dict(zip(SPLITS, (args.scans * 8 // 10, args.scans // 10, args.scans // 10), strict=True))
    if args.sample_commands:
        source = "Seeded uniform routing angles and uniform pull offsets in (0, 5) mm"
        split = np.repeat(SPLITS, list(quotas.values()))
        rng.shuffle(split)
        offsets = rng.uniform(np.finfo(float).eps, 5, size=args.scans)
        fields = {"scan_ids": np.array([f"scan_{i:04d}" for i in range(1, args.scans + 1)]),
                  "split": split, "angles_deg": rng.uniform(-180, 180, size=(args.scans, 10)),
                  "pull_mm": offsets[:, None] + 5 * np.arange(6)}
        pcs_pool = None
    else:
        with np.load(source, allow_pickle=False) as data:
            idx = np.sort(np.concatenate([
                rng.choice(np.flatnonzero(data["split"] == s), size=quotas[s], replace=False) for s in SPLITS
            ]))
            fields = {k: data[k][idx] for k in ("scan_ids", "split", "angles_deg", "pull_mm")}
            if np.any(fields["pull_mm"][:, -1] <= 30):
                raise ValueError("Expected exactly one command above 30 mm per route")
            fields["pull_mm"] = fields["pull_mm"][:, :6].copy()
            pcs_pool = tuple(data[k][idx, :6] for k in ("positions_mm", "disk_axes",
                                                        "tension_n", "residual_norm"))
    fields["anchor_pull_mm"] = fields["pull_mm"][:, 0].copy()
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
    jobs = list(zip(fields["scan_ids"], fields["angles_deg"], pulls, strict=True))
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
    def save(sim, poses):
        xyz, axes, tension, diagnostics = poses
        if xyz.shape != (n, steps, 11, 3) or not all(np.isfinite(a).all() for a in (xyz, axes, tension, diagnostics)):
            raise ValueError(f"Invalid poses for {sim}")
        np.testing.assert_allclose(np.linalg.norm(axes, axis=-1), 1, atol=1e-9)
        np.testing.assert_allclose(xyz[:, :, 0], 0, atol=1e-9)
        info = metadata | {"simulator": sim}
        if sim == "pcs":
            if pcs_pool is not None:
                np.testing.assert_allclose(xyz, pcs_pool[0], atol=1e-5, rtol=0)
            info["implementation"] = "Python equivalent of original MATLAB Energy Elastic"
            diagnostic_key = "residual_norm"
        else:
            info["implementation"] = f"MuJoCo {mujoco.__version__}, torsional joints, EA/target_length"
            info["protocol"] = {"timestep_s": DT, **OPTIONS, "retry_max_time_s": 12.0}
            info["reused_small_routes"] = 200 if args.reuse_small else 0
            diagnostic_key = "max_abs_qvel_rad_s"
        out = args.output / sim / "data"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "scans.npz", **fields, positions_mm=xyz, disk_axes=axes,
                            tip_position_mm=xyz[:, :, -1], tip_axis=axes[:, :, -1], tension_n=tension,
                            **{diagnostic_key: diagnostics})
        (out / "metadata.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.reuse_small:
        with np.load(ROOT / "simulation_datasets/mujoco/scans.npz", allow_pickle=False) as small:
            index = {sid: i for i, sid in enumerate(fields["scan_ids"])}
            keep = [index[sid] for sid in small["scan_ids"]]
            for key in ("scan_ids", "split", "angles_deg", "pull_mm"):
                np.testing.assert_array_equal(fields[key][keep], small[key])
            cached = zip(*(small[k] for k in ("positions_mm", "disk_axes", "tension_n",
                                               "max_abs_qvel_rad_s")), strict=True)
            frames = dict(zip(keep, cached, strict=True))
        pending = [i for i in range(n) if i not in frames]
        cache = args.output / "mujoco_progress"
        cache.mkdir(parents=True, exist_ok=True)
        save("pcs", pcs_pool)
        print(f"PCS ready; reused {len(frames)} MuJoCo routes", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
            for start in range(0, len(pending), 20):
                rows = pending[start:start + 20]
                path = cache / f"batch_{start:04d}.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as batch:
                        np.testing.assert_array_equal(batch["scan_id"], fields["scan_ids"][rows])
                        np.testing.assert_array_equal(batch["angles"], fields["angles_deg"][rows])
                        np.testing.assert_array_equal(batch["pulls"], pulls[rows])
                        data = list(zip(*(batch[f"a{i}"] for i in range(4)), strict=True))
                else:
                    data = list(pool.map(solve_mujoco, (jobs[i] for i in rows)))
                    scratch = path.with_suffix(".tmp.npz")
                    np.savez_compressed(scratch, scan_id=fields["scan_ids"][rows],
                                        angles=fields["angles_deg"][rows], pulls=pulls[rows],
                                        **{f"a{i}": v for i, v in enumerate(zip(*data, strict=True))})
                    scratch.replace(path)
                frames.update(zip(rows, data, strict=True))
                print(f"{len(frames)}/{n} MuJoCo scans ready", flush=True)
        save("mujoco", tuple(map(np.stack, zip(*(frames[i] for i in range(n)), strict=True))))
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
            for pair in pool.map(solve_pair, jobs):
                results.append(pair)
                if len(results) % 10 == 0 or len(results) == n:
                    print(f"{len(results)}/{n} matched scans solved", flush=True)
        for sim, frames in zip(("pcs", "mujoco"), zip(*results, strict=True), strict=True):
            save(sim, tuple(map(np.stack, zip(*frames, strict=True))))


if __name__ == "__main__":
    main()
