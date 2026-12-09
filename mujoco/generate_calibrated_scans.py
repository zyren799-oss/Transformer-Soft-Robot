"""Replay a small stratified subset of PCS commands in calibrated MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from transfer_pcs_0429 import ROOT, RELEASE, load_setting, mujoco, np, run_equilibrium, transferred_simulator

WORKER = None
SPLITS = ("train", "validation", "test")


def init_worker(profile, setting, radius, timestep, options):
    global WORKER
    sim = transferred_simulator(timestep, profile["backbone_gpa"] * 1e9, profile["poisson_ratio"], radius, True)
    WORKER = sim, setting, profile["nominal_tendon_ea_n"], options, np.asarray(setting["rotation"])


def run_scan(job):
    scan_id, pulls, angles = job
    sim, setting, ea, options, rotation = WORKER
    frames = []
    for pull in pulls:
        result, effective = run_equilibrium(sim, pull, angles, setting, ea, options)
        if not result["converged"]:
            result, effective = run_equilibrium(sim, pull, angles, setting, ea,
                                                options | {"max_time_s": 3 * options["max_time_s"]})
        if not result["converged"]:
            return scan_id, None
        xyz = result["positions_cm"] @ rotation * 10
        axes = sim.data.site_xmat[sim.center_ids].reshape(-1, 3, 3)[:, :, 2] * [-1, -1, 1] @ rotation
        np.testing.assert_allclose(axes[-1], result["terminal_direction"] @ rotation, atol=1e-9)
        frames.append((xyz, axes, result["tendon_force_n"], result["max_abs_qvel"], effective))
    return scan_id, tuple(map(np.asarray, zip(*frames, strict=True)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--source", type=Path, default=ROOT / "energy_elastic_pcs/random_offset_2000/scans.npz")
    cli.add_argument("--profile", type=Path, default=ROOT / "output/pcs_system_0429_parallel/report.json")
    cli.add_argument("--scans", type=int, default=200)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    if args.scans < 10 or args.scans % 10 or args.workers < 1:
        cli.error("Use a positive multiple of ten scans and at least one worker")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a new or empty output directory")
    profile, setting, radius = load_setting(args.profile)
    protocol = json.loads((RELEASE / "reports/mujoco100k_1003/summary.json").read_text(
        encoding="utf-8"))["data_generation"]["protocol"]
    options = {k: protocol[k] for k in ("ramp_time_s", "max_time_s", "stable_time_s", "velocity_tolerance")}
    with np.load(args.source, allow_pickle=False) as source:
        base = {k: source[k] for k in ("scan_ids", "split", "anchor_pull_mm", "pull_mm", "angles_deg")}
    rng = np.random.default_rng(args.seed)
    quotas = dict(zip(SPLITS, (args.scans * 8 // 10, args.scans // 10, args.scans // 10), strict=True))
    orders = {s: rng.permutation(np.flatnonzero(base["split"] == s)) for s in SPLITS}
    if any(len(orders[s]) < quotas[s] for s in SPLITS):
        cli.error("Source does not have enough commands in each split")
    chosen = {s: [] for s in SPLITS}
    frames, rejected = {}, []
    offsets = dict.fromkeys(SPLITS, 0)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(profile, setting, radius, protocol["timestep_s"], options)) as pool:
        while len(frames) < args.scans:
            batch = []
            for s in SPLITS:
                stop = offsets[s] + quotas[s] - len(chosen[s])
                batch.extend(orders[s][offsets[s]:stop])
                offsets[s] = stop
            if not batch:
                raise RuntimeError("Insufficient converged scans")
            jobs = [(int(i), base["pull_mm"][i], base["angles_deg"][i]) for i in batch]
            for idx, result in pool.map(run_scan, jobs):
                if result is None:
                    rejected.append(str(base["scan_ids"][idx]))
                    continue
                chosen[base["split"][idx]].append(idx)
                frames[idx] = result
                if len(frames) % 25 == 0:
                    print(f"{len(frames)}/{args.scans} converged scans", flush=True)
    indices = np.sort([i for values in chosen.values() for i in values])
    fields = {k: v[indices] for k, v in base.items()}
    xyz, axes, force, qvel, effective = (np.stack(v) for v in zip(*(frames[i] for i in indices), strict=True))
    n, steps = fields["pull_mm"].shape
    if (xyz.shape != (n, 7, 11, 3) or not all(np.isfinite(x).all() for x in (xyz, axes, force, qvel, effective))
            or not np.allclose(xyz[:, :, 0], 0) or not np.allclose(np.linalg.norm(axes, axis=-1), 1)
            or not np.allclose(np.diff(fields["pull_mm"], axis=1), 5)
            or np.any(force < 0) or np.any(qvel >= options["velocity_tolerance"])
            or len(np.unique(fields["angles_deg"], axis=0)) != n
            or any((fields["split"] == s).sum() != quotas[s] for s in SPLITS)):
        raise ValueError("Unexpected scan schema, split or physics diagnostics")
    scan, target = np.indices((n, steps - 1)).reshape(2, -1)
    target += 1
    common = target >= 3
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "scans.npz", **fields, positions_mm=xyz, disk_axes=axes, tip_position_mm=xyz[:, :, -1],
        tip_axis=axes[:, :, -1], tension_n=force, max_abs_qvel_rad_s=qvel, effective_pull_mm=effective,
        h1_scan_idx=scan, h1_target_idx=target, h1_history_idx=target - 1,
        common_scan_idx=scan[common], common_target_idx=target[common],
        common_h3_history_idx=target[common, None] - np.array([3, 2, 1]),
        **{f"{s}_scan_indices": np.flatnonzero(fields["split"] == s) for s in SPLITS},
    )
    metadata = {
        "simulator": f"MuJoCo {mujoco.__version__}, calibrated PCS transfer with axial torsion",
        "command_source": str(args.source), "seed": args.seed, "profile": str(args.profile),
        "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        "backbone_gpa": profile["backbone_gpa"], "poisson_ratio": profile["poisson_ratio"],
        "backbone_radius_m": radius, "tendon_ea_n": profile["nominal_tendon_ea_n"] * setting["parameters"]["ea_ratio"],
        "system_parameters": setting["parameters"], "rotation": setting["rotation"],
        "protocol": {"timestep_s": protocol["timestep_s"], **options, "retry_max_time_s": 3 * options["max_time_s"]},
        "scan_counts": quotas, "pair_counts": {s: count * (steps - 1) for s, count in quotas.items()},
        "states_per_scan": steps, "rejected_source_ids": rejected,
        "coordinates": "Base-relative mm, rotated into 0429 measurement frame",
        "note": "Independent static equilibria. No physical labels in scans. 0429 used to fit simulator profile.",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(metadata["pair_counts"])


if __name__ == "__main__":
    main()
