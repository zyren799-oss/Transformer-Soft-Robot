"""Solve PCS poses for the exact commands and splits of a calibrated MuJoCo archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from pcs_solver import R, solve

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
COMMAND_FIELDS = (
    "scan_ids", "split", "anchor_pull_mm", "pull_mm", "angles_deg",
    "h1_scan_idx", "h1_target_idx", "h1_history_idx",
    "common_scan_idx", "common_target_idx", "common_h3_history_idx",
    *(f"{s}_scan_indices" for s in SPLITS),
)


def solve_scan(job):
    scan_id, angles, pulls, rotation, options = job
    frames = []
    for pull in pulls:
        _, pos, axes, tension, residual = solve(float(pull), angles, **options)
        if not np.isfinite(residual) or residual > 1e-8 or not np.isfinite(tension) or tension < 0:
            raise ValueError(f"{scan_id}, effective pull {pull:.6f}: residual={residual}, tension={tension}")
        frames.append((pos @ rotation * 1000, axes @ rotation, tension, residual))
    return tuple(map(np.asarray, zip(*frames, strict=True)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=ROOT / "output/mujoco_calibrated_small200/data/scans.npz")
    cli.add_argument("--profile", type=Path, default=ROOT / "output/pcs_system_0429_parallel/report.json")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    if args.workers < 1 or (args.output.exists() and any(args.output.iterdir())):
        cli.error("Use at least one worker and a new or empty output directory")

    raw_profile = args.profile.read_bytes()
    profile = json.loads(raw_profile)
    family = profile["best_family"]
    setting = profile["families"][family]
    params = setting["parameters"]
    metadata = {
        "profile_sha256": hashlib.sha256(raw_profile).hexdigest(),
        "backbone_gpa": profile["backbone_gpa"],
        "poisson_ratio": profile["poisson_ratio"],
        "backbone_radius_m": R,
        "tendon_ea_n": profile["nominal_tendon_ea_n"] * params["ea_ratio"],
        "system_parameters": params,
        "rotation": setting["rotation"],
    }
    reference = json.loads(args.source.with_name("metadata.json").read_text(encoding="utf-8"))
    for key, value in metadata.items():
        if reference[key] != value:
            raise ValueError(f"Calibration mismatch with source metadata: {key}")
    with np.load(args.source, allow_pickle=False) as archive:
        fields = {k: archive[k] for k in COMMAND_FIELDS}
        calibrated_pull = fields["pull_mm"] * params["pull_scale"] + params["pull_offset_mm"]
        effective = archive["effective_pull_mm"]
        # The reference records the pull after conversion to and from metres.
        np.testing.assert_allclose(effective, calibrated_pull, atol=1e-12, rtol=0)
    n, steps = effective.shape
    pair_split = fields["split"][fields["h1_scan_idx"]]
    pair_counts = {s: int((pair_split == s).sum()) for s in SPLITS}
    scan_counts = {s: int((fields["split"] == s).sum()) for s in SPLITS}
    if (steps != reference["states_per_scan"] or scan_counts != reference["scan_counts"]
            or pair_counts != reference["pair_counts"]):
        raise ValueError("Command archive counts do not match source metadata")

    options = {
        "young_modulus_pa": metadata["backbone_gpa"] * 1e9,
        "poisson_ratio": metadata["poisson_ratio"],
        "tendon_ea_n": metadata["tendon_ea_n"],
    }
    rotation = np.asarray(setting["rotation"])
    jobs = ((scan_id, angles, pulls, rotation, options) for scan_id, angles, pulls in
            zip(fields["scan_ids"], fields["angles_deg"], effective, strict=True))
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for frame in pool.map(solve_scan, jobs):
            frames.append(frame)
            if len(frames) % 25 == 0 or len(frames) == n:
                print(f"{len(frames)}/{n} converged scans", flush=True)
    xyz, axes, tension, residual = (np.stack(values) for values in zip(*frames, strict=True))
    if xyz.shape != (n, steps, 11, 3) or axes.shape != xyz.shape or not np.isfinite(xyz).all():
        raise ValueError("Unexpected PCS pose shape or nonfinite positions")
    np.testing.assert_allclose(xyz[:, :, 0], 0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(axes, axis=-1), 1, atol=1e-9, rtol=0)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "scans.npz", **fields, positions_mm=xyz, disk_axes=axes,
        tip_position_mm=xyz[:, :, -1], tip_axis=axes[:, :, -1],
        tension_n=tension, residual_norm=residual, effective_pull_mm=effective,
    )
    metadata.update(
        simulator="PCS, independent static equilibria",
        command_source=str(args.source.resolve()), profile=str(args.profile.resolve()),
        calibration_family=family, seed=reference["seed"], scan_counts=scan_counts, pair_counts=pair_counts,
        states_per_scan=steps, rejected_source_ids=[], max_residual_norm=float(residual.max()),
        coordinates="Base-relative mm, rotated into 0429 measurement frame",
        note="No physical labels in scans. 0429 used to fit simulator profile.",
    )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
    print(pair_counts)


if __name__ == "__main__":
    main()
