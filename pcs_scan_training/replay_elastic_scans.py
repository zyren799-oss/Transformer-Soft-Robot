"""Replay matched random-offset commands with the original elastic energy profile."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from generate_calibrated_scans import COMMAND_FIELDS, ROOT, SPLITS
from generate_random_offset_scans import REFERENCE, reference_check, solve_scan
from pcs_solver import NOMINAL_E_PA, NOMINAL_NU, R, TENDON_EA

RANDOM_SOURCE = ROOT / "pcs_scan_training/random_offset_2000/scans.npz"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=RANDOM_SOURCE)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a new or empty output directory")

    package = ROOT / "chain_rule_elastic_energy_extended"
    archive = ROOT / "1003_model_release/matlab_physics"
    hashes = {}
    for name in ("solve_tendon_pose_energy.m", "residualsN_full_tendon_energy.m",
                 "oneSegmentPose_withJacob.m", "strainspaceToNodes.m"):
        content = (package / name).read_bytes()
        if content != (archive / name).read_bytes():
            raise ValueError(f"{name} differs from the archived MATLAB model")
        hashes[name] = hashlib.sha256(content).hexdigest()
    matlab = loadmat(REFERENCE)
    check = reference_check(matlab)
    with np.load(args.source, allow_pickle=False) as source:
        fields = {key: source[key] for key in COMMAND_FIELDS}
    pulls, angles = fields["pull_mm"], fields["angles_deg"]
    if (pulls.ndim != 2 or pulls.shape[1] != 7 or np.any((pulls <= 0) | (pulls >= 35))
            or not np.allclose(np.diff(pulls, axis=1), 5) or angles.shape != (len(pulls), 10)):
        raise ValueError("Expected seven-state random-offset commands")

    with np.load(RANDOM_SOURCE, allow_pickle=False) as nominal:
        lookup = {sid: i for i, sid in enumerate(nominal["scan_ids"])}
        idx = [lookup[sid] for sid in fields["scan_ids"]]
        for key in ("split", "pull_mm", "angles_deg", "anchor_pull_mm"):
            np.testing.assert_array_equal(fields[key], nominal[key][idx])
        previous_xyz = nominal["positions_mm"][idx]

    frames = []
    for sid, p, a in zip(fields["scan_ids"], pulls, angles, strict=True):
        frame, failure = solve_scan(p, a)
        if failure is not None:
            raise ValueError(f"Failed energy equilibrium: {sid}, {failure}")
        frames.append(frame)
    xyz, axes, tension, residual = map(np.stack, zip(*frames, strict=True))
    np.testing.assert_allclose(xyz[:, :, 0], 0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(xyz, previous_xyz, atol=1e-5, rtol=0)
    split = fields["split"][fields["h1_scan_idx"]]
    counts = {s: int((split == s).sum()) for s in SPLITS}
    metadata = {
        "simulator": "Python equivalent of chain_rule_elastic_energy_extended; no native MATLAB run",
        "command_source": str(args.source.resolve()),
        "matlab_core_sha256": hashes,
        "archived_matlab_cross_check": {"cases": int(matlab["pulls_m"].size), **check},
        "backbone_gpa": NOMINAL_E_PA / 1e9, "poisson_ratio": NOMINAL_NU,
        "backbone_radius_m": R, "tendon_ea_n": TENDON_EA,
        "coordinates": "Native base-relative mm; no rotation or pull correction fit on 0429",
        "pair_counts": counts, "scan_count": len(frames), "state_count": int(pulls.size),
        "max_residual_norm": float(residual.max()),
        "max_disk_delta_vs_existing_random_offset_mm": float(np.linalg.norm(xyz - previous_xyz, axis=-1).max()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "scans.npz", **fields, positions_mm=xyz, disk_axes=axes,
                        tip_position_mm=xyz[:, :, -1], tip_axis=axes[:, :, -1],
                        tension_n=tension, residual_norm=residual, effective_pull_mm=pulls)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
