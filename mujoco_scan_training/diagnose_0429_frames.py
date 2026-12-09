"""Evaluate frame hypotheses without changing the reported 0429 predictions."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def fit(p, q, translate):
    a, b = (p.mean(axis=0), q.mean(axis=0)) if translate else (np.zeros(3), np.zeros(3))
    u, _, vt = np.linalg.svd((p - a).T @ (q - b))
    u[:, -1] *= np.linalg.det(u @ vt)
    r = u @ vt
    return r, b - a @ r


def stats(p, q):
    d = np.linalg.norm(p - q, axis=-1)
    return {"ten_mm": float(d.mean()), "tip_mm": float(d[:, -1].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("output/mujoco_0429_physics/predictions.npz"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")
    with np.load(args.input, allow_pickle=False) as data:
        truth = data["truth_xyz_mm"].astype(np.float64)
        groups = np.array([s.split("/")[0] for s in data["record_id"]])
        models = {name: data[f"{name}_xyz_mm"] for name in ("pcs", "mujoco")}
    report = {"captures": len(truth), "groups": len(np.unique(groups)), "models": {}}
    zeros = np.zeros_like(truth[:, :1])
    for name, p in {"measured": truth, **models}.items():
        lengths = np.linalg.norm(np.diff(np.concatenate((zeros, p), axis=1), axis=1), axis=-1)
        report.setdefault("geometry", {})[name] = {
            "first_disk_mean_xyz_mm": p[:, 0].mean(axis=0).tolist(),
            "first_disk_z_range_mm": [float(p[:, 0, 2].min()), float(p[:, 0, 2].max())],
            "tip_z_range_mm": [float(p[:, -1, 2].min()), float(p[:, -1, 2].max())],
            "mean_sum_of_disk_spacings_mm": float(lengths.sum(axis=1).mean()),
        }
    for name, p in models.items():
        result = {"original": stats(p, truth), "flip_z": stats(p * [1, 1, -1], truth),
                  "global_translation": stats(p + (truth - p).mean(axis=(0, 1)), truth)}
        all_candidates = []
        for perm in itertools.permutations(range(3)):
            for sign in itertools.product((-1, 1), repeat=3):
                score = stats(p[..., perm] * sign, truth)
                all_candidates.append({**score, "axes": perm, "signs": sign})
        result["best_of_48_signed_axis_permutations"] = min(all_candidates, key=lambda s: s["ten_mm"])
        for translate in (False, True):
            mode = "rigid" if translate else "rotation_about_base"
            r, t = fit(p.reshape(-1, 3), truth.reshape(-1, 3), translate)
            result[f"global_{mode}_fit"] = {**stats(p @ r + t, truth),
                                           "translation_mm": t.tolist(),
                                           "rotation_deg": float(np.degrees(np.arccos(
                                               np.clip((np.trace(r) - 1) / 2, -1, 1))))}
            held_out = np.empty_like(p)
            for g in np.unique(groups):
                test = groups == g
                r, t = fit(p[~test].reshape(-1, 3), truth[~test].reshape(-1, 3), translate)
                held_out[test] = p[test] @ r + t
            result[f"leave_one_group_out_{mode}"] = stats(held_out, truth)
        aligned, predicted_tip = [], []
        for a, b in zip(p, truth, strict=True):
            r, t = fit(a, b, True)
            aligned.append(a @ r + t)
            r, t = fit(a[:-1], b[:-1], True)
            predicted_tip.append(a[-1] @ r + t)
        result["per_capture_oracle_rigid"] = stats(np.asarray(aligned), truth)
        result["per_capture_fit_interior_only"] = {
            "held_out_tip_mm": float(np.linalg.norm(predicted_tip - truth[:, -1], axis=-1).mean())}
        report["models"][name] = result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
