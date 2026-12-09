"""Fit shared PCS system corrections and score unseen 0429 routing groups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from audit_elastic_0429 import ROOT, metrics, rotate
from calibrate_backbone_0429 import load_audit_records
from pcs_solver import E, NU, TENDON_EA, solve


# Search limits for rig corrections, not measurements or material tolerances.
BOUNDS = {"ea_ratio": (0.5, 1.5), "pull_scale": (0.8, 1.2), "pull_offset_mm": (-4.0, 4.0)}
DEFAULTS = {"ea_ratio": 1.0, "pull_scale": 1.0, "pull_offset_mm": 0.0}
FAMILIES = {
    "frame": ((), True),
    "tendon": (("ea_ratio",), False),
    "pull": (("pull_scale", "pull_offset_mm"), False),
    "pull_frame": (("pull_scale", "pull_offset_mm"), True),
    "tendon_pull": (tuple(BOUNDS), False),
    "tendon_pull_frame": (tuple(BOUNDS), True),
}


def predict(pulls, angles, params):
    effective = pulls * params["pull_scale"] + params["pull_offset_mm"]
    shapes = []
    for pull, theta in zip(effective, angles, strict=True):
        _, p, _, tension, residual = solve(pull, theta, tendon_ea_n=TENDON_EA * params["ea_ratio"])
        if not np.isfinite(p).all() or not np.isfinite(tension + residual) or tension < -1e-8 or residual > 1e-8:
            raise ValueError(f"Invalid equilibrium at effective pull {pull:.3f} mm")
        shapes.append(p * 1000)
    return np.asarray(shapes)


def fit(family, pulls, angles, truth):
    keys, align = FAMILIES[family]

    def calculate(values):
        params = DEFAULTS | dict(zip(keys, map(float, values), strict=True))
        p = predict(pulls, angles, params)
        rotation = rotate(p, truth) if align else np.eye(3)
        return params, p @ rotation, rotation

    def residual(values):
        error = (calculate(values)[1] - truth)[:, 1:]
        # Least-squares transform of mean per-disk Euclidean error (smoothed below 0.1 mm).
        return (error / (np.sqrt(np.sum(error**2, axis=-1) + 0.01) + 0.1)[..., None]**0.5).ravel()

    if not keys:
        return calculate([])
    bounds = np.asarray([BOUNDS[key] for key in keys]).T
    start = np.asarray([DEFAULTS[key] for key in keys])
    starts = [start, start + 0.45 * (bounds[0] - start), start + 0.45 * (bounds[1] - start)]
    results = [least_squares(residual, x, bounds=bounds, diff_step=1e-4, max_nfev=35,
                             x_scale=bounds[1] - bounds[0], ftol=1e-6) for x in starts]
    best = min(results, key=lambda result: result.cost)
    return calculate(best.x)


def fit_fold(job):
    family, group, groups, pulls, angles, truth = job
    test = groups == group
    params, fitted, rotation = fit(family, pulls[~test], angles[~test], truth[~test])
    return params, fitted if group is None else predict(pulls[test], angles[test], params) @ rotation, rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.output
    if out.exists() and any(out.iterdir()):
        parser.error("Use a fresh output directory")
    source, ids, groups, pulls, angles, truth, _ = load_audit_records()
    baseline = predict(pulls, angles, DEFAULTS)
    folds, results, arrays = {}, {}, {}
    routing_groups = sorted(set(groups))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {(family, group): pool.submit(fit_fold, (family, group, groups, pulls, angles, truth))
                for family in FAMILIES for group in [*routing_groups, None]}
        for family in FAMILIES:
            held_out = np.empty_like(truth)
            folds[family] = {}
            for group in routing_groups:
                test = groups == group
                params, predicted, rotation = jobs[family, group].result()
                held_out[test] = predicted
                folds[family][group] = {"parameters": params, "rotation": rotation.tolist(),
                                        "baseline": metrics(baseline[test], truth[test]),
                                        "held_out": metrics(predicted, truth[test])}
            params, full_fit, rotation = jobs[family, None].result()
            results[family] = {"held_out": metrics(held_out, truth), "all_data": metrics(full_fit, truth),
                               "parameters": params, "rotation": rotation.tolist()}
            arrays[f"{family}_held_out_xyz_mm"] = held_out
            arrays[f"{family}_all_data_xyz_mm"] = full_fit
            print(f"{family}: {results[family]['held_out']}", flush=True)
    best = min(results, key=lambda name: results[name]["held_out"]["ten_mm"])
    report = {
        "protocol": "Leave one routing group out. All parameters and optional single base-fixed rotation "
                    "fit only on the other five groups. Family ranking uses the same CV; not an external test.",
        "source": source.relative_to(ROOT).as_posix(), "captures": len(ids),
        "backbone_gpa": E / 1e9, "poisson_ratio": NU, "nominal_tendon_ea_n": TENDON_EA,
        "search_bounds": BOUNDS, "baseline": metrics(baseline, truth), "best_family": best,
        "families": results, "folds": folds,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(out / "predictions.npz", record_id=ids, pull_mm=pulls, truth_xyz_mm=truth,
                        baseline_xyz_mm=baseline, **arrays)


if __name__ == "__main__":
    main()
