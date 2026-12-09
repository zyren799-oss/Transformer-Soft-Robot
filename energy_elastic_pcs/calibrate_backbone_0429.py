"""Compare material-bounded NiTi elastic parameters on the 0429 coordinates."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from audit_elastic_0429 import PHYSICAL, ROOT, metrics
from pcs_solver import E, NOMINAL_E_PA, NOMINAL_NU, NU, R, solve

# A representative austenitic wire envelope, not a specification for this batch.
YOUNG_GPA = tuple(range(75, 81))
POISSON = (0.30, 0.31, 0.32, 0.33)


def load_audit_records():
    source = ROOT / "output/pcs_elastic_0429_raw_audit/per_disk.csv"
    records = {}
    with source.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if float(row["nominal_pull_mm"]) > 0:
                records.setdefault(row["record_id"], []).append(row)
    spec = importlib.util.spec_from_file_location("orientation_0429", PHYSICAL / "0429_orientation_utils.py")
    orientation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orientation)
    groups, pulls, angles, truth, archived = [], [], [], [], []
    for record_id, rows in records.items():
        if [int(row["point"]) for row in rows] != list(range(11)):
            raise ValueError(f"Missing or unordered points for {record_id}")
        group = record_id.split("/", 1)[0]
        groups.append(group)
        pulls.append(float(rows[0]["nominal_pull_mm"]))
        angles.append(orientation.parse_folder_angles_deg(group, negate=True))
        truth.append([[float(row[f"real_{axis}_mm"]) for axis in "xyz"] for row in rows])
        archived.append([[float(row[f"original_{axis}_mm"]) for axis in "xyz"] for row in rows])
    groups, truth, archived = map(np.asarray, (groups, truth, archived))
    if len(groups) != 35 or len(set(groups)) != 6:
        raise ValueError("Expected 35 loaded captures across six routing groups")
    return source, np.asarray(list(records)), groups, np.asarray(pulls), np.asarray(angles), truth, archived


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")

    source, records, groups, pulls, angles, truth, archived = load_audit_records()
    grid = [(gpa, nu) for gpa in YOUNG_GPA for nu in POISSON]
    predictions = {}
    for gpa, nu in grid:
        positions = []
        for record_id, pull, theta in zip(records, pulls, angles):
            _, xyz, _, tension, residual = solve(pull, theta, young_modulus_pa=gpa * 1e9, poisson_ratio=nu)
            if not np.isfinite(xyz).all() or not np.isfinite(residual + tension) or residual > 1e-8 or tension < 0:
                raise ValueError(f"Invalid solve at {gpa} GPa, nu={nu}: {record_id}")
            positions.append(xyz * 1000)
        predictions[gpa, nu] = np.asarray(positions)
    nominal = (NOMINAL_E_PA / 1e9, NOMINAL_NU)
    baseline = predictions[nominal]
    np.testing.assert_allclose(baseline, archived, atol=1e-5, rtol=0)

    scores = {pair: metrics(p, truth) for pair, p in predictions.items()}
    best = min(grid, key=lambda pair: (scores[pair]["ten_mm"], pair != nominal))
    deployed = (E / 1e9, NU)
    default_positions = np.asarray([solve(pull, theta)[1] * 1000
                                    for pull, theta in zip(pulls, angles, strict=True)])
    np.testing.assert_array_equal(default_positions, predictions[deployed])
    held_out = np.empty_like(truth)
    folds = {}
    for group in sorted(set(groups)):
        test = groups == group
        fit = min(grid, key=lambda pair: (metrics(predictions[pair][~test], truth[~test])["ten_mm"],
                                         pair != nominal))
        held_out[test] = predictions[fit][test]
        folds[group] = {"count": int(test.sum()), "fit_gpa": fit[0], "fit_poisson": fit[1],
                        "nominal": metrics(baseline[test], truth[test]),
                        "held_out": metrics(held_out[test], truth[test]),
                        "default": metrics(default_positions[test], truth[test])}

    report = {
        "protocol": "Unrotated, base-fixed 0429 coordinates; nominal pull ladder; fit ten-disk mean Euclidean error",
        "source": source.relative_to(ROOT).as_posix(),
        "capture_count": len(groups),
        "backbone_radius_mm": R * 1000,
        "young_modulus_gpa_grid": YOUNG_GPA,
        "poisson_ratio_grid": POISSON,
        "baseline_gpa": nominal[0],
        "baseline_poisson": nominal[1],
        "default_gpa": deployed[0],
        "default_poisson": deployed[1],
        "best_all_data_gpa": best[0],
        "best_all_data_poisson": best[1],
        "baseline": scores[nominal],
        "default": scores[deployed],
        "best_all_data": scores[best],
        "leave_one_routing_group_out": metrics(held_out, truth),
        "folds": folds,
        "sweep": [{"young_modulus_gpa": gpa, "poisson_ratio": nu, **scores[gpa, nu]} for gpa, nu in grid],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "sweep"}, indent=2))


if __name__ == "__main__":
    main()
