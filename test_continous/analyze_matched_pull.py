"""Measure same-pull branch differences in the MuJoCo pilot or new hardware data."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AXES = "xyz"


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        yield from csv.DictReader(handle)


def compare(up, down):
    def vec(row, columns):
        v = np.array([float(row[c]) for c in columns.split()])
        if not np.isfinite(v).all():
            raise ValueError("Non-finite coordinates")
        return v

    middle = np.array([
        np.linalg.norm(vec(up, cols) - vec(down, cols))
        for disk in range(2, 11)
        for cols in [" ".join(f"disk{disk}_{a}_mm" for a in AXES)]
    ])
    tip_cols = "tip_x_mm tip_y_mm tip_z_mm"
    axes = [vec(row, "tip_axis_x tip_axis_y tip_axis_z") for row in (up, down)]
    norms = np.linalg.norm(axes, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Missing or zero tip direction")
    cosine = np.dot(*axes) / np.prod(norms)
    return {
        "middle_mean_mm": float(middle.mean()),
        "middle_max_mm": float(middle.max()),
        "tip_distance_mm": float(np.linalg.norm(vec(up, tip_cols) - vec(down, tip_cols))),
        "tip_angle_deg": float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
    }


def summary(results):
    return {
        "count": len(results),
        **{key: {"min": min(values), "mean": float(np.mean(values)), "max": max(values)}
           for key in (results[0] if results else {})
           for values in [[row[key] for row in results]]},
    }


def pilot(root):
    frames = {(r["trajectory_id"], r["frame_index"]): r
              for r in read_rows(root / "trajectories.csv")}
    groups = defaultdict(list)
    for r in read_rows(root / "matched_20mm.csv"):
        for phase in ("arrival", "hold_end"):
            ids = [r[f"{phase}_{direction}_frame"] for direction in ("up", "down")]
            if not any(ids):
                continue
            up, down = (frames[r["trajectory_id"], idx] for idx in ids)
            if any(not np.isclose(float(f["pull_mm"]), 20) for f in (up, down)):
                raise ValueError("Pilot pair is not at 20 mm")
            result = compare(up, down)
            for metric, value in result.items():
                if not np.isclose(value, float(r[f"{phase}_{metric}"]), atol=1e-6):
                    raise ValueError(f"{r['trajectory_id']} {phase} {metric}: archived summary mismatch")
            result["max_joint_speed_rad_s"] = max(float(f["max_abs_qvel_rad_s"]) for f in (up, down))
            groups[r["speed_mm_s"], phase].append(result)
    return {f"{speed}_mm_s/{phase}": summary(values) for (speed, phase), values in groups.items()}


def hardware(path):
    groups = defaultdict(dict)
    for row in read_rows(path):
        direction = row["direction"]
        if direction not in ("up", "down") or row["snapshot"] not in ("arrival", "hold_end"):
            raise ValueError("Expected direction up/down and snapshot arrival/hold_end")
        pull = float(row["pull_mm"])
        if not np.isfinite(pull) or not row["routing"] or not row["cycle_id"]:
            raise ValueError("Expected a finite pull, routing and cycle ID")
        key = row["routing"], pull, row["snapshot"]
        pair = row["cycle_id"], direction
        if pair in groups[key]:
            raise ValueError(f"Duplicate capture: {key} {pair}")
        groups[key][pair] = row
    if not groups:
        raise ValueError("No captures")
    report = {}
    for key, records in sorted(groups.items()):
        cycles = sorted({cycle for cycle, _ in records})
        if len(cycles) < 2 or len(records) != 2 * len(cycles):
            raise ValueError(f"{key}: need at least two complete up/down cycles")
        report["/".join(map(str, key))] = {
            "cycles": len(cycles),
            "between_branches": summary([compare(records[c, "up"], records[c, "down"])
                                         for c in cycles]),
            **{f"repeat_{direction}": summary([
                compare(records[a, direction], records[b, direction])
                for a, b in combinations(cycles, 2)
            ]) for direction in ("up", "down")},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pilot", action="store_true", help="Use the archived MuJoCo trajectories")
    source.add_argument("--hardware-csv", type=Path, help="Analyze a new repeated hardware sweep")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"source": "nominal_mujoco" if args.pilot else str(args.hardware_csv),
              "groups": pilot(HERE) if args.pilot else hardware(args.hardware_csv)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
