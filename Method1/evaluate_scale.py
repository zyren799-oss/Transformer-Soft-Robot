"""Compare small and expanded Method1 checkpoints on the same simulation targets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "internal"))
from current_layout import NETWORKS, PHYSICS, ROOT, simulation_data
from evaluate_next_shape_0429 import predict_adapter
from train_next_shape import POSITION_SCALE, load_pairs, scores


def metrics(pred, truth):
    result = scores(pred, truth)
    for key, diff in (("all_ten", pred - truth), ("tip", pred[:, -1] - truth[:, -1])):
        result[key]["coordinate_rmse_mm"] = float(np.sqrt(np.mean(diff**2)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory with pcs, six_strain and mujoco data subdirectories")
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=PHYSICS, action="append",
                        help="Evaluate only selected sources; default is all three")
    parser.add_argument("--common-mujoco", action="store_true",
                        help="Score every training source against the same MuJoCo test targets")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")

    report = {}
    test_keys = {}
    sources = dict.fromkeys(args.source or PHYSICS)
    for source in sources:
        x, truth, split, scan, previous, step = load_pairs(
            args.data_root / source / "data/scans.npz", "all", routing_angles=False)
        keep = split == "test"
        if [int(np.sum(split == key)) for key in ("train", "validation", "test")] != [8000, 1000, 1000]:
            raise ValueError(f"Unexpected split counts for {source}")
        sx, sy, ss, si, sp, st = load_pairs(simulation_data(source), "all", routing_angles=False)
        index = {(i, p, t): row for row, (i, p, t) in enumerate(zip(scan, previous, step))}
        small_rows = [index[key] for key in zip(si, sp, st)]
        for expanded, small in ((x, sx), (truth, sy), (split, ss)):
            np.testing.assert_array_equal(expanded[small_rows], small)
        test_keys[source] = np.column_stack((scan[keep], previous[keep], step[keep]))
        if args.common_mujoco:
            mx, my, ms, mi, mp, mt = load_pairs(
                args.data_root / "mujoco/data/scans.npz", "all", routing_angles=False)
            mk = ms == "test"
            np.testing.assert_array_equal(test_keys[source], np.column_stack((mi[mk], mp[mk], mt[mk])))
            features, target = mx[mk], my[mk]
        else:
            features, target = x[keep], truth[keep]
        inputs = torch.from_numpy(features)
        result = {
            "targets": len(target),
            "copy_previous": metrics(features[:, 2:].reshape(-1, 10, 3) * POSITION_SCALE, target),
            "models": {},
        }
        for name, (model, _) in NETWORKS.items():
            result["models"][name] = {}
            for key, base in (("800", ROOT / "Method1"), ("8000", args.checkpoint_root)):
                path = base / name / PHYSICS[source] / f"{model}.pt"
                pred = predict_adapter(path, inputs)
                if pred.shape != target.shape or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid prediction: {path}")
                result["models"][name][key] = metrics(pred, target)
            old, new = (result["models"][name][n]["all_ten"]["mean_mm"] for n in ("800", "8000"))
            print(f"{source} {name}: {old:.3f} -> {new:.3f} mm", flush=True)
        report[source] = result
    reference = test_keys[next(iter(sources))]
    for keys in test_keys.values():
        np.testing.assert_array_equal(keys, reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
