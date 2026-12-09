"""Evaluate frozen angle-free PCS and MuJoCo checkpoints on the same MuJoCo pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from current_layout import ROOT, PHYSICS, simulation_data
from evaluate_next_shape_0429 import predict_adapter
from train_next_shape import POSITION_SCALE, load_pairs, scores

SOURCES = ("pcs", "six_strain", "mujoco")
MODELS = ("timer", "itransformer")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, help="Optional legacy combined data/checkpoint layout")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a new or empty output directory")

    datasets = {s: args.root / s / "data/scans.npz" if args.root else simulation_data(s)
                for s in SOURCES}
    matched_fields = ("scan_ids", "split", "angles_deg", "pull_mm",
                      "h1_scan_idx", "h1_history_idx", "h1_target_idx")
    with np.load(datasets["mujoco"], allow_pickle=False) as reference:
        for source in SOURCES[:-1]:
            with np.load(datasets[source], allow_pickle=False) as other:
                for key in matched_fields:
                    np.testing.assert_array_equal(other[key], reference[key])
    x, truth, split, scan, previous, target = load_pairs(datasets["mujoco"], "all", routing_angles=False)
    keep = split == "test"
    x, truth = x[keep], truth[keep]
    if x.shape[1] != 32 or not len(x):
        raise ValueError("Expected nonempty 32-feature test inputs")
    previous_xyz = x[:, 2:].reshape(-1, 10, 3) * POSITION_SCALE
    report = {
        "protocol": "Frozen one-step prediction; previous and target poses from held-out MuJoCo scans",
        "dataset": str(datasets["mujoco"].resolve()),
        "pairs": len(x), "scans": len(np.unique(scan[keep])), "input_features": 32,
        "copy_previous": scores(previous_xyz, truth), "models": {},
    }
    arrays = {"scan_id": scan[keep], "previous_step": previous[keep], "target_step": target[keep],
              "pulls_mm": x[:, :2] * 40, "previous_xyz_mm": previous_xyz, "truth_mm": truth}
    inputs = torch.from_numpy(x)
    for source in SOURCES:
        for model in MODELS:
            name = f"{source}_{model}"
            directory = (args.root / source / model if args.root
                         else ROOT / "Method1" / model / PHYSICS[source])
            path = directory / f"{model}.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["model"] != model or saved.get("routing_angles") is not False:
                raise ValueError(f"Unexpected angle-free checkpoint: {path}")
            pred = predict_adapter(path, inputs)
            if pred.shape != truth.shape or not np.isfinite(pred).all():
                raise ValueError(f"Invalid model predictions: {path}")
            test = scores(pred, truth)
            saved_test = json.loads((directory / "report.json").read_text(encoding="utf-8"))["models"][model]["test"]
            if source == "mujoco":
                for key in test:
                    np.testing.assert_allclose(test[key]["mean_mm"], saved_test[key]["mean_mm"], atol=1e-5)
            report["models"][name] = {"checkpoint": str(path.resolve()),
                                      "mujoco_test": test, "own_simulator_test": saved_test}
            arrays[name] = pred
            print(name, {key: round(value["mean_mm"], 3) for key, value in test.items()}, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
