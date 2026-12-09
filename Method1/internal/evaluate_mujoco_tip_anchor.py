"""Compare frozen predictions before and after observing the MuJoCo target tip."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from current_layout import PHYSICS, simulation_data
from evaluate_matched_mujoco_transfer import MODELS, SOURCES
from evaluate_next_shape_0429 import ROOT, load_model
from tip_anchor import anchor_tip
from train_next_shape import POSITION_SCALE, load_pairs, scores


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, help="Optional legacy combined data/checkpoint layout")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a new or empty output directory")

    torch.set_num_threads(4)
    root = args.root
    x, truth, split, ids, previous, target = load_pairs(
        root / "mujoco/data/scans.npz" if root else simulation_data("mujoco"),
        "all", routing_angles=False)
    keep = split == "test"
    x, truth = x[keep], truth[keep]
    history = x[:, 2:].reshape(-1, 10, 3) * POSITION_SCALE
    evaluation = root if root else ROOT / "Method1/evaluation"
    source = evaluation / "eval_mujoco_frozen/predictions.npz"
    arrays = {"scan_id": ids[keep], "previous_step": previous[keep], "target_step": target[keep],
              "truth_mm": truth, "previous_xyz_mm": history, "pulls_mm": x[:, :2] * 40}
    with np.load(source, allow_pickle=False) as saved:
        for field, values in arrays.items():
            np.testing.assert_array_equal(saved[field], values)
        predictions = {f"{s}_{m}": saved[f"{s}_{m}"] for s in SOURCES for m in MODELS}
    for s in SOURCES:
        path = (root / s / "mlp_five/mlp.pt" if root else
                ROOT / "Method1/mlp_5layer_128_64_128_32_16" / PHYSICS[s] / "mlp.pt")
        model = load_model(path)
        predictions[f"{s}_mlp"] = model(torch.from_numpy(x)).numpy() * POSITION_SCALE

    report = {"pairs": len(truth), "scans": len(np.unique(ids[keep])),
              "source_predictions": str(source.resolve()),
              "correction": "Observed target tip XYZ; disk i receives (i/10)^2 times the tip offset",
              "primary_metric": "Mean 3D distance on the nine non-tip moving disks",
              "models": {}}
    for name, pred in {"copy_previous": history, **predictions}.items():
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid prediction: {name}")
        anchored = anchor_tip(pred, truth[:, -1])
        np.testing.assert_array_equal(anchored[:, -1], truth[:, -1])
        before, after = scores(pred, truth), scores(anchored, truth)
        change = after["middle_nine"]["mean_mm"] - before["middle_nine"]["mean_mm"]
        report["models"][name] = {"before": before, "after": after, "nine_disk_change_mm": change}
        arrays[name], arrays[f"{name}_tip_anchored"] = pred, anchored
        print(f"{name}: {before['middle_nine']['mean_mm']:.3f} -> "
              f"{after['middle_nine']['mean_mm']:.3f} mm ({change:+.3f})")
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
