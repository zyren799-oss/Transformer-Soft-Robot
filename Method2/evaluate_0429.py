"""Score one frozen Method2 checkpoint on the matched 0429 targets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from command_shape import POSITION_SCALE, ROOT, append_history, load_checkpoint, xyz_scores
from evaluate_0429 import pair_targets
from tip_anchor import anchor_tip


@torch.inference_mode()
def main(with_history=False):
    parser = argparse.ArgumentParser(description="Score one Method3 checkpoint on 0429." if with_history else __doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tip-anchor", action="store_true",
                        help="Score the nine non-tip disks after observing the measured target tip")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Use a new or empty output directory")
    torch.set_num_threads(4)
    sys.path.insert(0, str(ROOT / "1003_model_release/python"))
    from evaluate_large_transformer_real_datasets import load_0429

    physical = ROOT / "experiment_0429"
    data = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    ids = np.asarray(data["record_ids"])
    groups = np.asarray([record.split("/")[0] for record in ids])
    angles, pulls = data["angles"], data["pulls"].ravel() * 1000
    targets, windows = pair_targets(groups, angles, pulls, history=1)
    keep = pulls[targets] <= 30 + 1e-6
    targets, previous = targets[keep], windows[keep, 0]
    target_groups = groups[targets]
    commands = np.column_stack((pulls[targets], angles[targets])).astype(np.float32)
    if with_history:
        commands = append_history(commands, data["truth"][previous] * 10)
    truth = data["truth"][targets] * 10
    if not len(targets) or truth.shape != (len(targets), 10, 3) or not np.isfinite(truth).all():
        raise ValueError("Expected finite matched target shapes")
    pred = load_checkpoint(args.checkpoint, with_history=with_history)(torch.from_numpy(commands)).numpy() * POSITION_SCALE
    report = {
        "checkpoint": str(args.checkpoint), "targets": len(targets),
        "groups": len(np.unique(target_groups)), "test": xyz_scores(pred, truth),
        "by_group": {g: xyz_scores(pred[target_groups == g], truth[target_groups == g])
                     for g in np.unique(target_groups)},
    }
    predictions = {"prediction_mm": pred}
    if with_history:
        predictions["previous_id"] = ids[previous]
    if args.tip_anchor:
        anchored = anchor_tip(pred, truth[:, -1])
        report["tip_anchor"] = {
            "observation": "Measured target tip XYZ only",
            "before": report["test"]["middle_nine"],
            "after": xyz_scores(anchored, truth)["middle_nine"],
        }
        predictions["prediction_tip_anchored_mm"] = anchored
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "predictions.npz", target_id=ids[targets], truth_mm=truth,
                        target_pull_mm=pulls[targets], angles_deg=angles[targets], **predictions)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    print(f"{len(targets)} matched targets from {report['groups']} groups")


if __name__ == "__main__":
    main()
