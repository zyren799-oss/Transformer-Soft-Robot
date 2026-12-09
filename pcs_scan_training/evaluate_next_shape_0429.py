"""Compare frozen PCS next-shape checkpoints on measured 0429 pairs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from evaluate_0429 import ROOT, RELEASE, pair_targets
from pcs_backbones import SpatialBackbone
from train_next_shape import NextShape, POSITION_SCALE, scores

CHECKPOINTS = {
    "large_itransformer": "pcs_itransformer_15k_matched42/itransformer/itransformer.pt",
    "large_mlp_five": "pcs_itransformer_15k_matched42/mlp_five/mlp.pt",
}
LARGE_MATCHED_CHECKPOINTS = {
    "itransformer_tuned": "pcs_tuned_adapters_15k_seed42/itransformer/itransformer.pt",
    "timer_tuned": "pcs_tuned_adapters_15k_seed42/timer/timer.pt",
    "mlp_two": "pcs_itransformer_15k_matched42/mlp_two/mlp.pt",
    "mlp_five": "pcs_itransformer_15k_matched42/mlp_five/mlp.pt",
}


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["prediction"] != "direct_xyz" or not saved["history"]
            or saved["history_shape"] != "all"):
        raise ValueError(f"Unexpected input/output contract: {path}")
    if saved["model"] in ("itransformer", "timer"):
        cfg = saved["spatial_adapter"]
        model = SpatialBackbone(saved["model"], width=cfg["width"], layers=cfg["layers"],
                                dropout=cfg["dropout"], heads=cfg["heads"],
                                ff_mult=cfg.get("ff_mult", 2), routing_angles=saved.get("routing_angles", True))
    elif saved["model"] == "mlp":
        model = NextShape("mlp", saved["transformer_size"], history_shape="all",
                          mlp_width=saved.get("mlp_width", 144),
                          mlp_hidden_sizes=saved.get("mlp_hidden_sizes"), routing_angles=saved.get("routing_angles", True))
    else:
        raise ValueError(f"Unexpected model: {path}")
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def anchor_tip(prediction, observed_tip):
    weights = (np.arange(1, 11, dtype=prediction.dtype) / 10) ** 2
    delta = observed_tip - prediction[:, -1]
    adjusted = prediction + weights[None, :, None] * delta[:, None, :]
    adjusted[:, -1] = observed_tip
    return adjusted


def predict_adapter(path, inputs):
    # The two upstream checkouts use the same top-level package names.
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--predict-checkpoint", str(path)],
        input=json.dumps(inputs.tolist()), text=True, stdout=subprocess.PIPE, check=True,
    )
    return np.asarray(json.loads(result.stdout), dtype=np.float32)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--predict-checkpoint", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--large-matched", action="store_true",
                     help="Evaluate the two tuned adapters and two MLPs trained on large PCS")
    cli.add_argument("--tip-anchor", action="store_true",
                     help="Also score quadratic endpoint anchoring using the measured target tip XYZ")
    cli.add_argument("--max-target-pull-mm", type=float)
    cli.add_argument("--extra-mlp", nargs=2, action="append", default=[], metavar=("NAME", "CHECKPOINT"),
                     help="Add a frozen MLP checkpoint to the comparison")
    cli.add_argument("--checkpoint", nargs=2, action="append", metavar=("NAME", "CHECKPOINT"),
                     help="Evaluate only these explicit checkpoints instead of the historical defaults")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.predict_checkpoint is not None:
        model = load_model(args.predict_checkpoint)
        inputs = torch.tensor(json.load(sys.stdin), dtype=torch.float32)
        json.dump((model(inputs).numpy() * POSITION_SCALE).tolist(), sys.stdout, allow_nan=False)
        return
    if args.output is None:
        cli.error("--output is required")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a fresh output directory")
    sys.path.insert(0, str(RELEASE / "python"))
    from evaluate_large_transformer_real_datasets import load_0429

    physical = RELEASE / "data/physical"
    data = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    ids = np.asarray(data["record_ids"])
    groups = np.asarray([record.split("/")[0] for record in ids])
    angles, pulls = data["angles"], data["pulls"].ravel() * 1000
    measured = data["truth"] * 10
    targets, windows = pair_targets(groups, angles, pulls, history=1)
    if args.max_target_pull_mm is not None:
        keep = pulls[targets] <= args.max_target_pull_mm + 1e-6
        targets, windows = targets[keep], windows[keep]
    if not len(targets) or measured.shape != (len(ids), 10, 3) or not np.isfinite(measured).all():
        raise ValueError("Expected usable pairs and finite coordinates for ten disks")
    previous = windows[:, 0]
    radians = np.deg2rad(angles[targets])
    x = np.column_stack((np.sin(radians), np.cos(radians), pulls[previous] / 40,
                         pulls[targets] / 40, measured[previous].reshape(-1, 30) / POSITION_SCALE))
    inputs = torch.from_numpy(x.astype(np.float32))
    truth = measured[targets]
    target_groups = groups[targets]
    report = {
        "protocol": "Frozen simulation checkpoints; same-group nominal +5 mm measured pairs",
        "history_slots": 1,
        "records": len(ids),
        "pairs": len(targets),
        "pairs_by_group": {g: int((target_groups == g).sum()) for g in np.unique(target_groups)},
        "target_nominal_pulls_mm": np.unique(np.round(pulls[targets], 4)).tolist(),
        "models": {},
    }
    predictions = {"copy_previous": measured[previous]}
    if args.checkpoint and args.large_matched:
        cli.error("--checkpoint cannot be combined with --large-matched")
    defaults = {} if args.checkpoint else LARGE_MATCHED_CHECKPOINTS if args.large_matched else CHECKPOINTS
    checkpoints = {name: ROOT / "output" / path for name, path in defaults.items()}
    for name, path in [*(args.checkpoint or []), *args.extra_mlp]:
        if name in checkpoints or name in predictions or name.endswith("_tip_anchored") or name in {
            "previous_id", "target_id", "previous_pull_mm", "target_pull_mm", "truth_mm",
        }:
            cli.error(f"Duplicate or reserved model name: {name}")
        checkpoints[name] = Path(path).resolve()
    extra_names = {name for name, _ in args.extra_mlp}
    for name, checkpoint in checkpoints.items():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model_inputs = inputs if saved.get("routing_angles", True) else inputs[:, 20:].contiguous()
        if name in extra_names or checkpoint.name == "mlp.pt":
            predictions[name] = load_model(checkpoint)(model_inputs).numpy() * POSITION_SCALE
        else:
            predictions[name] = predict_adapter(checkpoint, model_inputs)

    def evaluate(pred):
        return {
            "test": scores(pred, truth),
            "by_group": {g: scores(pred[target_groups == g], truth[target_groups == g])
                         for g in np.unique(target_groups)},
        }

    for name, pred in predictions.items():
        path = checkpoints.get(name)
        report["models"][name] = {"checkpoint": defaults.get(name, str(path)) if path else None,
                                  **evaluate(pred)}
    if args.tip_anchor:
        observed_tip = measured[targets, -1]
        report["tip_anchor"] = {
            "observation": "Current measured Disk11 XYZ only; no axis or interior labels",
            "weights": "(disk_index / 10)^2, disk_index=1..10 for Disk2..Disk11",
            "tip_scoring": "Anchored tip is an observation, not a prediction",
            "models": {},
        }
        for name, pred in list(predictions.items()):
            anchored = anchor_tip(pred, observed_tip)
            predictions[f"{name}_tip_anchored"] = anchored
            report["tip_anchor"]["models"][name] = evaluate(anchored)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "predictions.npz", previous_id=ids[previous], target_id=ids[targets],
                        previous_pull_mm=pulls[previous], target_pull_mm=pulls[targets],
                        truth_mm=truth, **predictions)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    print(f"{len(targets)} pairs from {len(report['pairs_by_group'])} groups")
    for name, result in report["models"].items():
        print(name, {key: round(value["mean_mm"], 3) for key, value in result["test"].items()})
    if args.tip_anchor:
        for name, result in report["tip_anchor"]["models"].items():
            print(name, "tip_anchored",
                  {key: round(value["mean_mm"], 3) for key, value in result["test"].items()})


if __name__ == "__main__":
    main()
