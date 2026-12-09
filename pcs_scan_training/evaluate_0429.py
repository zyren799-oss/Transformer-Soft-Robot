"""Evaluate frozen PCS correctors on nominal 5 mm pairs from 0429."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from train_one_history import (DEFAULT_1003, HERE, MODEL_SPECS, RELEASE,
                               ResidualEstimator, load_nominal, make_features,
                               metrics, nominal_shape)

ROOT = HERE.parent
ARCHIVED = RELEASE / "reports/unfiltered_from_filtered_best/physical_state_estimation.npz"


def pair_targets(groups, angles, pulls, history):
    targets, windows = [], []
    for i, (group, pull) in enumerate(zip(groups, pulls, strict=True)):
        window = []
        for offset in range(history, -1, -1):
            matches = np.flatnonzero((groups == group) & np.isclose(pulls, pull - 5 * offset))
            if not len(matches):
                break
            if len(matches) != 1:
                raise ValueError(f"Ambiguous nominal pull in {group}")
            window.append(int(matches[0]))
        if len(window) == history + 1:
            if window[-1] != i or not np.all(angles[window] == angles[i]):
                raise ValueError("Invalid same-configuration window")
            targets.append(i)
            windows.append(window)
    return np.asarray(targets), np.asarray(windows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty")
    torch.set_num_threads(4)
    sys.path.insert(0, str(RELEASE / "python"))
    from evaluate_large_transformer_real_datasets import load_0429

    physical = RELEASE / "data/physical"
    data = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    ids = np.asarray(data["record_ids"])
    groups = np.asarray([record.split("/")[0] for record in ids])
    angles, pulls = data["angles"], data["pulls"].ravel() * 1000
    measured, direction = data["truth"], data["directions"]
    with np.load(ARCHIVED, allow_pickle=False) as archive:
        for key, raw in (("record_ids", ids), ("truth_cm", measured),
                         ("measured_direction", direction), ("angles_deg", angles),
                         ("pulls_m", data["pulls"])):
            if not np.array_equal(archive[key], raw):
                raise ValueError(f"Archive does not match raw captures: {key}")
        old_prior = archive["transformer_prior_cm"][:, :9] * 10
        old_corrected = archive["transformer_estimated_cm"][:, :9] * 10
    measured = measured * 10
    prior = nominal_shape(load_nominal(DEFAULT_1003, "cpu"), torch.from_numpy(pulls[:, None]),
                          torch.from_numpy(angles))

    sources = {
        "v1": ("one_history_v1", "small"),
        "15k_small": ("history_ablation_013_15k", "small"),
        "15k_1003": ("history_ablation_013_15k_1003", "1003"),
        "15k_cnn": ("pcs_15k_cnn_h3", "small"),
    }
    panels = {
        0: [("v1", "current_mlp"), ("15k_small", "h0_mlp"), ("15k_small", "h0_transformer")],
        1: [("v1", mode) for mode in ("current_mlp", "previous_mlp", "previous_transformer")]
           + [(source, mode) for source in ("15k_small", "15k_1003")
              for mode in ("h0_mlp", "h0_transformer", "h1_mlp", "h1_transformer")],
        3: [("v1", "previous_transformer")] +
           [(source, mode) for source in ("15k_small", "15k_1003")
            for mode in ("h3_mlp", "h3_transformer")] + [("15k_cnn", "h3_cnn")],
    }
    report = {"protocol": "Fixed PCS weights, nominal 5 mm pairing by angular group, hidden nine position scoring",
              "archive": str(ARCHIVED),
              "max_archived_prior_coordinate_delta_mm": float(np.max(np.abs(prior.numpy() - old_prior))),
              "panels": {}}
    arrays = {}
    for history, candidates in panels.items():
        target, window = pair_targets(groups, angles, pulls, history)
        truth = measured[target, :9]
        context, obs = make_features(*(torch.from_numpy(x) for x in (
            angles[target], pulls[window], measured[window, -1], direction[window])), prior[target])
        predictions = {"1003_prior": prior[target].numpy(),
                       "1003_archived_prior": old_prior[target],
                       "1003_archived_tip_fit": old_corrected[target]}
        for source, mode in candidates:
            folder, fallback = sources[source]
            checkpoint = ROOT / "output" / folder / f"{mode}.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["mode"] != mode or MODEL_SPECS[mode][1] > history + 1:
                raise ValueError(f"Invalid checkpoint for panel: {checkpoint}")
            model = ResidualEstimator(mode, saved.get("transformer_size", fallback)).eval()
            model.load_state_dict(saved["model_state_dict"])
            predictions[f"{source}_{mode}"] = (prior[target] + model(context, obs).reshape(-1, 9, 3)).numpy()
        panel = f"h{history}"
        arrays.update({f"{panel}_record_ids": ids[target], f"{panel}_window_record_ids": ids[window],
                       f"{panel}_pull_mm": pulls[target], f"{panel}_truth_mm": truth})
        results = {}
        for name, pred in predictions.items():
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite prediction: {name}")
            results[name] = {**metrics(pred, truth), "by_group": {
                group: metrics(pred[groups[target] == group], truth[groups[target] == group])
                for group in np.unique(groups[target])}}
            arrays[f"{panel}_{name}_mm"] = pred
        report["panels"][panel] = {"targets": len(target), "results": results}
        print(panel, len(target), {k: (round(v["mean_mm"], 4), round(v["p90_mm"], 4))
                                   for k, v in results.items()}, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
