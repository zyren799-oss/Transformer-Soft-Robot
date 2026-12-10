"""Score Method1 holdout predictions for the original Energy Elastic split."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "simulation_datasets/energy_elastic_pcs/scans.npz"
BENCHMARK = ROOT / "output/benchmark_1000/energy_elastic_pcs"
PAIR_COUNTS = {"train": 800, "validation": 100, "test": 100}
MODELS = {"timer": ("Timer", "timer"), "itransformer": ("iTransformer", "itransformer"),
          "mlp_5layer_128_64_128_32_16": ("MLP-A", "mlp")}


def metrics(delta):
    return {"mean_mm": float(np.linalg.norm(delta, axis=-1).mean()),
            "coordinate_rmse_mm": float(np.sqrt(np.mean(delta**2)))}


def score(root):
    with np.load(ORIGINAL) as data:
        scan, target, previous = (data[key] for key in ("h1_scan_idx", "h1_target_idx", "h1_history_idx"))
        split = data["split"][scan]
        if {key: int(np.count_nonzero(split == key)) for key in PAIR_COUNTS} != PAIR_COUNTS:
            raise ValueError("Unexpected split sizes")
        keep = split == "test"
        scan, target, previous = scan[keep], target[keep], previous[keep]
        expected = {"scan_id": data["scan_ids"][scan], "target_step": target, "previous_step": previous,
                    "truth_mm": data["positions_mm"][scan, target, 1:].astype(np.float32)}
    results = {}
    for folder, (label, model) in MODELS.items():
        path = root / "checkpoints" / folder
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        settings = {"sample_counts": PAIR_COUNTS, "epochs": 80, "batch_size": 64, "seed": 42,
                    "prediction": "direct_xyz", "input_features": 32, "routing_angles": False}
        if any(report[key] != value for key, value in settings.items()):
            raise ValueError(f"Unexpected training settings: {path}")
        if (ROOT / report["data"]).resolve() != ORIGINAL or set(report["models"]) != {model}:
            raise ValueError(f"Unexpected training dataset or model: {path}")
        if model == "mlp" and report["models"][model]["mlp_hidden_sizes"] != [128, 64, 128, 32, 16]:
            raise ValueError("Unexpected MLP-A architecture")
        with np.load(path / "test_predictions.npz") as predictions:
            for key, value in expected.items():
                np.testing.assert_array_equal(predictions[key], value)
            pred = predictions[f"{model}_pred_mm"]
        truth = expected["truth_mm"]
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions: {path}")
        delta = pred.astype(np.float64) - truth
        results[label] = {"all_ten": metrics(delta), "tip": metrics(delta[:, -1]),
                          "best_epoch": report["models"][model]["best_epoch"]}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BENCHMARK)
    print(json.dumps({"sample_counts": PAIR_COUNTS, "models": score(parser.parse_args().root)},
                     indent=2, allow_nan=False))
