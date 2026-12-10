"""Prepare the 2,000-pair Energy Elastic split and score Method1 holdout predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "energy_elastic_pcs/random_offset_2000/scans.npz"
ORIGINAL = ROOT / "simulation_datasets/energy_elastic_pcs/scans.npz"
GROUPS = {"train": 320, "validation": 40, "test": 40}
PAIR_COUNTS = {split: 5 * n for split, n in GROUPS.items()}
MODELS = {"timer": ("Timer", "timer"), "itransformer": ("iTransformer", "itransformer"),
          "mlp_5layer_128_64_128_32_16": ("MLP-A", "mlp")}


def prepare(root):
    path = root / "data/scans.npz"
    if path.exists():
        raise FileExistsError(path)
    rng = np.random.default_rng(42)
    with np.load(POOL) as pool, np.load(ORIGINAL) as original:
        pool_ids, original_ids = pool["scan_ids"], original["scan_ids"]
        if len(np.unique(pool_ids)) != len(pool_ids):
            raise ValueError("Duplicate route IDs in source pool")
        by_id = {key: i for i, key in enumerate(pool_ids)}
        old = np.array([by_id[key] for key in original_ids])
        is_new = ~np.isin(pool_ids, original_ids)
        splits = pool["split"]
        extras = [rng.choice(np.flatnonzero(is_new & (splits == split)),
                             n - np.count_nonzero(splits[old] == split), replace=False)
                  for split, n in GROUPS.items()]
        rows = np.sort(np.concatenate([old, *extras]))
        grid = pool["pull_mm"][rows]
        if not (np.all((grid[:, :6] > 0) & (grid[:, :6] <= 30)) and np.all(grid[:, 6:] > 30)):
            raise ValueError("Expected six states within 30 mm and one state above 30 mm")
        np.testing.assert_allclose(np.diff(grid[:, :6], axis=1), 5, rtol=0, atol=1e-6)
        route_keys = ("scan_ids", "split", "angles_deg", "anchor_pull_mm")
        state_keys = ("pull_mm", "positions_mm", "disk_axes", "tip_position_mm",
                      "tip_axis", "tension_n", "residual_norm")
        fields = {key: pool[key][rows] for key in route_keys}
        fields.update({key: pool[key][rows, :6] for key in state_keys})
        fields["anchor_pull_mm"] = fields["pull_mm"][:, 0].copy()
        original_rows = np.searchsorted(rows, old)
        for key in route_keys + state_keys:
            np.testing.assert_array_equal(fields[key][original_rows], original[key])
    scan, target = np.indices((len(rows), 5)).reshape(2, -1)
    target += 1
    common = target >= 3
    fields.update(h1_scan_idx=scan, h1_target_idx=target, h1_history_idx=target - 1,
                  common_scan_idx=scan[common], common_target_idx=target[common],
                  common_h3_history_idx=target[common, None] - [3, 2, 1])
    for split, n in GROUPS.items():
        fields[f"{split}_scan_indices"] = np.flatnonzero(fields["split"] == split)
        if len(fields[f"{split}_scan_indices"]) != n:
            raise ValueError(f"Unexpected {split} group count")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **fields)
    path.with_name("metadata.json").write_text(json.dumps({
        "source": str(POOL.relative_to(ROOT)), "seed": 42, "reused_original_groups": len(old),
        "scan_counts": GROUPS, "pair_counts": PAIR_COUNTS,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{path}: {PAIR_COUNTS}")


def metrics(delta):
    return {"mean_mm": float(np.linalg.norm(delta, axis=-1).mean()),
            "coordinate_rmse_mm": float(np.sqrt(np.mean(delta**2)))}


def score(root, pairs=2000):
    data_path = ORIGINAL if pairs == 1000 else root / "data/scans.npz"
    pair_counts = {key: value * pairs // 2000 for key, value in PAIR_COUNTS.items()}
    with np.load(data_path) as data:
        scan, target, previous = (data[key] for key in ("h1_scan_idx", "h1_target_idx", "h1_history_idx"))
        split = data["split"][scan]
        if {key: int(np.count_nonzero(split == key)) for key in GROUPS} != pair_counts:
            raise ValueError("Unexpected split sizes")
        keep = split == "test"
        scan, target, previous = scan[keep], target[keep], previous[keep]
        expected = {"scan_id": data["scan_ids"][scan], "target_step": target, "previous_step": previous,
                    "truth_mm": data["positions_mm"][scan, target, 1:].astype(np.float32)}
    results = {}
    for folder, (label, model) in MODELS.items():
        path = root / "checkpoints" / folder
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        settings = {"sample_counts": pair_counts, "epochs": 80, "batch_size": 64, "seed": 42,
                    "prediction": "direct_xyz", "input_features": 32, "routing_angles": False}
        if any(report[key] != value for key, value in settings.items()):
            raise ValueError(f"Unexpected training settings: {path}")
        if Path(report["data"]).resolve() != data_path.resolve() or set(report["models"]) != {model}:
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
    (root / "holdout.json").write_text(json.dumps({
        "sample_counts": pair_counts, "models": results,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, result in results.items():
        ten, tip = (result[key] for key in ("all_ten", "tip"))
        print(f"| {label} | {ten['mean_mm']:.3f} / {ten['coordinate_rmse_mm']:.3f} | "
              f"{tip['mean_mm']:.3f} / {tip['coordinate_rmse_mm']:.3f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("--pairs", type=int, choices=(1000, 2000), default=2000)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    root = args.root or Path(f"output/benchmark_{args.pairs}/energy_elastic_pcs")
    if args.action == "prepare":
        if args.pairs != 2000:
            parser.error("The original 1,000-pair dataset does not need preparation")
        prepare(root)
    else:
        score(root, args.pairs)
