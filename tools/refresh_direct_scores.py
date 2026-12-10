"""Evaluate and optionally install the 12 staged Timer/iTransformer runs."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Method1"))
from energy_elastic_2000 import metrics

SOURCES = {"pcs": "energy_elastic_pcs", "six_strain": "six_strain_cosserat", "mujoco": "mujoco"}
MODELS = ("timer", "itransformer")
METHODS = ("Method1", "Method2")


def evaluate(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, check=True)


def score(pred, truth):
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    delta = pred.astype(np.float64) - truth
    return {key: metrics(err) for key, err in (("all_ten", delta), ("tip", delta[:, -1]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    root = ROOT / "output/direct_refresh"
    staging = {(method, source, model): root / method / source / model
               for method in METHODS for source in SOURCES for model in MODELS}
    installs = []
    scores = {}
    for (method, source, model), path in staging.items():
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        data_path = ROOT / "simulation_datasets" / SOURCES[source] / "scans.npz"
        lr = report["models"][model]["learning_rate"] if method == "Method1" else report["learning_rate"]
        if ((ROOT / report["data"]).resolve() != data_path.resolve() or lr != .002
                or report["epochs"] != 80 or report["seed"] != 42 or report["batch_size"] != 64
                or report["sample_counts"] != {"train": 800, "validation": 100, "test": 100}):
            raise ValueError(f"Unexpected training settings: {path}")
        with np.load(data_path) as dataset, np.load(path / "test_predictions.npz") as predictions:
            scan, step = (dataset[key] for key in ("h1_scan_idx", "h1_target_idx"))
            keep = dataset["split"][scan] == "test"
            scan, step = scan[keep], step[keep]
            truth = dataset["positions_mm"][scan, step, 1:].astype(np.float32)
            np.testing.assert_array_equal(predictions["scan_id"], dataset["scan_ids"][scan])
            np.testing.assert_array_equal(predictions["target_step"], step)
            np.testing.assert_array_equal(predictions["truth_mm"], truth)
            pred_key = f"{model}_pred_mm" if method == "Method1" else "prediction_mm"
            scores[method, source, model] = {"simulation": score(predictions[pred_key], truth)}
        weight = f"{model}.pt" if method == "Method1" else "model.pt"
        dest = ROOT / method / model / SOURCES[source]
        installs.extend((path / file, dest / file) for file in (weight, "report.json", "test_predictions.npz"))

    real1 = root / "0429_Method1"
    if not (real1 / "report.json").is_file():
        cmd = ["Method1/internal/evaluate_next_shape_0429.py", "--output", real1, "--max-target-pull-mm", "30"]
        for source in SOURCES:
            for model in MODELS:
                cmd.extend(("--checkpoint", f"{source}_{model}", staging["Method1", source, model] / f"{model}.pt"))
        evaluate(*cmd)
    report1 = json.loads((real1 / "report.json").read_text(encoding="utf-8"))
    if report1["pairs"] != 29 or len(report1["pairs_by_group"]) != 6:
        raise ValueError("Expected 29 measured targets from six groups")
    with np.load(real1 / "predictions.npz") as first:
        truth = first["truth_mm"]
        reference = {key: first[key] for key in ("target_id", "truth_mm", "target_pull_mm")}
        for source, directory in SOURCES.items():
            for model in MODELS:
                scores["Method1", source, model]["0429"] = score(first[f"{source}_{model}"], truth)
                path = staging["Method2", source, model]
                real2 = path / "eval_0429"
                if not (real2 / "report.json").is_file():
                    evaluate("Method2/evaluate_0429.py", "--checkpoint", path / "model.pt", "--output", real2)
                with np.load(real2 / "predictions.npz") as second:
                    for key, value in reference.items():
                        np.testing.assert_array_equal(second[key], value)
                    scores["Method2", source, model]["0429"] = score(second["prediction_mm"], truth)
                dest = ROOT / "Method2" / model / directory / "eval_0429"
                installs.extend((real2 / file, dest / file) for file in ("report.json", "predictions.npz"))

    for tag in ("simulation", "0429"):
        print(tag)
        for source in SOURCES:
            for model in MODELS:
                cells = [scores[method, source, model][tag][disk]
                         for disk in ("all_ten", "tip") for method in METHODS]
                print(source, model, "|", " | ".join(
                    f"{r['mean_mm']:.3f} / {r['coordinate_rmse_mm']:.3f}" for r in cells))
    (root / "scores.json").write_text(json.dumps(
        {"/".join(key): value for key, value in scores.items()}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

    if args.install:
        backup = root / "previous"
        for src, dest in installs:
            if not src.is_file() or not dest.is_file():
                raise FileNotFoundError(f"Missing refresh file: {src} or {dest}")
        direct = ROOT / "results/method1_0429_direct_lr002"
        if direct.exists():
            raise FileExistsError(direct)
        backup.mkdir(exist_ok=False)
        for _, dest in installs:
            saved = backup / dest.relative_to(ROOT)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, saved)
        for src, dest in installs:
            shutil.copy2(src, dest)
            if src.read_bytes() != dest.read_bytes():
                raise OSError(f"Installed file differs: {dest}")
        shutil.copytree(real1, direct)
        print(f"Verified {len(installs)} installed files; previous files saved under {backup}")


if __name__ == "__main__":
    main()
