"""Tune Method1 on the original Energy Elastic split using validation only."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from energy_elastic_1000 import ORIGINAL, ROOT, metrics

BASELINE = ROOT / "output/benchmark_1000/energy_elastic_pcs/checkpoints"
SETTINGS = {
    "baseline": {},
    "lr_half": {"lr": 0.0005},
    "lr_double": {"lr": 0.002},
    "width_64": {"upstream-width": 64},
    "layers_3": {"upstream-layers": 3},
    "dropout_0": {"upstream-dropout": 0},
}
COUNTS = {"train": 800, "validation": 100, "test": 100}


def run(model, config, output, validation_only=False):
    cmd = [sys.executable, "-B", str(ROOT / "Method1/internal/train_next_shape.py"),
           "--data", str(ORIGINAL), "--output", str(output), "--model", model,
           "--history-shape", "all", "--no-routing-angles", "--epochs", "80",
           "--batch-size", "64", "--seed", "42", "--device", "cpu"]
    for key, value in SETTINGS[config].items():
        cmd.extend([f"--{key}", str(value)])
    if validation_only:
        cmd.append("--validation-only")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"{model}: {config} ({'validation' if validation_only else 'final'})", flush=True)
    with output.with_suffix(".log").open("x", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=ROOT, env=os.environ | {"OMP_NUM_THREADS": "1"},
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def read_report(path, model, validation_only=False):
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    for key, value in {"sample_counts": COUNTS, "epochs": 80, "batch_size": 64, "seed": 42,
                       "validation_only": validation_only, "input_features": 32,
                       "routing_angles": False, "device": "cpu"}.items():
        if report[key] != value:
            raise ValueError(f"Unexpected {key}: {path}")
    if (ROOT / report["data"]).resolve() != ORIGINAL.resolve():
        raise ValueError(f"Unexpected dataset: {path}")
    return report["models"][model]


def compare(model, baseline, tuned):
    with np.load(ORIGINAL) as data:
        scan, prev, target = (data[key] for key in ("h1_scan_idx", "h1_history_idx", "h1_target_idx"))
        test = data["split"][scan] == "test"
        scan, prev, target = scan[test], prev[test], target[test]
        expected = {"scan_id": data["scan_ids"][scan], "previous_step": prev, "target_step": target,
                    "truth_mm": data["positions_mm"][scan, target, 1:].astype(np.float32)}
    out = {}
    for label, path in (("baseline", baseline), ("selected", tuned)):
        with np.load(path / "test_predictions.npz") as pred:
            for key, value in expected.items():
                np.testing.assert_array_equal(pred[key], value)
            xyz = pred[f"{model}_pred_mm"]
        if xyz.shape != (100, 10, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid prediction: {path}")
        delta = xyz.astype(float) - expected["truth_mm"]
        out[label] = {"all_ten": metrics(delta), "tip": metrics(delta[:, -1])}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("timer", "itransformer"))
    parser.add_argument("--root", type=Path, default=ROOT / "output/method1_tuning_1000")
    args = parser.parse_args()
    model = args.model
    root = args.root.resolve() / model
    baseline = BASELINE / model
    reports = {"baseline": read_report(baseline, model)}
    for config in SETTINGS:
        if config == "baseline":
            continue
        path = root / "trials" / config
        if not (path / "report.json").is_file():
            run(model, config, path, validation_only=True)
        reports[config] = read_report(path, model, validation_only=True)
        print(f"{model} {config}: {reports[config]['best_validation_mm']:.3f} mm", flush=True)
    selected = min(reports, key=lambda key: reports[key]["best_validation_mm"])
    print(f"{model} selected by validation: {selected}", flush=True)
    final = baseline if selected == "baseline" else root / "selected" / selected
    if not (final / "report.json").is_file():
        run(model, selected, final)
    final_report = read_report(final, model)
    np.testing.assert_allclose(final_report["validation_mm"], reports[selected]["validation_mm"],
                               rtol=0, atol=1e-6)
    result = {
        "sample_counts": COUNTS, "selected": selected,
        "trials": {key: {"overrides": SETTINGS[key], "best_epoch": r["best_epoch"],
                         "best_validation_mm": r["best_validation_mm"]} for key, r in reports.items()},
        "test": compare(model, baseline, final),
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    (root / "comparison.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
