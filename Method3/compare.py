"""Verify and score paired Method2/Method3 direct predictions."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"pcs": "energy_elastic_pcs", "six_strain": "six_strain_cosserat", "mujoco": "mujoco"}
MODELS = {"timer": "Timer", "itransformer": "iTransformer",
          "mlp_5layer_128_64_128_32_16": "MLP-A", "mlp_5layer_w32": "MLP-B"}
COUNTS = {"train": 800, "validation": 100, "test": 100}


def evaluate(path):
    output = path / "eval_0429"
    if not (output / "report.json").exists():
        subprocess.run([sys.executable, "-B", "Method3/evaluate_0429.py",
                        "--checkpoint", str(path / "model.pt"), "--output", str(output)],
                       cwd=ROOT, check=True)
    return output / "predictions.npz"


def scores(pred, truth, n):
    if pred.shape != (n, 10, 3) or truth.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid XYZ arrays")
    delta = pred.astype(np.float64) - truth
    return {key: {"mean_mm": float(np.linalg.norm(d, axis=-1).mean()),
                  "coordinate_rmse_mm": float(np.sqrt(np.mean(d**2)))}
            for key, d in (("all_ten", delta), ("tip", delta[:, -1]))}


def main():
    root = ROOT / "output/method3"
    summary = {}
    for source, directory in SOURCES.items():
        data = ROOT / "simulation_datasets" / directory / "scans.npz"
        with np.load(data) as d:
            scan, step, prior = (d[k] for k in ("h1_scan_idx", "h1_target_idx", "h1_history_idx"))
            test = d["split"][scan] == "test"
            prior_xyz = d["positions_mm"][scan[test], prior[test], 1:].astype(np.float32)
        for model, label in MODELS.items():
            base = ROOT / "Method2" / model / directory
            run = root / source / model
            reports = [json.loads((p / "report.json").read_text(encoding="utf-8")) for p in (base, run)]
            lr = .001 if model.startswith("mlp") else .002
            for report in reports:
                assert (ROOT / report["data"]).resolve() == data
                assert report["sample_counts"] == COUNTS
                assert (report["epochs"], report["batch_size"], report["seed"]) == (80, 64, 42)
                assert report.get("learning_rate", .001) == lr
                assert report["model"] == model and report["source"] == source and not report["smoke"]
            assert reports[0]["adapter"] == reports[1]["adapter"]
            assert reports[1]["contract"] == "method3_target_pull_angles_previous_xyz_to_xyz_v1"

            result = {}
            paths = {
                "simulation": (base / "test_predictions.npz", run / "test_predictions.npz",
                               ("scan_id", "target_step"), 100),
                "0429": (base / "eval_0429/predictions.npz", evaluate(run), ("target_id",), 29),
            }
            for tag, (p2, p3, ids, n) in paths.items():
                with np.load(p2) as b, np.load(p3) as a:
                    for key in (*ids, "truth_mm", "target_pull_mm", "angles_deg"):
                        np.testing.assert_array_equal(a[key], b[key])
                    if tag == "simulation":
                        np.testing.assert_array_equal(a["previous_xyz_mm"], prior_xyz)
                    else:
                        with np.load(ROOT / "results/method1_0429/predictions.npz") as real:
                            for key in ("previous_id", "target_id", "truth_mm"):
                                np.testing.assert_array_equal(a[key], real[key])
                    truth = a["truth_mm"]
                    result[tag] = {method: scores(p["prediction_mm"], truth, n)
                                   for method, p in (("Method2", b), ("Method3", a))}
            summary[f"{source}/{model}"] = result
            for tag, methods in result.items():
                values = []
                for disk in ("all_ten", "tip"):
                    values.append(" -> ".join(
                        f"{score['mean_mm']:.3f} / {score['coordinate_rmse_mm']:.3f}"
                        for score in (methods[m][disk] for m in ("Method2", "Method3"))))
                print(f"{tag} | {source} | {label} | {' | '.join(values)} |", flush=True)
    (root / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
