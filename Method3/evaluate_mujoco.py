"""Score frozen Method1, Method2 and Method3 checkpoints on a matched MuJoCo split."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Method2"))
from command_shape import CONTRACT, HISTORY_CONTRACT, NETWORKS, PHYSICS, POSITION_SCALE
from command_shape import load_checkpoint, load_targets, xyz_scores
from evaluate_next_shape_0429 import load_model
from train_next_shape import load_pairs

MATCHED_FIELDS = ("scan_ids", "split", "angles_deg", "pull_mm",
                  "h1_scan_idx", "h1_history_idx", "h1_target_idx")


@lru_cache(maxsize=8)
def matched_fields(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[key] for key in MATCHED_FIELDS)


def predict(method, checkpoints, inputs):
    # Each child handles one backbone to keep the upstream packages isolated.
    result = subprocess.run(
        [sys.executable, "-B", __file__, "--predict-method", method, "--predict", *map(str, checkpoints)],
        input=json.dumps(inputs.tolist()), text=True, capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Inference failed for {checkpoints[0]} and its group:\n{result.stderr}")
    return [np.asarray(values, dtype=np.float32) for values in json.loads(result.stdout)]


def read_run(method, path, source=None, name=None):
    training = json.loads((path / "report.json").read_text(encoding="utf-8"))
    if method == "Method1":
        model, widths = NETWORKS[name]
        if (training["routing_angles"] or training["history_shape"] != "all"
                or training["input_features"] != 32 or set(training["models"]) != {model}):
            raise ValueError(f"Unexpected Method1 feature or model configuration in {path}")
        details = training["models"][model]
        if widths and tuple(details["mlp_hidden_sizes"]) != widths:
            raise ValueError(f"Unexpected Method1 MLP widths in {path}")
        checkpoint = path / f"{model}.pt"
    else:
        if training["contract"] != (HISTORY_CONTRACT if method == "Method3" else CONTRACT):
            raise ValueError(f"Expected a {method} training report in {path}")
        source, name = training["source"], training["model"]
        details = training
        checkpoint = path / "model.pt"
    return {"method": method, "source": source, "model": name, "seed": training["seed"],
            "checkpoint": str(checkpoint.resolve()), "training_data": str(Path(training["data"]).resolve()),
            "training_test": details["test"]}


def paired_delta(prediction, reference, truth, route_index, resamples):
    delta = (np.linalg.norm(prediction - truth, axis=-1)
             - np.linalg.norm(reference - truth, axis=-1)).mean(axis=1)
    counts = np.bincount(route_index)
    totals = np.bincount(route_index, weights=delta)
    draws = totals[resamples].sum(axis=1) / counts[resamples].sum(axis=1)
    return {"mean_mm": float(delta.mean()), "route_bootstrap_95_mm": np.percentile(draws, [2.5, 97.5]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Matched MuJoCo scans.npz")
    parser.add_argument("--run", type=Path, action="append", default=[], help="Method3 training directory; repeat for each run")
    parser.add_argument("--run-method1", nargs=3, action="append", default=[],
                        metavar=("SOURCE", "MODEL", "DIRECTORY"))
    parser.add_argument("--run-method2", type=Path, action="append", default=[], metavar="DIRECTORY")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predict", type=Path, nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--predict-method", choices=("Method1", "Method2", "Method3"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.predict:
        torch.set_num_threads(2)
        with torch.inference_mode():
            inputs = torch.tensor(json.load(sys.stdin), dtype=torch.float32)
            results = []
            for checkpoint in args.predict:
                model = (load_model(checkpoint) if args.predict_method == "Method1"
                         else load_checkpoint(checkpoint, with_history=args.predict_method == "Method3"))
                results.append((model(inputs).numpy() * POSITION_SCALE).tolist())
            json.dump(results, sys.stdout, allow_nan=False)
        return
    mixed = bool(args.run_method1 or args.run_method2)
    if not (args.data and (args.run or mixed) and args.output):
        parser.error("--data, --output and at least one training directory are required")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")

    inputs, truth, split, ids, steps = load_targets(args.data, with_history=True)
    keep = split == "test"
    test_inputs, truth = inputs[keep], truth[keep]
    previous = test_inputs[:, 11:].reshape(-1, 10, 3)
    method_inputs = {"Method2": test_inputs[:, :11], "Method3": test_inputs}
    if args.run_method1:
        history, targets, history_split, history_ids, _, history_steps = load_pairs(
            args.data, "all", routing_angles=False,
        )
        for left, right in zip((targets[keep], history_split, history_ids, history_steps),
                               (truth, split, ids, steps), strict=True):
            np.testing.assert_array_equal(left, right)
        method_inputs["Method1"] = history[keep]
    routes, route_index = np.unique(ids[keep], return_inverse=True)
    resamples = np.random.default_rng(42).integers(len(routes), size=(10000, len(routes)))
    arrays = {"scan_id": ids[keep], "target_step": steps[keep], "truth_mm": truth,
              "target_pull_mm": test_inputs[:, 0], "angles_deg": test_inputs[:, 1:11],
              "copy_previous": previous}
    report = {"protocol": "Frozen prediction against identical held-out MuJoCo target shapes",
              "dataset": str(args.data.resolve()), "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "targets": len(truth), "test_routes": len(routes),
              "copy_previous": xyz_scores(previous, truth), "models": {}}
    for source, model, _ in args.run_method1:
        if source not in PHYSICS or model not in NETWORKS:
            parser.error(f"Unknown Method1 source or model: {source} {model}")
    runs = [read_run("Method1", Path(path), source, model) for source, model, path in args.run_method1]
    runs.extend(read_run("Method2", path) for path in args.run_method2)
    runs.extend(read_run("Method3", path) for path in args.run)
    target_fields = matched_fields(args.data.resolve())
    groups = defaultdict(list)
    for run in runs:
        source_path = Path(run["training_data"])
        for field, source, target in zip(MATCHED_FIELDS, matched_fields(source_path), target_fields, strict=True):
            np.testing.assert_array_equal(source, target, err_msg=f"Unmatched {field} in {source_path}")
        method, model = run["method"], run["model"]
        key = f"{run['source']}_{model}_seed{run['seed']}"
        if mixed:
            key = f"{method}_{key}"
        if key in report["models"]:
            raise ValueError(f"Duplicate run {key}")
        report["models"][key] = run
        groups[method, model].append(key)
    for (method, _), keys in groups.items():
        checkpoints = [report["models"][key]["checkpoint"] for key in keys]
        for key, prediction in zip(keys, predict(method, checkpoints, method_inputs[method]), strict=True):
            if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid predictions from {report['models'][key]['checkpoint']}")
            arrays[key] = prediction
            report["models"][key].update(
                mujoco_test=xyz_scores(prediction, truth),
                delta_vs_copy_previous=paired_delta(prediction, previous, truth, route_index, resamples),
            )
    in_domain = {(run["method"], run["model"], run["seed"]): key for key, run in report["models"].items()
                 if run["source"] == "mujoco"}
    for key, run in report["models"].items():
        reference = in_domain.get((run["method"], run["model"], run["seed"]))
        if reference and key != reference:
            run["delta_vs_mujoco_trained"] = paired_delta(arrays[key], arrays[reference], truth, route_index, resamples)
        print(key, f"{run['mujoco_test']['all_ten']['mean_mm']:.3f} mm", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
