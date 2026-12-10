"""Score Method1 and Method2 checkpoints on identical held-out MuJoCo targets."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Method2"))
sys.path.insert(0, str(ROOT / "Method1/internal"))
from command_shape import load_checkpoint, load_targets, xyz_scores
from current_layout import NETWORKS, PHYSICS, simulation_data
from evaluate_next_shape_0429 import predict_adapter
from train_next_shape import POSITION_SCALE, load_pairs


def predict_method2(path, inputs):
    # Keep the two upstream Transformer packages in separate processes.
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--predict-method2", str(path)],
        input=json.dumps(inputs.tolist()), text=True, stdout=subprocess.PIPE, check=True,
    )
    return np.asarray(json.loads(result.stdout), dtype=np.float32)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=NETWORKS, action="append")
    parser.add_argument("--predict-method2", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.predict_method2:
        inputs = torch.tensor(json.load(sys.stdin), dtype=torch.float32)
        pred = load_checkpoint(args.predict_method2)(inputs).numpy() * POSITION_SCALE
        json.dump(pred.tolist(), sys.stdout, allow_nan=False)
        return
    if not args.output or (args.output.exists() and
                           (not args.output.is_dir() or any(args.output.iterdir()))):
        parser.error("--output must be a new or empty directory")

    dataset = simulation_data("mujoco")
    history, truth, split, ids, previous, steps = load_pairs(dataset, "all", routing_angles=False)
    commands, command_truth, command_split, command_ids, command_steps = load_targets(dataset)
    keep, command_keep = split == "test", command_split == "test"
    truth = truth[keep]
    np.testing.assert_array_equal(ids[keep], command_ids[command_keep])
    np.testing.assert_array_equal(steps[keep], command_steps[command_keep])
    np.testing.assert_array_equal(truth, command_truth[command_keep])

    history = history[keep]
    arrays = {"scan_id": ids[keep], "previous_step": previous[keep], "target_step": steps[keep],
              "truth_mm": truth, "copy_previous": history[:, 2:].reshape(-1, 10, 3) * POSITION_SCALE}
    report = {
        "protocol": "Frozen direct prediction on identical held-out MuJoCo targets; no target tip input",
        "dataset": str(dataset.relative_to(ROOT)),
        "targets": len(truth),
        "copy_previous": xyz_scores(arrays["copy_previous"], truth),
        "models": {},
    }
    history_tensor = torch.from_numpy(history)
    for source, directory in PHYSICS.items():
        for name, (model, _) in NETWORKS.items():
            if args.model and name not in args.model:
                continue
            entries = (
                ("Method1", f"{model}.pt", predict_adapter, history_tensor),
                ("Method2", "model.pt", predict_method2, commands[command_keep]),
            )
            for method, filename, predict, inputs in entries:
                path = ROOT / method / name / directory / filename
                key = f"{method}_{source}_{name}"
                pred = predict(path, inputs)
                if pred.shape != truth.shape or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid predictions for {path}")
                arrays[key] = pred
                report["models"][key] = {"checkpoint": str(path.relative_to(ROOT).as_posix()),
                                         "test": xyz_scores(pred, truth)}
                print(key, f"{report['models'][key]['test']['all_ten']['mean_mm']:.3f} mm", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
