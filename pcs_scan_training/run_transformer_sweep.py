"""Screen PCS spatial adapters by validation error, then train finalists."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
DATA = HERE / "random_offset_15000" / "scans.npz"
MODELS = ("timer", "timexer", "itransformer", "crossformer", "patchtst")
PROFILES = {
    "original": (32, 2, 4, 2, .05, .001),
    "wide": (64, 2, 4, 3, .05, .0005),
    "deep": (64, 4, 4, 2, .10, .0003),
}
SMALL_PROFILES = {
    "original": (32, 2, 4, 2, 0., .001),
    "wide_no_dropout": (64, 2, 4, 2, 0., .001),
    "higher_lr": (32, 2, 4, 2, 0., .002),
}
FLAGS = ("--upstream-width", "--upstream-layers", "--upstream-heads",
         "--upstream-ff-mult", "--upstream-dropout", "--lr")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    cli.add_argument("--profiles", choices=("large", "small"), default="large",
                     help="Hyperparameter grid; set --data separately")
    cli.add_argument("--screen-epochs", type=int, default=15)
    cli.add_argument("--final-epochs", type=int, default=80)
    cli.add_argument("--batch-size", type=int, default=256)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--no-mlp", action="store_true")
    cli.add_argument("--smoke", action="store_true", help="One epoch and 32 pairs per split per run")
    args = cli.parse_args()
    profiles = SMALL_PROFILES if args.profiles == "small" else PROFILES
    if min(args.screen_epochs, args.final_epochs, args.batch_size) < 1:
        cli.error("Epoch and batch size values must be positive")
    if not args.data.is_file():
        cli.error(f"Dataset not found: {args.data}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = args.output or HERE.parent / "output" / f"pcs_transformer_sweep_{stamp}"
    root.mkdir(parents=True, exist_ok=True)
    try:
        summary = (root / "summary.csv").open("x", newline="", encoding="utf-8-sig")
    except FileExistsError:
        cli.error(f"Choose a fresh output directory: {root}")
    print(f"Results: {root.resolve()}", flush=True)

    with summary:
        writer = csv.writer(summary)
        writer.writerow(("stage", "model", "profile", "status", "device", "train_pairs",
                         "validation_pairs", "test_pairs_evaluated", "best_epoch", "validation_mm",
                         "all_ten_mm", "middle_nine_mm", "tip_mm", "all_ten_p90_mm",
                         "parameters", "elapsed_s"))
        summary.flush()

        def run(stage, model, profile, extra):
            out = root / stage / model / profile
            screening = stage == "screen"
            epochs = args.screen_epochs if screening else args.final_epochs
            cmd = [sys.executable, "-u", "-B", str(HERE / "train_next_shape.py"),
                   "--data", str(args.data), "--model", model, "--history-shape", "all",
                   "--output", str(out), "--epochs", str(epochs), "--device", args.device,
                   "--seed", str(args.seed), "--batch-size", str(args.batch_size), *extra]
            if screening:
                cmd.append("--validation-only")
            if args.smoke:
                cmd.append("--smoke")
            print(f"\n[{stage}] {model} / {profile}", flush=True)
            try:
                subprocess.run(cmd, check=True)
                report = json.loads((out / "report.json").read_text(encoding="utf-8"))
                row = report["models"][model]
                counts = report["sample_counts"]
                test = row.get("test", {})
                writer.writerow((stage, model, profile, "ok", report["device"], counts["train"],
                                 counts["validation"], 0 if screening else counts["test"],
                                 row["best_epoch"], row["best_validation_mm"],
                                 *(test.get(k, {}).get("mean_mm", "") for k in
                                   ("all_ten", "middle_nine", "tip")),
                                 test.get("all_ten", {}).get("p90_mm", ""),
                                 row["parameters"], row["elapsed_s"]))
                return row["best_validation_mm"]
            except subprocess.CalledProcessError as exc:
                writer.writerow((stage, model, profile, f"failed (exit {exc.returncode})"))
                raise
            finally:
                summary.flush()

        def profile_args(name):
            return [item for flag, value in zip(FLAGS, profiles[name]) for item in (flag, str(value))]

        selected = {}
        for model in dict.fromkeys(args.models):
            rankings = {name: run("screen", model, name, profile_args(name)) for name in profiles}
            selected[model] = min(rankings, key=rankings.get)
        (root / "selected.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
        for model, winner in selected.items():
            for name in dict.fromkeys(("original", winner)):
                run("final", model, name, profile_args(name))
        if not args.no_mlp:
            run("final", "mlp", "two_layer", [])
            run("final", "mlp", "five_layer", ["--mlp-hidden-sizes", "128", "64", "128", "32", "16"])
    print(f"Summary: {root / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
