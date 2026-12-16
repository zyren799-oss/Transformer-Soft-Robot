"""Train one network on one of the three matched Method1 datasets."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "internal"))
from current_layout import NETWORKS, PHYSICS, ROOT, simulation_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=NETWORKS, required=True)
    parser.add_argument("--source", choices=PHYSICS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--data", type=Path, help="Alternative matched scans.npz")
    parser.add_argument("--lr", type=float, help="Override the default learning rate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    model, widths = NETWORKS[args.model]
    cmd = [
        sys.executable, str(ROOT / "Method1/internal/train_next_shape.py"),
        "--data", str(args.data or simulation_data(args.source)), "--output", str(args.output),
        "--model", model, "--history-shape", "all", "--no-routing-angles",
        "--epochs", "80", "--batch-size", "64", "--seed", str(args.seed), "--device", args.device,
    ]
    if widths:
        cmd.extend(["--mlp-hidden-sizes", *map(str, widths)])
    if args.lr is not None:
        cmd.extend(["--lr", str(args.lr)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
