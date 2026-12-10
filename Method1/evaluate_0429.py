"""Evaluate current Method1 checkpoints on measured 0429 pairs."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "internal"))
from current_layout import NETWORKS, PHYSICS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tip-anchor", action="store_true")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "Method1")
    parser.add_argument("--source", choices=PHYSICS, action="append")
    parser.add_argument("--model", choices=NETWORKS, action="append")
    args = parser.parse_args()
    cmd = [
        sys.executable, str(ROOT / "Method1/internal/evaluate_next_shape_0429.py"),
        "--output", str(args.output), "--max-target-pull-mm", "30",
    ]
    if args.tip_anchor:
        cmd.append("--tip-anchor")
    for source, directory in PHYSICS.items():
        if args.source and source not in args.source:
            continue
        for name, (model, _) in NETWORKS.items():
            if args.model and name not in args.model:
                continue
            checkpoint = args.checkpoint_root / name / directory / f"{model}.pt"
            cmd.extend(["--checkpoint", f"{source}_{name}", str(checkpoint)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
