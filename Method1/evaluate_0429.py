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
    args = parser.parse_args()
    cmd = [
        sys.executable, str(ROOT / "Method1/internal/evaluate_next_shape_0429.py"),
        "--output", str(args.output), "--max-target-pull-mm", "30",
    ]
    if args.tip_anchor:
        cmd.append("--tip-anchor")
    for source, directory in PHYSICS.items():
        for name, (model, _) in NETWORKS.items():
            checkpoint = ROOT / "Method1" / name / directory / f"{model}.pt"
            if name == "mlp_5layer_w32" and not checkpoint.is_file():
                continue
            cmd.extend(["--checkpoint", f"{source}_{name}", str(checkpoint)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
