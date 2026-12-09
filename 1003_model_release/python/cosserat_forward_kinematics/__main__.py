"""Command-line entry point for one Cosserat forward calculation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .model import CosseratForwardKinematics, load_configuration


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate disk positions from cable pull and ten disk angles."
    )
    parser.add_argument("--pull-mm", type=float, required=True, help="commanded cable pull (mm)")
    parser.add_argument(
        "--angles-deg",
        type=float,
        nargs=10,
        metavar="DEG",
        required=True,
        help="rotations of moving disks 1..10 (degrees)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "config" / "default_parameters.json",
    )
    parser.add_argument("--output", type=Path, help="optional output JSON path")
    args = parser.parse_args()

    parameters, options, position, rotation = load_configuration(args.config)
    model = CosseratForwardKinematics(parameters, options, position, rotation)
    result = model.forward(args.pull_mm * 1e-3, np.deg2rad(args.angles_deg))
    text = json.dumps(result.as_serializable_dict(), ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(args.output.resolve())
    else:
        print(text)


if __name__ == "__main__":
    main()
