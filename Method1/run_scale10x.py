"""Train and evaluate Method1 on the expanded 10,000-pair datasets."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "internal"))
from current_layout import NETWORKS, PHYSICS


def run(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("output/method1_scale10x"))
    parser.add_argument("--source", choices=PHYSICS, action="append")
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--common-only", action="store_true")
    args = parser.parse_args()
    root = args.run_root
    data_root, checkpoints = root / "nominal314", root / "checkpoints"
    for source in (() if args.common_only else dict.fromkeys(args.source or PHYSICS)):
        data = data_root / source / "data/scans.npz"
        metadata = data.with_name("metadata.json")
        deadline = time.monotonic() + args.wait_seconds
        while not metadata.is_file() and time.monotonic() < deadline:
            time.sleep(10)
        if not metadata.is_file():
            raise FileNotFoundError(f"Dataset not ready: {data}")
        counts = json.loads(metadata.read_text(encoding="utf-8"))["pair_counts"]
        if counts != {"train": 8000, "validation": 1000, "test": 1000}:
            raise ValueError(f"Unexpected split counts: {metadata}")
        for name, (model, _) in NETWORKS.items():
            out = checkpoints / name / PHYSICS[source]
            if not (out / "report.json").is_file() or not (out / f"{model}.pt").is_file():
                run("Method1/train.py", "--source", source, "--model", name,
                    "--data", data, "--output", out)
        report, real = root / f"comparison_{source}.json", root / f"0429_{source}"
        if not report.is_file():
            run("Method1/evaluate_scale.py", "--source", source, "--data-root", data_root,
                "--checkpoint-root", checkpoints, "--output", report)
        if not (real / "report.json").is_file():
            run("Method1/evaluate_0429.py", "--source", source, "--checkpoint-root", checkpoints,
                "--tip-anchor", "--output", real)
    common = root / "comparison_common_mujoco.json"
    if (args.common_only or not args.source) and not common.is_file():
        run("Method1/evaluate_scale.py", "--common-mujoco", "--data-root", data_root,
            "--checkpoint-root", checkpoints, "--output", common)


if __name__ == "__main__":
    main()
