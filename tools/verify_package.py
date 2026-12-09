#!/usr/bin/env python3
"""Check the required package files and the frozen 1003 checkpoint hash."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "1003_model_release/models/1003/1003_transformer.pt"
EXPECTED_CHECKPOINT_SHA256 = "850b4045d887ce6945a3e47270f8f2bfda8ff9f190f38a5492e05dc958531a7c"
REQUIRED = (
    CHECKPOINT,
    ROOT / "1003_model_release/data/simulation/static_100k_complete.csv",
    ROOT / "1003_model_release/data/simulation/static_1mm_voxel_filtered.csv",
    ROOT / "1003_model_release/models/report1_mlp_2305k/parameter_matched_mlp.pt",
    ROOT / "1003_model_release/reports/unfiltered_from_filtered_best/forward_benchmark.json",
    ROOT / "1003_model_release/reports/unfiltered_from_filtered_best/physical_state_estimation.json",
    ROOT / "sorosim_validation/results/no_load_250/state_estimation/state_estimation_report.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_csv_rows(path: Path) -> int:
    with path.open("rb") as stream:
        return sum(1 for line in stream if line.strip()) - 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep", action="store_true", help="also count both large CSV datasets")
    args = parser.parse_args()

    missing = [path for path in REQUIRED if not path.is_file()]
    if missing:
        raise SystemExit("Missing required files:\n" + "\n".join(map(str, missing)))
    actual = sha256(CHECKPOINT)
    if actual != EXPECTED_CHECKPOINT_SHA256:
        raise SystemExit(f"1003 checkpoint hash mismatch: {actual}")
    print(f"OK  required files: {len(REQUIRED)}")
    print(f"OK  1003 checkpoint SHA-256: {actual}")
    if args.deep:
        complete = ROOT / "1003_model_release/data/simulation/static_100k_complete.csv"
        filtered = ROOT / "1003_model_release/data/simulation/static_1mm_voxel_filtered.csv"
        complete_rows = count_csv_rows(complete)
        filtered_rows = count_csv_rows(filtered)
        if complete_rows != 100_000 or filtered_rows != 99_392:
            raise SystemExit(
                f"Unexpected CSV row counts: complete={complete_rows}, filtered={filtered_rows}"
            )
        print(f"OK  CSV rows: complete={complete_rows}, filtered={filtered_rows}")


if __name__ == "__main__":
    main()
