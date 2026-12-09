"""Verify and summarize the matched command-pose experiments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CASES = (("small", "tip_xyz"), ("large", "tip_xyz"), ("large", "tip_pose"), ("large", "all_xyz"))
MODELS = ("timer", "itransformer", "mlp_five")
MATCHED_KEYS = ("scan_id", "target_step", "pcs_xyz_mm", "pcs_axes", "real_target_id",
                "real_previous_id", "real_xyz_mm", "real_tip_axis")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--physics", type=Path, default=Path("output/pcs_next_step_physics42"))
    args = cli.parse_args()
    root = args.root
    rows = []
    reference = {}
    parameters = {}
    for size, mode in CASES:
        matched_inputs = {}
        for model in (*MODELS, "timer_legacy") if size == "small" else MODELS:
            path = root / size / mode / model
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            legacy = model == "timer_legacy"
            assert report["sample_counts"] == {"train": 9600 if size == "small" else 87600,
                                               "validation": 1200, "test": 1200}
            assert (report["seed"], report["epochs"], report["batch_size"]) == (42, 20, 512)
            assert (report["0429_pairs"], report["0429_groups"]) == (29, 6)
            assert report["observation"] == (None if legacy else mode)
            assert report["previous_tip"] == legacy
            if not legacy:
                assert report["parameters"] == parameters.setdefault(model, report["parameters"])
            with np.load(path / "predictions.npz") as data:
                for key in MATCHED_KEYS:
                    np.testing.assert_array_equal(data[key], reference.setdefault(key, data[key]))
                for key in ("pcs_inputs", "real_inputs"):
                    x = data[key]
                    v = x if not legacy else np.column_stack((x[:, :22], np.zeros((len(x), 27)),
                                                              x[:, 22:25], np.zeros((len(x), 3))))
                    np.testing.assert_array_equal(v, matched_inputs.setdefault(key, v))
                    np.testing.assert_array_equal(v[:, :22], reference.setdefault(key + "_commands", v[:, :22]))
                    np.testing.assert_array_equal(v[:, 49:52], reference.setdefault(key + "_tip", v[:, 49:52]))
                    if mode != "all_xyz":
                        assert not np.any(v[:, 22:49])
                    if mode == "tip_pose":
                        np.testing.assert_allclose(np.linalg.norm(v[:, 52:], axis=-1), 1, atol=1e-5)
                    else:
                        assert not np.any(v[:, 52:])
            row = {"size": size, "observation": mode, "model": model,
                   "parameters": report["parameters"], "train_pairs": report["sample_counts"]["train"],
                   "updates": report["updates"], "best_epoch": report["best_epoch"]}
            for name in ("pcs", "0429"):
                stats = report[name]
                for metric, score in stats["position"].items():
                    row[f"{name}_{metric}_mm"] = score["mean_mm"]
                row[f"{name}_coordinate_rmse_mm"] = stats["position_coordinate_rmse_mm"]
                row[f"{name}_tip_axis_deg"] = stats["tip_axis"]["mean_deg"]
            row["pcs_all_axes_deg"] = report["pcs"]["all_axes"]["mean_deg"]
            rows.append(row)
    with np.load(args.physics / "predictions.npz") as physics:
        for key, paired_key in (("previous_id", "real_previous_id"), ("target_id", "real_target_id"),
                                ("truth_xyz_mm", "real_xyz_mm"), ("truth_tip_axis", "real_tip_axis")):
            np.testing.assert_array_equal(physics[key], reference[paired_key])
        np.testing.assert_allclose(physics["previous_tip_xyz_mm"], reference["real_inputs_tip"] * 100,
                                   atol=2e-5)
    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified matched labels and inputs; wrote {len(rows)} rows to {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
