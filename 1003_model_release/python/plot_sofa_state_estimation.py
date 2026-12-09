#!/usr/bin/env python3
"""Plot all SOFA state-estimation cases and aggregate comparison metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports/sofa_state_estimation_50"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser.parse_args()


def with_base(values_cm: np.ndarray) -> np.ndarray:
    base = np.zeros((len(values_cm), 1, 3), dtype=values_cm.dtype)
    return np.concatenate([base, values_cm], axis=1) * 10.0


def equal_3d_axes(axis, points: np.ndarray) -> None:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    radius = max(0.5 * float(np.max(maximum - minimum)), 10.0)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))


def all_case_preview(report_dir: Path, arrays: dict[str, np.ndarray]) -> Path:
    truth = with_base(arrays["truth_cm"])
    predictions = {
        "1003": with_base(arrays["transformer_estimated_cm"]),
        "MLP": with_base(arrays["mlp_estimated_cm"]),
        "Physics": with_base(arrays["physics_estimated_cm"]),
    }
    colors = {"1003": "#0072B2", "MLP": "#D55E00", "Physics": "#009E73"}
    figure = plt.figure(figsize=(25, 13.5), constrained_layout=True)
    for index in range(len(truth)):
        axis = figure.add_subplot(5, 10, index + 1, projection="3d")
        axis.plot(
            truth[index, :, 0],
            truth[index, :, 1],
            truth[index, :, 2],
            "o-",
            color="black",
            linewidth=1.3,
            markersize=2.4,
            label="SOFA truth",
        )
        case_points = [truth[index]]
        for name, values in predictions.items():
            axis.plot(
                values[index, :, 0],
                values[index, :, 1],
                values[index, :, 2],
                "-",
                color=colors[name],
                linewidth=1.0,
                alpha=0.92,
                label=name,
            )
            case_points.append(values[index])
        equal_3d_axes(axis, np.concatenate(case_points, axis=0))
        axis.set_title(
            f"#{int(arrays['sample_ids'][index])}", fontsize=7, pad=0
        )
        axis.tick_params(labelsize=4, pad=-2)
        axis.view_init(elev=18, azim=-60)
        if index == 0:
            axis.legend(fontsize=5, loc="upper left", frameon=False)
    figure.suptitle(
        "State estimation on 50 independent SOFA equilibria (exact terminal pose)",
        fontsize=14,
    )
    output = report_dir / "all_50_3d_preview.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def summary_figure(
    report_dir: Path, report: dict, arrays: dict[str, np.ndarray]
) -> Path:
    method_keys = [
        ("1003 Transformer", "1003", "#0072B2", "transformer_estimated_cm"),
        ("Parameter-matched MLP", "MLP", "#D55E00", "mlp_estimated_cm"),
        ("Chain-rule Physics", "Physics", "#009E73", "physics_estimated_cm"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(11.2, 3.45), constrained_layout=True)
    positions = np.arange(len(method_keys))
    width = 0.34
    means = [
        report["methods"][key]["estimated_shape"]["all_disks_error_mm"]["mean"]
        for key, *_ in method_keys
    ]
    p90s = [
        report["methods"][key]["estimated_shape"]["all_disks_error_mm"]["p90"]
        for key, *_ in method_keys
    ]
    labels = [label for _, label, _, _ in method_keys]
    colors = [color for _, _, color, _ in method_keys]
    axes[0].bar(positions - width / 2, means, width, label="Mean", color=colors)
    axes[0].bar(
        positions + width / 2,
        p90s,
        width,
        label="P90",
        color=colors,
        hatch="///",
        alpha=0.70,
    )
    axes[0].axhline(5.4, color="0.3", linestyle="--", linewidth=1, label="5.4 mm")
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylabel("All-disk error (mm)")
    axes[0].set_title("Shape estimation")
    axes[0].legend(fontsize=7, frameon=False)

    truth = arrays["truth_cm"]
    disks = np.arange(1, 11)
    for _, label, color, array_key in method_keys:
        error = np.linalg.norm(arrays[array_key] - truth, axis=2) * 10.0
        axes[1].plot(
            disks,
            np.quantile(error, 0.90, axis=0),
            "o-",
            label=label,
            color=color,
            linewidth=1.6,
            markersize=3.5,
        )
    axes[1].axhline(5.4, color="0.3", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Movable disk index")
    axes[1].set_ylabel("P90 error (mm)")
    axes[1].set_xticks(disks)
    axes[1].set_title("Per-disk P90")
    axes[1].legend(fontsize=7, frameon=False)

    direction_mean = [
        report["methods"][key]["estimated_orientation_error_deg"]["mean"]
        for key, *_ in method_keys
    ]
    direction_p90 = [
        report["methods"][key]["estimated_orientation_error_deg"]["p90"]
        for key, *_ in method_keys
    ]
    axes[2].bar(
        positions - width / 2, direction_mean, width, label="Mean", color=colors
    )
    axes[2].bar(
        positions + width / 2,
        direction_p90,
        width,
        label="P90",
        color=colors,
        hatch="///",
        alpha=0.70,
    )
    axes[2].set_xticks(positions, labels)
    axes[2].set_ylabel("Terminal direction error (deg)")
    axes[2].set_title("Endpoint orientation residual")
    axes[2].legend(fontsize=7, frameon=False)

    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    output = report_dir / "sofa_method_comparison.png"
    figure.savefig(output, dpi=300)
    plt.close(figure)
    return output


def main() -> None:
    args = parse_args()
    report = json.loads((args.report_dir / "metrics.json").read_text())
    loaded = np.load(args.report_dir / "arrays.npz")
    arrays = {key: np.asarray(loaded[key]) for key in loaded.files}
    preview = all_case_preview(args.report_dir, arrays)
    summary = summary_figure(args.report_dir, report, arrays)
    print(f"Saved {preview}")
    print(f"Saved {summary}")


if __name__ == "__main__":
    main()
