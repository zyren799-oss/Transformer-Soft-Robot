#!/usr/bin/env python3
"""Generate the compact three-panel surrogate-performance figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT = PROJECT_ROOT / "reports" / "surrogate_performance_compact.json"
FIGURE_ROOT = PAPER_ROOT / "figures"

COLORS = {
    "MLP": "#737B84",
    "ResMLP": "#E07A2D",
    "Transformer": "#2F78B7",
    "PCS": "#27313A",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 6.5,
            "axes.titlesize": 7.1,
            "axes.labelsize": 6.6,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.015,
        }
    )


def main() -> None:
    configure_style()
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    names = ["MLP", "ResMLP", "Transformer"]
    short_names = ["MLP", "ResMLP", "Trans."]
    colors = [COLORS[name] for name in names]

    figure = plt.figure(figsize=(3.45, 2.88))
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(0.92, 1.18),
        left=0.13,
        right=0.985,
        top=0.96,
        bottom=0.13,
        wspace=0.42,
        hspace=0.58,
    )
    accuracy_axis = figure.add_subplot(grid[0, 0])
    runtime_axis = figure.add_subplot(grid[0, 1])
    disk_axis = figure.add_subplot(grid[1, :])

    rmse = np.asarray(
        [report["models"][name]["metrics"]["coordinate_rmse_mm"] for name in names]
    )
    bars = accuracy_axis.bar(np.arange(3), rmse, width=0.66, color=colors)
    accuracy_axis.set_xticks(np.arange(3), short_names)
    accuracy_axis.set_ylabel("Coordinate RMSE (mm)")
    accuracy_axis.set_title("(a) Shape accuracy", pad=2.5)
    accuracy_axis.set_ylim(0, max(rmse) * 1.19)
    accuracy_axis.grid(axis="y", alpha=0.2, linewidth=0.45)
    for bar, value in zip(bars, rmse):
        accuracy_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(rmse) * 0.035,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
        )

    latency = np.asarray([report["models"][name]["latency_ms"] for name in names])
    matlab_latency = float(report["matlab_pcs"]["mean_ms"])
    bars = runtime_axis.bar(np.arange(3), latency, width=0.66, color=colors)
    runtime_axis.axhline(
        matlab_latency,
        color=COLORS["PCS"],
        linewidth=1.0,
        linestyle=(0, (3, 2)),
        zorder=0,
    )
    runtime_axis.text(
        0.02,
        matlab_latency / 1.42,
        f"MATLAB PCS: {matlab_latency:.1f} ms",
        transform=runtime_axis.get_yaxis_transform(),
        ha="left",
        va="top",
        fontsize=5.5,
        color=COLORS["PCS"],
    )
    runtime_axis.set_yscale("log")
    runtime_axis.set_ylim(max(0.02, latency.min() / 2.0), matlab_latency * 2.0)
    runtime_axis.set_xticks(np.arange(3), short_names)
    runtime_axis.set_ylabel("Time per sample (ms, log)")
    runtime_axis.set_title("(b) Single-sample runtime", pad=2.5)
    runtime_axis.grid(axis="y", which="both", alpha=0.2, linewidth=0.45)
    for bar, value in zip(bars, latency):
        runtime_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.22,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.4,
        )

    disks = np.arange(1, 11)
    for name, label, color in zip(names, short_names, colors):
        mean = np.asarray(report["models"][name]["metrics"]["per_disk_mean_mm"])
        p90 = np.asarray(report["models"][name]["metrics"]["per_disk_p90_mm"])
        disk_axis.plot(
            disks,
            mean,
            marker="o",
            markersize=2.4,
            color=color,
            label=label,
        )
        disk_axis.plot(
            disks,
            p90,
            linewidth=0.8,
            linestyle=(0, (2.5, 2)),
            color=color,
            alpha=0.72,
        )
    disk_axis.set_xlim(0.7, 10.3)
    disk_axis.set_xticks(disks)
    disk_axis.set_xlabel("Spacer-disk index")
    disk_axis.set_ylabel("Euclidean error (mm)")
    disk_axis.set_title("(c) Diskwise error (solid: mean; dashed: P90)", pad=2.5)
    disk_axis.grid(alpha=0.2, linewidth=0.45)
    disk_axis.legend(frameon=False, ncol=3, loc="upper left", handlelength=1.6)

    for axis in (accuracy_axis, runtime_axis, disk_axis):
        axis.spines[["top", "right"]].set_visible(False)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "svg"):
        options = {"dpi": 300} if extension == "png" else {}
        figure.savefig(FIGURE_ROOT / f"surrogate_performance.{extension}", **options)
    plt.close(figure)


if __name__ == "__main__":
    main()
