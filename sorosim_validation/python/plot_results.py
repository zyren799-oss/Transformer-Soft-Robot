#!/usr/bin/env python3
"""Create publication-ready summaries of the SoRoSim validation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/three_estimator_evaluation"
REPORT = RESULTS / "state_estimation_report.json"
ARRAYS = RESULTS / "state_estimation_arrays.npz"

METHODS = [
    ("1003 Transformer", "Transformer", "#2878B5", "transformer"),
    ("Parameter-matched MLP", "MLP", "#E07A1F", "mlp"),
    ("Chain-rule Physics", "Physics", "#4A9D6F", "physics"),
]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )


def plot_error_summary(report: dict) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), constrained_layout=True)
    x = np.arange(3)
    width = 0.23
    summaries = []
    for method, _, _, _ in METHODS:
        summaries.append(report["methods"][method]["estimated"])

    for offset, (metric, label) in enumerate(
        (("mean", "Mean"), ("p90", "P90"), ("max", "Max"))
    ):
        values = [
            item["shape"]["all_disks_error_mm"][metric] for item in summaries
        ]
        axes[0].bar(x + (offset - 1) * width, values, width, label=label)
    axes[0].set_xticks(x, [item[1] for item in METHODS], rotation=0)
    axes[0].set_ylabel("Position error (mm)")
    axes[0].set_title("All downstream disks")
    axes[0].legend(frameon=False, ncols=3, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    disk = np.arange(1, 11)
    for (method, label, color, _), summary in zip(METHODS, summaries):
        mean = np.asarray(summary["shape"]["per_disk_mean_error_mm"])
        p90 = np.asarray(summary["shape"]["per_disk_p90_error_mm"])
        axes[1].plot(disk, mean, color=color, marker="o", ms=2.8, lw=1.4, label=label)
        axes[1].fill_between(disk, mean, p90, color=color, alpha=0.12)
    axes[1].set_xticks([1, 3, 5, 7, 9, 10])
    axes[1].set_xlabel("Downstream disk index")
    axes[1].set_ylabel("Position error (mm)")
    axes[1].set_title("Per-disk mean–P90")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    tip = [item["tip_position_error_mm"]["mean"] for item in summaries]
    orientation = [item["orientation_error_deg"]["mean"] for item in summaries]
    axis_right = axes[2].twinx()
    axes[2].bar(x - 0.16, tip, 0.32, color=[item[2] for item in METHODS], alpha=0.85)
    axis_right.bar(
        x + 0.16,
        orientation,
        0.32,
        color=[item[2] for item in METHODS],
        alpha=0.35,
        hatch="//",
    )
    axes[2].set_xticks(x, [item[1] for item in METHODS])
    axes[2].set_ylabel("Terminal position (mm)")
    axis_right.set_ylabel("Terminal direction (deg)")
    axes[2].set_title("Terminal residuals")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].text(0.02, 0.98, "solid: position\nhatched: direction", transform=axes[2].transAxes,
                 va="top", ha="left", fontsize=7.5)

    for suffix in ("png", "pdf"):
        figure.savefig(RESULTS / f"sorosim_error_summary.{suffix}", bbox_inches="tight")
    plt.close(figure)


def farthest_examples(tips: np.ndarray, count: int = 4) -> list[int]:
    center = np.mean(tips, axis=0)
    selected = [int(np.argmax(np.linalg.norm(tips - center, axis=1)))]
    while len(selected) < count:
        distance = np.min(
            np.stack(
                [np.linalg.norm(tips - tips[index], axis=1) for index in selected]
            ),
            axis=0,
        )
        distance[selected] = -np.inf
        selected.append(int(np.argmax(distance)))
    return selected


def equal_3d_axes(axis, points: np.ndarray) -> None:
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = 0.5 * (lower + upper)
    radius = max(0.5 * np.max(upper - lower), 1.0)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))


def plot_shape_examples(arrays: np.lib.npyio.NpzFile) -> None:
    truth = arrays["truth_cm"]
    examples = farthest_examples(truth[:, -1])
    figure = plt.figure(figsize=(7.15, 6.1))
    legend_handles = None
    for panel, sample in enumerate(examples, start=1):
        axis = figure.add_subplot(2, 2, panel, projection="3d")
        all_points = []
        base = np.zeros((1, 3))
        truth_shape = np.concatenate((base, truth[sample]), axis=0)
        lines = []
        line, = axis.plot(*truth_shape.T, color="#202020", marker="o", ms=2.8,
                          lw=2.0, label="SoRoSim truth")
        lines.append(line)
        all_points.append(truth_shape)
        for _, label, color, prefix in METHODS:
            estimate = np.concatenate(
                (base, arrays[f"{prefix}_estimated_cm"][sample]), axis=0
            )
            line, = axis.plot(*estimate.T, color=color, marker="o", ms=2.2,
                              lw=1.3, label=label)
            lines.append(line)
            all_points.append(estimate)
        if legend_handles is None:
            legend_handles = lines
        equal_3d_axes(axis, np.concatenate(all_points, axis=0))
        axis.text2D(
            0.03,
            0.96,
            f"Case {sample + 1}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
        axis.set_xlabel("X (cm)", labelpad=-1)
        axis.set_ylabel("Y (cm)", labelpad=-1)
        axis.set_zlabel("Z (cm)", labelpad=-1)
        axis.view_init(elev=24, azim=-58)
    figure.legend(
        legend_handles,
        [line.get_label() for line in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncols=4,
        frameon=False,
    )
    figure.subplots_adjust(
        left=0.01,
        right=0.99,
        bottom=0.03,
        top=0.91,
        wspace=0.02,
        hspace=0.08,
    )
    for suffix in ("png", "pdf"):
        figure.savefig(RESULTS / f"sorosim_shape_examples.{suffix}", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    configure_style()
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    arrays = np.load(ARRAYS)
    plot_error_summary(report)
    plot_shape_examples(arrays)
    print(RESULTS / "sorosim_error_summary.png")
    print(RESULTS / "sorosim_shape_examples.png")


if __name__ == "__main__":
    main()
