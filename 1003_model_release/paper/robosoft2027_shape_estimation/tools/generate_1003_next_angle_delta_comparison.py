#!/usr/bin/env python3
"""Plot the 1003 forward-angle-difference token ablation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper/robosoft2027_shape_estimation/figures/1003_next_angle_delta"

COLORS = ["#3569A8", "#7A7A7A", "#E17C35"]
LABELS = ["1003", "Direct / zero feature", "Direct / next-angle feature"]


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save(fig: plt.Figure, stem: str, book: PdfPages) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight")
    book.savefig(fig, bbox_inches="tight")


def bars(ax, categories, values, ylabel, title, fmt="{:.2f}"):
    x = np.arange(len(categories))
    width = 0.24
    ymax = max(max(row) for row in values)
    for index, (label, color, row) in enumerate(zip(LABELS, COLORS, values)):
        positions = x + (index - 1) * width
        plotted = ax.bar(positions, row, width, label=label, color=color)
        for patch, value in zip(plotted, row):
            ax.text(
                patch.get_x() + patch.get_width() / 2,
                value + ymax * 0.025,
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=6.4,
            )
    ax.set_xticks(x, categories)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylim(0, ymax * 1.25)
    ax.grid(axis="y", alpha=0.22)


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    return x, np.arange(1, len(x) + 1) / len(x) * 100.0


def errors_mm(npz: np.lib.npyio.NpzFile, prediction: str) -> np.ndarray:
    return np.linalg.norm(npz[prediction] - npz["truth_cm"], axis=-1) * 10.0


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    forward = [
        read_json(ROOT / "reports/unfiltered_from_filtered_best/forward_benchmark.json"),
        read_json(ROOT / "reports/report1_forward_benchmark.json"),
        read_json(ROOT / "reports/1003_next_angle_delta_unfiltered_direct/forward_benchmark.json"),
    ]
    physical = [
        read_json(ROOT / "reports/unfiltered_from_filtered_best/physical_state_estimation.json"),
        read_json(ROOT / "reports/report1_real_state_estimation.json"),
        read_json(ROOT / "reports/1003_next_angle_delta_unfiltered_direct/physical_state_estimation.json"),
    ]
    simulation = [
        read_json(ROOT / "reports/unfiltered_from_filtered_best/simulation_state_estimation.json"),
        read_json(ROOT / "reports/report1_mujoco_state_estimation.json"),
        read_json(ROOT / "reports/1003_next_angle_delta_unfiltered_direct/simulation_state_estimation.json"),
    ]
    fm = [item["models"]["Transformer"] for item in forward]
    pm = [item["methods"]["Transformer"] for item in physical]
    sm = [item["methods"]["Transformer"] for item in simulation]

    OUT.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT / "1003_next_angle_delta_all_figures.pdf") as book:
        fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.0))
        bars(
            axes[0, 0],
            ["Mean", "P90"],
            [
                [m["metrics"]["euclidean_all_disks_mm"][key] for key in ("mean", "p90")]
                for m in fm
            ],
            "Position error (mm)",
            "(a) Held-out PCS forward",
        )
        bars(
            axes[0, 1],
            ["Mean", "P90"],
            [
                [m["shape"]["all_disks_error_mm"][key] for key in ("mean", "p90")]
                for m in pm
            ],
            "Position error (mm)",
            "(b) Physical shape estimation",
        )
        bars(
            axes[1, 0],
            ["Mean", "P90"],
            [
                [m["shape"]["all_disks_error_mm"][key] for key in ("mean", "p90")]
                for m in sm
            ],
            "Position error (mm)",
            "(c) MuJoCo shape estimation",
        )
        bars(
            axes[1, 1],
            ["Forward", "Physical", "MuJoCo"],
            [
                [
                    fm[index]["metrics"]["orientation_error_deg"]["mean"],
                    pm[index]["orientation_error_deg"]["mean"],
                    sm[index]["orientation_error_deg"]["mean"],
                ]
                for index in range(3)
            ],
            "Mean direction error (deg)",
            "(d) Terminal-direction accuracy",
        )
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        save(fig, "next_angle_delta_summary", book)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45))
        disks = np.arange(1, 11)
        panels = [
            ([m["metrics"]["per_disk_mean_mm"] for m in fm], "(a) Held-out PCS forward"),
            ([m["shape"]["per_disk_mean_error_mm"] for m in pm], "(b) Physical estimation"),
            ([m["shape"]["per_disk_mean_error_mm"] for m in sm], "(c) MuJoCo estimation"),
        ]
        markers = ["o", "^", "s"]
        for ax, (rows, title) in zip(axes, panels):
            for label, color, marker, row in zip(LABELS, COLORS, markers, rows):
                ax.plot(disks, row, marker=marker, color=color, lw=1.35, ms=2.8, label=label)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlabel("Disk index")
            ax.set_xticks([1, 3, 5, 7, 9, 10])
            ax.grid(alpha=0.22)
        axes[0].set_ylabel("Mean position error (mm)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        save(fig, "next_angle_delta_diskwise", book)
        plt.close(fig)

        paths = [
            (
                ROOT / "reports/unfiltered_from_filtered_best/forward_predictions.npz",
                ROOT / "reports/report1_forward_predictions.npz",
                ROOT / "reports/1003_next_angle_delta_unfiltered_direct/forward_predictions.npz",
            ),
            (
                ROOT / "reports/unfiltered_from_filtered_best/physical_state_estimation.npz",
                ROOT / "reports/report1_real_state_estimation.npz",
                ROOT / "reports/1003_next_angle_delta_unfiltered_direct/physical_state_estimation.npz",
            ),
            (
                ROOT / "reports/unfiltered_from_filtered_best/simulation_state_estimation.npz",
                ROOT / "reports/report1_mujoco_state_estimation.npz",
                ROOT / "reports/1003_next_angle_delta_unfiltered_direct/simulation_state_estimation.npz",
            ),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45), sharey=True)
        titles = ["(a) Held-out PCS forward", "(b) Physical estimation", "(c) MuJoCo estimation"]
        limits = [5, 10, 15]
        for panel_index, (ax, group, title, limit) in enumerate(zip(axes, paths, titles, limits)):
            for label, color, path in zip(LABELS, COLORS, group):
                z = np.load(path)
                key = "transformer_cm" if panel_index == 0 else "transformer_estimated_cm"
                values = errors_mm(z, key)
                if panel_index > 0:
                    values = values.mean(axis=1)
                x, y = ecdf(values)
                ax.plot(x, y, color=color, lw=1.45, label=label)
            ax.set_xlim(0, limit)
            ax.set_ylim(0, 100.5)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlabel("Position error (mm)")
            ax.grid(alpha=0.22)
        axes[0].set_ylabel("Cumulative fraction (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        save(fig, "next_angle_delta_error_cdf", book)
        plt.close(fig)

        paired = read_json(ROOT / "reports/1003_next_angle_delta_direct_token_ablation.json")
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.0))
        position_effects = [
            ("Forward RMSE", paired["forward"]["coordinate_rmse_difference_mm"], paired["forward"]["coordinate_rmse_difference_95ci_mm"]),
            ("Physical mean", paired["physical_shape"]["mean_error_difference_mm"], paired["physical_shape"]["mean_error_difference_95ci_mm"]),
            ("Physical P90", paired["physical_shape"]["p90_error_difference_mm"], paired["physical_shape"]["p90_error_difference_95ci_mm"]),
            ("MuJoCo mean", paired["simulation_shape"]["mean_error_difference_mm"], paired["simulation_shape"]["mean_error_difference_95ci_mm"]),
            ("MuJoCo P90", paired["simulation_shape"]["p90_error_difference_mm"], paired["simulation_shape"]["p90_error_difference_95ci_mm"]),
        ]
        direction_effects = [
            ("Physical mean", paired["physical_direction_deg"]["mean_difference"], paired["physical_direction_deg"]["mean_difference_95ci"]),
            ("Physical P90", paired["physical_direction_deg"]["p90_difference"], paired["physical_direction_deg"]["p90_difference_95ci"]),
            ("MuJoCo mean", paired["simulation_direction_deg"]["mean_difference"], paired["simulation_direction_deg"]["mean_difference_95ci"]),
            ("MuJoCo P90", paired["simulation_direction_deg"]["p90_difference"], paired["simulation_direction_deg"]["p90_difference_95ci"]),
        ]
        for ax, effects, xlabel, title in (
            (axes[0], position_effects, "Difference (mm)", "(a) Shape effect"),
            (axes[1], direction_effects, "Difference (deg)", "(b) Direction effect"),
        ):
            ypos = np.arange(len(effects))[::-1]
            for y, (label, value, ci) in zip(ypos, effects):
                color = "#2A9D8F" if value < 0 else "#C44536"
                ax.errorbar(
                    value,
                    y,
                    xerr=[[value - ci[0]], [ci[1] - value]],
                    fmt="o",
                    color=color,
                    ecolor=color,
                    capsize=3,
                    ms=4,
                )
            ax.axvline(0, color="#666666", ls="--", lw=1)
            ax.set_yticks(ypos, [row[0] for row in effects])
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.grid(axis="x", alpha=0.22)
        fig.suptitle("Next-angle feature minus matched direct zero-feature baseline (95% CI)", fontsize=9, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save(fig, "next_angle_delta_paired_effect", book)
        plt.close(fig)

        history_zero = read_json(ROOT / "models/compact_0930_d192_l6_ff576_unfiltered/training_history.json")
        history_next = read_json(ROOT / "models/1003_next_angle_delta_unfiltered_direct/training_history.json")
        metrics_zero = read_json(ROOT / "models/compact_0930_d192_l6_ff576_unfiltered/test_metrics.json")
        metrics_next = read_json(ROOT / "models/1003_next_angle_delta_unfiltered_direct/test_metrics.json")
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65))
        for history, label, color in (
            (history_zero, LABELS[1], COLORS[1]),
            (history_next, LABELS[2], COLORS[2]),
        ):
            axes[0].plot(
                [row["epoch"] for row in history],
                [row["validation_loss"] for row in history],
                color=color,
                lw=1.2,
                label=label,
            )
        axes[0].set_yscale("log")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Validation loss (log scale)")
        axes[0].set_title("(a) Matched direct training", loc="left", fontweight="bold")
        axes[0].grid(alpha=0.22)
        axes[0].legend(frameon=False, fontsize=7)

        training_minutes = [
            metrics_zero["training"]["training_seconds"] / 60,
            metrics_next["training"]["training_seconds"] / 60,
        ]
        plotted = axes[1].bar(["Zero feature", "Next-angle feature"], training_minutes, color=COLORS[1:])
        axes[1].set_ylabel("Training time (min)")
        axes[1].set_title("(b) Equal parameter and training budget", loc="left", fontweight="bold")
        axes[1].set_ylim(0, max(training_minutes) * 1.18)
        axes[1].grid(axis="y", alpha=0.22)
        for patch, value in zip(plotted, training_minutes):
            axes[1].text(patch.get_x() + patch.get_width() / 2, value + 0.5, f"{value:.1f}", ha="center")
        fig.tight_layout()
        save(fig, "next_angle_delta_training", book)
        plt.close(fig)

    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
