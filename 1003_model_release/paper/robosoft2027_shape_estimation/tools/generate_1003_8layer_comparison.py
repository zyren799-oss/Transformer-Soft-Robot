#!/usr/bin/env python3
"""Generate the fixed-protocol comparison between the 6- and 8-layer 1003 models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper/robosoft2027_shape_estimation/figures/1003_8layer_comparison"

SIX_REPORT = ROOT / "reports/unfiltered_from_filtered_best"
EIGHT_REPORT = ROOT / "reports/1003_8layer"
SIX_MODEL = ROOT / "models/compact_0930_d192_l6_ff576_unfiltered_from_filtered_best"
EIGHT_MODEL = ROOT / "models/1003_8layer"

BLUE = "#3569A8"
ORANGE = "#E17C35"
GREEN = "#2A9D8F"
RED = "#C44536"
GRAY = "#666666"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_figure(fig: plt.Figure, stem: str, book: PdfPages) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight")
    book.savefig(fig, bbox_inches="tight")


def grouped_bars(ax, labels, six, eight, ylabel, title, fmt="{:.2f}"):
    x = np.arange(len(labels))
    width = 0.35
    bars_a = ax.bar(x - width / 2, six, width, color=BLUE, label="6 layers (1003)")
    bars_b = ax.bar(x + width / 2, eight, width, color=ORANGE, label="8 layers")
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ymax = max(max(six), max(eight))
    ax.set_ylim(0, ymax * 1.22 if ymax else 1)
    for bars in (bars_a, bars_b):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + ymax * 0.025,
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=7.2,
            )


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float).ravel())
    y = np.arange(1, x.size + 1, dtype=float) / x.size
    return x, y


def all_disk_errors_mm(npz: np.lib.npyio.NpzFile, prediction_key: str) -> np.ndarray:
    return np.linalg.norm(npz[prediction_key] - npz["truth_cm"], axis=-1) * 10.0


def per_case_errors_mm(npz: np.lib.npyio.NpzFile, prediction_key: str) -> np.ndarray:
    return all_disk_errors_mm(npz, prediction_key).mean(axis=1)


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    f6 = load_json(SIX_REPORT / "forward_benchmark.json")
    f8 = load_json(EIGHT_REPORT / "forward_benchmark.json")
    p6 = load_json(SIX_REPORT / "physical_state_estimation.json")
    p8 = load_json(EIGHT_REPORT / "physical_state_estimation.json")
    s6 = load_json(SIX_REPORT / "simulation_state_estimation.json")
    s8 = load_json(EIGHT_REPORT / "simulation_state_estimation.json")
    paired = load_json(ROOT / "reports/1003_8layer_paired_comparison.json")
    tm6 = load_json(SIX_MODEL / "test_metrics.json")
    tm8 = load_json(EIGHT_MODEL / "test_metrics.json")

    fm6 = f6["models"]["Transformer"]
    fm8 = f8["models"]["Transformer"]
    pm6 = p6["methods"]["Transformer"]
    pm8 = p8["methods"]["Transformer"]
    sm6 = s6["methods"]["Transformer"]
    sm8 = s8["methods"]["Transformer"]

    multipage_path = OUT / "1003_6layer_vs_8layer_all_figures.pdf"
    OUT.mkdir(parents=True, exist_ok=True)
    with PdfPages(multipage_path) as book:
        # Figure 1: headline accuracy and resource comparison.
        fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.05))
        grouped_bars(
            axes[0, 0],
            ["Mean", "P90"],
            [
                fm6["metrics"]["euclidean_all_disks_mm"]["mean"],
                fm6["metrics"]["euclidean_all_disks_mm"]["p90"],
            ],
            [
                fm8["metrics"]["euclidean_all_disks_mm"]["mean"],
                fm8["metrics"]["euclidean_all_disks_mm"]["p90"],
            ],
            "Position error (mm)",
            "(a) Held-out PCS forward prediction",
        )
        grouped_bars(
            axes[0, 1],
            ["Mean", "P90"],
            [
                pm6["shape"]["all_disks_error_mm"]["mean"],
                pm6["shape"]["all_disks_error_mm"]["p90"],
            ],
            [
                pm8["shape"]["all_disks_error_mm"]["mean"],
                pm8["shape"]["all_disks_error_mm"]["p90"],
            ],
            "Position error (mm)",
            "(b) Physical shape estimation",
        )
        grouped_bars(
            axes[1, 0],
            ["Mean", "P90"],
            [
                sm6["shape"]["all_disks_error_mm"]["mean"],
                sm6["shape"]["all_disks_error_mm"]["p90"],
            ],
            [
                sm8["shape"]["all_disks_error_mm"]["mean"],
                sm8["shape"]["all_disks_error_mm"]["p90"],
            ],
            "Position error (mm)",
            "(c) MuJoCo shape estimation",
        )
        grouped_bars(
            axes[1, 1],
            ["Forward", "Physical", "MuJoCo"],
            [
                fm6["metrics"]["orientation_error_deg"]["mean"],
                pm6["orientation_error_deg"]["mean"],
                sm6["orientation_error_deg"]["mean"],
            ],
            [
                fm8["metrics"]["orientation_error_deg"]["mean"],
                pm8["orientation_error_deg"]["mean"],
                sm8["orientation_error_deg"]["mean"],
            ],
            "Mean direction error (deg)",
            "(d) Terminal-direction accuracy",
        )
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.015))
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        save_figure(fig, "six_vs_eight_layer_summary", book)
        plt.close(fig)

        # Figure 2: diskwise behavior on every test domain.
        fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45), sharex=True)
        disks = np.arange(1, 11)
        panels = [
            (
                fm6["metrics"]["per_disk_mean_mm"],
                fm8["metrics"]["per_disk_mean_mm"],
                "(a) Held-out PCS forward",
            ),
            (
                pm6["shape"]["per_disk_mean_error_mm"],
                pm8["shape"]["per_disk_mean_error_mm"],
                "(b) Physical estimation",
            ),
            (
                sm6["shape"]["per_disk_mean_error_mm"],
                sm8["shape"]["per_disk_mean_error_mm"],
                "(c) MuJoCo estimation",
            ),
        ]
        for ax, (y6, y8, title) in zip(axes, panels):
            ax.plot(disks, y6, "o-", color=BLUE, lw=1.55, ms=3.2, label="6 layers (1003)")
            ax.plot(disks, y8, "s-", color=ORANGE, lw=1.55, ms=3.0, label="8 layers")
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlabel("Disk index")
            ax.set_xticks([1, 3, 5, 7, 9, 10])
            ax.grid(alpha=0.22)
        axes[0].set_ylabel("Mean position error (mm)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        save_figure(fig, "six_vs_eight_layer_diskwise", book)
        plt.close(fig)

        # Figure 3: empirical error distributions under the fixed test protocol.
        zf6 = np.load(SIX_REPORT / "forward_predictions.npz")
        zf8 = np.load(EIGHT_REPORT / "forward_predictions.npz")
        zp6 = np.load(SIX_REPORT / "physical_state_estimation.npz")
        zp8 = np.load(EIGHT_REPORT / "physical_state_estimation.npz")
        zs6 = np.load(SIX_REPORT / "simulation_state_estimation.npz")
        zs8 = np.load(EIGHT_REPORT / "simulation_state_estimation.npz")
        distributions = [
            (
                all_disk_errors_mm(zf6, "transformer_cm").ravel(),
                all_disk_errors_mm(zf8, "transformer_cm").ravel(),
                "(a) Held-out PCS forward",
                5.0,
            ),
            (
                per_case_errors_mm(zp6, "transformer_estimated_cm"),
                per_case_errors_mm(zp8, "transformer_estimated_cm"),
                "(b) Physical estimation",
                10.0,
            ),
            (
                per_case_errors_mm(zs6, "transformer_estimated_cm"),
                per_case_errors_mm(zs8, "transformer_estimated_cm"),
                "(c) MuJoCo estimation",
                15.0,
            ),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45), sharey=True)
        for ax, (v6, v8, title, xmax) in zip(axes, distributions):
            for values, color, label in ((v6, BLUE, "6 layers (1003)"), (v8, ORANGE, "8 layers")):
                x, y = ecdf(values)
                ax.plot(x, y * 100.0, color=color, lw=1.7, label=label)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, 100.5)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlabel("Position error (mm)")
            ax.grid(alpha=0.22)
        axes[0].set_ylabel("Cumulative fraction (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        save_figure(fig, "six_vs_eight_layer_error_cdf", book)
        plt.close(fig)

        # Figure 4: paired bootstrap effects and computational cost.
        effects = [
            ("Forward RMSE", paired["forward"]["coordinate_rmse_difference_mm"], paired["forward"]["coordinate_rmse_difference_95ci_mm"]),
            ("Physical mean", paired["physical_shape"]["mean_error_difference_mm"], paired["physical_shape"]["mean_error_difference_95ci_mm"]),
            ("Physical P90", paired["physical_shape"]["p90_error_difference_mm"], paired["physical_shape"]["p90_error_difference_95ci_mm"]),
            ("MuJoCo mean", paired["simulation_shape"]["mean_error_difference_mm"], paired["simulation_shape"]["mean_error_difference_95ci_mm"]),
            ("MuJoCo P90", paired["simulation_shape"]["p90_error_difference_mm"], paired["simulation_shape"]["p90_error_difference_95ci_mm"]),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.05), gridspec_kw={"width_ratios": [1.35, 1]})
        ax = axes[0]
        ypos = np.arange(len(effects))[::-1]
        for y, (label, value, ci) in zip(ypos, effects):
            color = GREEN if value < 0 else RED
            ax.errorbar(
                value,
                y,
                xerr=[[value - ci[0]], [ci[1] - value]],
                fmt="o",
                color=color,
                ecolor=color,
                capsize=3,
                ms=4.5,
            )
        ax.axvline(0, color=GRAY, lw=1, ls="--")
        ax.set_yticks(ypos, [item[0] for item in effects])
        ax.set_xlabel("Paired difference: 8 layers - 6 layers (mm)")
        ax.set_title("(a) Bootstrap effect (95% CI)", loc="left", fontweight="bold")
        ax.grid(axis="x", alpha=0.22)
        ax.text(0.02, -0.24, "Negative favors 8 layers", transform=ax.transAxes, color=GREEN, fontsize=7.5)

        ax = axes[1]
        labels = ["Parameters", "Forward", "Physical", "MuJoCo"]
        six_cost = [
            tm6["parameter_count"] / 1e6,
            fm6["timing"]["median_latency_ms"],
            pm6["runtime_ms_per_case"],
            sm6["runtime_ms_per_case"],
        ]
        eight_cost = [
            tm8["parameter_count"] / 1e6,
            fm8["timing"]["median_latency_ms"],
            pm8["runtime_ms_per_case"],
            sm8["runtime_ms_per_case"],
        ]
        relative = (np.asarray(eight_cost) / np.asarray(six_cost) - 1.0) * 100.0
        bars = ax.bar(np.arange(4), relative, color=[ORANGE] * 4, width=0.62)
        ax.axhline(0, color=GRAY, lw=0.9)
        ax.set_xticks(np.arange(4), labels)
        ax.set_ylabel("Increase over 6-layer model (%)")
        ax.set_title("(b) Model and runtime cost", loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.22)
        for bar, value in zip(bars, relative):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"+{value:.1f}%", ha="center", va="bottom", fontsize=7.5)
        fig.tight_layout()
        save_figure(fig, "six_vs_eight_layer_paired_effect_and_cost", book)
        plt.close(fig)

        # Figure 5: fine-tuning validation loss and total training time.
        hist6 = load_json(SIX_MODEL / "training_history.json")
        hist8 = load_json(EIGHT_MODEL / "training_history.json")
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65))
        axes[0].plot([r["epoch"] for r in hist6], [r["validation_loss"] for r in hist6], color=BLUE, lw=1.4, label="6 layers (1003)")
        axes[0].plot([r["epoch"] for r in hist8], [r["validation_loss"] for r in hist8], color=ORANGE, lw=1.4, label="8 layers")
        axes[0].scatter(tm6["training"]["best_epoch"], tm6["training"]["best_validation_loss"], color=BLUE, s=22, zorder=3)
        axes[0].scatter(tm8["training"]["best_epoch"], tm8["training"]["best_validation_loss"], color=ORANGE, s=22, zorder=3)
        axes[0].set_xlabel("Fine-tuning epoch")
        axes[0].set_ylabel("Validation loss")
        axes[0].set_title("(a) Complete-data fine-tuning", loc="left", fontweight="bold")
        axes[0].grid(alpha=0.22)
        axes[0].legend(frameon=False)

        filtered6 = load_json(ROOT / "models/compact_0930_d192_l6_ff576/test_metrics.json")
        filtered8 = load_json(ROOT / "models/1003_8layer_filtered/test_metrics.json")
        train_minutes = [
            (filtered6["training"]["training_seconds"] + tm6["training"]["training_seconds"]) / 60.0,
            (filtered8["training"]["training_seconds"] + tm8["training"]["training_seconds"]) / 60.0,
        ]
        bars = axes[1].bar(["6 layers\n(1003)", "8 layers"], train_minutes, color=[BLUE, ORANGE], width=0.55)
        axes[1].set_ylabel("Two-stage training time (min)")
        axes[1].set_title("(b) End-to-end training cost", loc="left", fontweight="bold")
        axes[1].grid(axis="y", alpha=0.22)
        for bar, value in zip(bars, train_minutes):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value + 1.0, f"{value:.1f}", ha="center", va="bottom")
        axes[1].set_ylim(0, max(train_minutes) * 1.18)
        fig.tight_layout()
        save_figure(fig, "six_vs_eight_layer_training", book)
        plt.close(fig)

    print(f"Wrote figures to {OUT}")
    print(f"Wrote combined PDF to {multipage_path}")


if __name__ == "__main__":
    main()
