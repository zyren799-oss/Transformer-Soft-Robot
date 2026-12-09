#!/usr/bin/env python3
"""Generate additional ablation and distribution figures for the 1003 model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIGURE_ROOT = PAPER_ROOT / "figures/1003"
REPORT_ROOT = PROJECT_ROOT / "reports"
MODEL_ROOT = PROJECT_ROOT / "models"

COLORS = {
    "filtered": "#009E73",
    "report1": "#6C757D",
    "model1003": "#0072B2",
    "mlp": "#D55E00",
    "physics": "#6C757D",
    "dark": "#20262E",
}

STRATEGIES = (
    ("Filtered", COLORS["filtered"]),
    ("Unfiltered\nfrom scratch", COLORS["report1"]),
    ("1003", COLORS["model1003"]),
)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 6.6,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.6,
            "xtick.labelsize": 5.6,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.6,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.015,
        }
    )


def save(figure: plt.Figure, stem: str) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_ROOT / f"{stem}.pdf")
    figure.savefig(FIGURE_ROOT / f"{stem}.png", dpi=400)
    plt.close(figure)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def strategy_reports() -> dict[str, dict[str, dict]]:
    return {
        "Filtered": {
            "forward": load_json(REPORT_ROOT / "filtered/forward_benchmark.json"),
            "physical": load_json(
                REPORT_ROOT / "filtered/physical_state_estimation.json"
            ),
            "simulation": load_json(
                REPORT_ROOT / "filtered/simulation_state_estimation.json"
            ),
        },
        "Unfiltered\nfrom scratch": {
            "forward": load_json(REPORT_ROOT / "report1_forward_benchmark.json"),
            "physical": load_json(
                REPORT_ROOT / "report1_real_state_estimation.json"
            ),
            "simulation": load_json(
                REPORT_ROOT / "report1_mujoco_state_estimation.json"
            ),
        },
        "1003": {
            "forward": load_json(
                REPORT_ROOT / "unfiltered_from_filtered_best/forward_benchmark.json"
            ),
            "physical": load_json(
                REPORT_ROOT
                / "unfiltered_from_filtered_best/physical_state_estimation.json"
            ),
            "simulation": load_json(
                REPORT_ROOT
                / "unfiltered_from_filtered_best/simulation_state_estimation.json"
            ),
        },
    }


def label_bars(axis: plt.Axes, bars, maximum: float, precision: int = 2) -> None:
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + maximum * 0.025,
            f"{value:.{precision}f}",
            ha="center",
            va="bottom",
            fontsize=5.0,
        )


def three_strategy_summary(reports: dict[str, dict[str, dict]]) -> None:
    figure = plt.figure(figsize=(3.45, 3.42))
    grid = figure.add_gridspec(
        2,
        2,
        left=0.13,
        right=0.985,
        top=0.96,
        bottom=0.14,
        wspace=0.45,
        hspace=0.65,
    )
    axes = [figure.add_subplot(grid[row, col]) for row in range(2) for col in range(2)]
    labels = [name for name, _ in STRATEGIES]
    colors = [color for _, color in STRATEGIES]
    x = np.arange(3)

    forward_rmse = np.asarray(
        [
            reports[name]["forward"]["models"]["Transformer"]["metrics"][
                "coordinate_rmse_mm"
            ]
            for name in labels
        ]
    )
    bars = axes[0].bar(x, forward_rmse, width=0.64, color=colors)
    axes[0].set_xticks(x, labels, rotation=0)
    axes[0].set_ylabel("RMSE (mm)")
    axes[0].set_title("(a) Forward coordinate error")
    axes[0].set_ylim(0, forward_rmse.max() * 1.25)
    label_bars(axes[0], bars, forward_rmse.max(), 2)

    forward_orientation = np.asarray(
        [
            reports[name]["forward"]["models"]["Transformer"]["metrics"][
                "orientation_error_deg"
            ]["mean"]
            for name in labels
        ]
    )
    bars = axes[1].bar(x, forward_orientation, width=0.64, color=colors)
    axes[1].set_xticks(x, labels, rotation=0)
    axes[1].set_ylabel("Mean error (deg)")
    axes[1].set_title("(b) Forward orientation error")
    axes[1].set_ylim(0, forward_orientation.max() * 1.25)
    label_bars(axes[1], bars, forward_orientation.max(), 2)

    width = 0.34
    for axis, population, title in (
        (axes[2], "physical", "(c) Physical state estimation"),
        (axes[3], "simulation", "(d) MuJoCo state estimation"),
    ):
        mean = np.asarray(
            [
                reports[name][population]["methods"]["Transformer"]["shape"][
                    "all_disks_error_mm"
                ]["mean"]
                for name in labels
            ]
        )
        p90 = np.asarray(
            [
                reports[name][population]["methods"]["Transformer"]["shape"][
                    "all_disks_error_mm"
                ]["p90"]
                for name in labels
            ]
        )
        axis.bar(x - width / 2, mean, width, color=colors, label="Mean")
        axis.bar(
            x + width / 2,
            p90,
            width,
            color=colors,
            alpha=0.45,
            hatch="//",
            label="P90",
        )
        axis.set_xticks(x, labels, rotation=0)
        axis.set_ylabel("Shape error (mm)")
        axis.set_title(title)
        axis.set_ylim(0, p90.max() * 1.30)
        axis.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.0)

    for axis in axes:
        axis.grid(axis="y", alpha=0.20, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, "training_strategy_comparison")


def strategy_diskwise_comparison(reports: dict[str, dict[str, dict]]) -> None:
    labels = [name for name, _ in STRATEGIES]
    colors = [color for _, color in STRATEGIES]
    disks = np.arange(1, 12)

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(3.45, 3.25),
        gridspec_kw={"left": 0.14, "right": 0.985, "top": 0.96, "bottom": 0.12, "hspace": 0.50},
    )
    for name, color in zip(labels, colors):
        metrics = reports[name]["forward"]["models"]["Transformer"]["metrics"]
        mean = np.concatenate([[0.0], np.asarray(metrics["per_disk_mean_mm"])])
        p90 = np.concatenate([[0.0], np.asarray(metrics["per_disk_p90_mm"])])
        axes[0].plot(disks, mean, "-o", color=color, markersize=2.4, label=name.replace("\n", " "))
        axes[1].plot(disks, p90, "-o", color=color, markersize=2.4, label=name.replace("\n", " "))
    for axis, title, ylabel in (
        (axes[0], "(a) Mean disk error", "Mean error (mm)"),
        (axes[1], "(b) P90 disk error", "P90 error (mm)"),
    ):
        axis.set_xlim(0.7, 11.3)
        axis.set_xticks(disks)
        axis.set_xlabel("Disk index")
        axis.set_ylabel(ylabel)
        axis.set_title(title, pad=2)
        axis.grid(alpha=0.20, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, ncol=1, loc="upper left", handlelength=1.5)
    save(figure, "training_strategy_diskwise_forward_error")


def state_diskwise_strategy_comparison(reports: dict[str, dict[str, dict]]) -> None:
    labels = [name for name, _ in STRATEGIES]
    colors = [color for _, color in STRATEGIES]
    disks = np.arange(1, 12)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(3.45, 3.25),
        gridspec_kw={"left": 0.14, "right": 0.985, "top": 0.96, "bottom": 0.12, "hspace": 0.50},
    )
    for axis, population, title in (
        (axes[0], "physical", "(a) Physical captures"),
        (axes[1], "simulation", "(b) Independent MuJoCo cases"),
    ):
        for name, color in zip(labels, colors):
            values = reports[name][population]["methods"]["Transformer"]["shape"][
                "per_disk_mean_error_mm"
            ]
            values = np.concatenate([[0.0], np.asarray(values)])
            axis.plot(
                disks,
                values,
                "-o",
                color=color,
                markersize=2.4,
                label=name.replace("\n", " "),
            )
        axis.set_xlim(0.7, 11.3)
        axis.set_xticks(disks)
        axis.set_xlabel("Disk index")
        axis.set_ylabel("Mean error (mm)")
        axis.set_title(title, pad=2)
        axis.grid(alpha=0.20, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, ncol=1, loc="upper left", handlelength=1.5)
    save(figure, "training_strategy_diskwise_state_estimation")


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float).reshape(-1))
    y = np.arange(1, len(x) + 1, dtype=float) / len(x)
    return x, y


def state_error_cdfs() -> None:
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(3.45, 1.72),
        gridspec_kw={"left": 0.14, "right": 0.985, "top": 0.91, "bottom": 0.24, "wspace": 0.43},
    )
    for axis, population, title in (
        (axes[0], "physical", "(a) Physical captures"),
        (axes[1], "simulation", "(b) MuJoCo cases"),
    ):
        arrays = np.load(
            REPORT_ROOT
            / f"unfiltered_from_filtered_best/{population}_state_estimation.npz"
        )
        truth = np.asarray(arrays["truth_cm"])
        series = (
            (
                "Ours",
                np.linalg.norm(arrays["transformer_estimated_cm"] - truth, axis=2) * 10.0,
                COLORS["model1003"],
            ),
            (
                "MLP",
                np.linalg.norm(arrays["mlp_estimated_cm"] - truth, axis=2) * 10.0,
                COLORS["mlp"],
            ),
            (
                "Physics model",
                np.linalg.norm(arrays["physics_estimated_cm"] - truth, axis=2) * 10.0,
                COLORS["physics"],
            ),
        )
        for label, values, color in series:
            x, y = empirical_cdf(values)
            axis.plot(x, y, color=color, linewidth=1.1, label=label)
        axis.axvline(5.4, color=COLORS["dark"], linewidth=0.65, linestyle=(0, (2.5, 2)))
        axis.set_xlabel("Disk error (mm)")
        axis.set_ylabel("Cumulative fraction")
        axis.set_ylim(0, 1.01)
        axis.set_title(title, pad=2)
        axis.grid(alpha=0.20, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="lower right", handlelength=1.4)
    save(figure, "state_estimation_error_cdf")


def orientation_comparison() -> None:
    paths = {
        "physical": REPORT_ROOT
        / "unfiltered_from_filtered_best/physical_state_estimation.json",
        "simulation": REPORT_ROOT
        / "unfiltered_from_filtered_best/simulation_state_estimation.json",
    }
    methods = ("Transformer", "MLP", "Physics Model")
    labels = ("Ours", "MLP", "Physics\nmodel")
    colors = (COLORS["model1003"], COLORS["mlp"], COLORS["physics"])
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(3.45, 1.78),
        gridspec_kw={"left": 0.14, "right": 0.985, "top": 0.90, "bottom": 0.28, "wspace": 0.44},
    )
    width = 0.34
    x = np.arange(3)
    for axis, population, title in (
        (axes[0], "physical", "(a) Physical captures"),
        (axes[1], "simulation", "(b) MuJoCo cases"),
    ):
        report = load_json(paths[population])
        mean = np.asarray(
            [report["methods"][name]["orientation_error_deg"]["mean"] for name in methods]
        )
        p90 = np.asarray(
            [report["methods"][name]["orientation_error_deg"]["p90"] for name in methods]
        )
        axis.bar(x - width / 2, mean, width, color=colors, label="Mean")
        axis.bar(x + width / 2, p90, width, color=colors, alpha=0.45, hatch="//", label="P90")
        axis.set_xticks(x, labels, rotation=0)
        axis.set_ylabel("Direction error (deg)")
        axis.set_title(title, pad=2)
        axis.set_ylim(0, p90.max() * 1.30)
        axis.grid(axis="y", alpha=0.20, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.0)
    save(figure, "state_estimation_orientation_comparison")


def training_curve() -> None:
    history = load_json(
        MODEL_ROOT
        / "compact_0930_d192_l6_ff576_unfiltered_from_filtered_best/training_history.json"
    )
    metrics = load_json(
        MODEL_ROOT
        / "compact_0930_d192_l6_ff576_unfiltered_from_filtered_best/test_metrics.json"
    )
    epochs = np.asarray([row["epoch"] for row in history])
    train = np.asarray([row["train_loss"] for row in history])
    validation = np.asarray([row["validation_loss"] for row in history])
    learning_rate = np.asarray([row["learning_rate"] for row in history])
    initial = float(metrics["training"]["initial_validation_loss"])
    best_epoch = int(metrics["training"]["best_epoch"])
    best_value = float(metrics["training"]["best_validation_loss"])

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(3.45, 1.62),
        gridspec_kw={"left": 0.14, "right": 0.985, "top": 0.90, "bottom": 0.25, "wspace": 0.43},
    )
    axes[0].plot(epochs, train, color=COLORS["model1003"], linewidth=1.0)
    axes[0].set_xlabel("Fine-tuning epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].set_title("(a) Complete-data objective")

    axes[1].plot(
        np.concatenate([[0], epochs]),
        np.concatenate([[initial], validation]),
        color=COLORS["model1003"],
        linewidth=0.9,
    )
    axes[1].scatter([best_epoch], [best_value], color=COLORS["filtered"], s=12, zorder=3, label=f"Best: epoch {best_epoch}")
    axes[1].set_xlabel("Fine-tuning epoch")
    axes[1].set_ylabel("Validation loss")
    axes[1].set_title("(b) Fixed validation set")
    axes[1].legend(frameon=False, loc="upper right", handlelength=1.0)
    for axis in axes:
        axis.grid(alpha=0.20, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, "fine_tuning_convergence")

    schedule = {
        "epochs": epochs.tolist(),
        "learning_rate": learning_rate.tolist(),
        "initial_validation_loss": initial,
        "best_epoch": best_epoch,
        "best_validation_loss": best_value,
    }
    (FIGURE_ROOT / "fine_tuning_convergence_data.json").write_text(
        json.dumps(schedule, indent=2), encoding="utf-8"
    )


def paired_effect_confidence_intervals() -> None:
    report = load_json(REPORT_ROOT / "1003_paired_model_comparison.json")
    categories = (
        "Forward RMSE",
        "Physical mean",
        "Physical P90",
        "MuJoCo mean",
        "MuJoCo P90",
    )
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(3.45, 3.10),
        gridspec_kw={
            "left": 0.34,
            "right": 0.97,
            "top": 0.96,
            "bottom": 0.13,
            "hspace": 0.53,
        },
    )
    for axis, key, title in (
        (axes[0], "model1003_vs_filtered_best", "(a) 1003 minus filtered model"),
        (axes[1], "model1003_vs_report1", "(b) 1003 minus unfiltered-from-scratch"),
    ):
        comparison = report["comparisons"][key]
        estimates = np.asarray(
            [
                comparison["forward"]["coordinate_rmse_difference_mm"],
                comparison["physical"]["mean_error_difference_mm"],
                comparison["physical"]["p90_error_difference_mm"],
                comparison["simulation"]["mean_error_difference_mm"],
                comparison["simulation"]["p90_error_difference_mm"],
            ]
        )
        intervals = np.asarray(
            [
                comparison["forward"]["coordinate_rmse_difference_95ci_mm"],
                comparison["physical"]["mean_error_difference_95ci_mm"],
                comparison["physical"]["p90_error_difference_95ci_mm"],
                comparison["simulation"]["mean_error_difference_95ci_mm"],
                comparison["simulation"]["p90_error_difference_95ci_mm"],
            ]
        )
        y = np.arange(len(categories))
        errors = np.vstack(
            [estimates - intervals[:, 0], intervals[:, 1] - estimates]
        )
        axis.errorbar(
            estimates,
            y,
            xerr=errors,
            fmt="o",
            color=COLORS["model1003"],
            ecolor=COLORS["model1003"],
            markersize=3.2,
            linewidth=0.9,
            capsize=2.0,
        )
        axis.axvline(0.0, color=COLORS["dark"], linewidth=0.7)
        axis.set_yticks(y, categories)
        axis.invert_yaxis()
        axis.set_xlabel("Error difference (mm; negative favors 1003)")
        axis.set_title(title, pad=2)
        axis.grid(axis="x", alpha=0.20, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, "paired_model_effects_95ci")


def main() -> None:
    configure_style()
    reports = strategy_reports()
    three_strategy_summary(reports)
    strategy_diskwise_comparison(reports)
    state_diskwise_strategy_comparison(reports)
    state_error_cdfs()
    orientation_comparison()
    training_curve()
    paired_effect_confidence_intervals()
    print(f"Saved additional 1003 figures under {FIGURE_ROOT}", flush=True)


if __name__ == "__main__":
    main()
