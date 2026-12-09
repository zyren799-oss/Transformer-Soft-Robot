#!/usr/bin/env python3
"""Generate publication figures for the Report 1 experiment set.

Figure text deliberately uses only publication-facing method and dataset
descriptions. Internal date codes and local dataset nicknames are excluded.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


PAPER_ROOT = Path(__file__).resolve().parents[1]
FIGURE_ROOT = PAPER_ROOT / "figures" / "report1"
TRAINING_CSV = Path(
    "/home/robot/undergraduation program/PCS & Cosserat 2/"
    "Data_random_Lact_rotations_100000_1/"
    "all_samples_20260314_045400.csv"
)
FORWARD_REPORT = (
    PAPER_ROOT.parents[1] / "reports" / "report1_forward_benchmark.json"
)
REAL_STATE_REPORT = (
    PAPER_ROOT.parents[1] / "reports" / "report1_real_state_estimation.json"
)
REAL_STATE_ARRAYS = (
    PAPER_ROOT.parents[1] / "reports" / "report1_real_state_estimation.npz"
)
SIMULATION_STATE_REPORT = (
    PAPER_ROOT.parents[1] / "reports" / "report1_mujoco_state_estimation.json"
)
SIMULATION_STATE_ARRAYS = (
    PAPER_ROOT.parents[1] / "reports" / "report1_mujoco_state_estimation.npz"
)

COLORS = {
    # High-contrast, color-vision-friendly palette used by the publication
    # figures.  In particular, the three workspace groups must remain
    # distinguishable after dense rasterization.
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#7A5195",
    "magenta": "#CC79A7",
    "gray": "#6C757D",
    "dark": "#20262E",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 6.6,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.6,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.015,
        }
    )


def save(
    figure: plt.Figure,
    stem: str,
    aliases: tuple[str, ...] = (),
) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    for output_stem in (stem, *aliases):
        figure.savefig(FIGURE_ROOT / f"{output_stem}.pdf")
        figure.savefig(FIGURE_ROOT / f"{output_stem}.png", dpi=400)
    plt.close(figure)


def style_projection_axis(
    axis: plt.Axes,
    horizontal_label: str,
    panel_title: str,
) -> None:
    axis.set_xlabel(horizontal_label)
    axis.set_ylabel("z (cm)")
    axis.set_title(panel_title, pad=2.0)
    axis.set_aspect("equal", adjustable="box")
    axis.invert_yaxis()
    axis.grid(alpha=0.17, linewidth=0.4)
    axis.spines[["top", "right"]].set_visible(False)


def load_terminal_positions() -> np.ndarray:
    positions = np.genfromtxt(
        TRAINING_CSV,
        delimiter=",",
        skip_header=1,
        usecols=(12, 13, 14),
        dtype=np.float32,
    )
    return positions[np.isfinite(positions).all(axis=1)]


def load_all_disk_positions() -> np.ndarray:
    positions = np.genfromtxt(
        TRAINING_CSV,
        delimiter=",",
        skip_header=1,
        usecols=tuple(range(18, 51)),
        dtype=np.float32,
    )
    positions = positions[np.isfinite(positions).all(axis=1)]
    return positions.reshape(-1, 11, 3)


def terminal_workspace() -> None:
    tips = load_terminal_positions()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(3.45, 1.55),
        gridspec_kw={"wspace": 0.38},
    )
    for axis, horizontal, columns, title in (
        (axes[0], "x (cm)", (0, 2), "(a) x-z projection"),
        (axes[1], "y (cm)", (1, 2), "(b) y-z projection"),
    ):
        axis.scatter(
            tips[:, columns[0]],
            tips[:, columns[1]],
            s=0.32,
            alpha=0.10,
            color=COLORS["blue"],
            linewidths=0,
            rasterized=True,
        )
        style_projection_axis(axis, horizontal, title)
    figure.subplots_adjust(left=0.13, right=0.99, top=0.91, bottom=0.23)
    save(figure, "workspace_terminal_100k")


def grouped_disk_workspace() -> None:
    disks = load_all_disk_positions()
    groups = (
        (slice(0, 4), "Disks 1-4 (blue)", COLORS["blue"]),
        (slice(4, 8), "Disks 5-8 (orange)", COLORS["orange"]),
        (slice(8, 11), "Disks 9-11 (purple)", COLORS["purple"]),
    )
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(3.45, 1.78),
        gridspec_kw={"wspace": 0.38},
    )
    for axis, horizontal, columns, title in (
        (axes[0], "x (cm)", (0, 2), "(a) x-z projection"),
        (axes[1], "y (cm)", (1, 2), "(b) y-z projection"),
    ):
        # Draw the broad distal cloud first and the compact proximal clouds
        # last.  This prevents the distal points from visually covering the
        # other two groups in dense regions.
        for disk_slice, label, color in reversed(groups):
            points = disks[:, disk_slice, :].reshape(-1, 3)
            axis.scatter(
                points[:, columns[0]],
                points[:, columns[1]],
                s=0.18,
                alpha=0.065,
                color=color,
                linewidths=0,
                rasterized=True,
                label=label,
            )
        style_projection_axis(axis, horizontal, title)
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=5.0,
            markerfacecolor=color,
            markeredgecolor="none",
            label=label,
        )
        for _, label, color in groups
    ]
    labels = [label for _, label, _ in groups]
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.8,
        markerscale=1.0,
        bbox_to_anchor=(0.5, 1.015),
    )
    figure.subplots_adjust(left=0.13, right=0.99, top=0.79, bottom=0.21)
    save(figure, "workspace_disks_grouped_100k")


def forward_surrogate_comparison() -> None:
    report = json.loads(FORWARD_REPORT.read_text(encoding="utf-8"))
    transformer = report["models"]["Transformer"]
    mlp = report["models"]["MLP"]
    physics = report["models"]["Physics Model"]

    figure = plt.figure(figsize=(3.45, 2.92))
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(0.92, 1.22),
        left=0.13,
        right=0.985,
        top=0.96,
        bottom=0.13,
        wspace=0.43,
        hspace=0.58,
    )
    accuracy_axis = figure.add_subplot(grid[0, 0])
    speed_axis = figure.add_subplot(grid[0, 1])
    disk_axis = figure.add_subplot(grid[1, :])

    model_names = ("Transformer", "MLP")
    display_names = ("Ours", "MLP")
    colors = (COLORS["blue"], COLORS["orange"])
    rmse = np.asarray(
        [
            report["models"][name]["metrics"]["coordinate_rmse_mm"]
            for name in model_names
        ]
    )
    bars = accuracy_axis.bar(np.arange(2), rmse, width=0.62, color=colors)
    accuracy_axis.set_xticks(np.arange(2), display_names, rotation=0)
    accuracy_axis.set_ylabel("Coordinate RMSE (mm)")
    accuracy_axis.set_title("(a) Forward accuracy", pad=2.5)
    accuracy_axis.set_ylim(0, max(rmse) * 1.20)
    accuracy_axis.grid(axis="y", alpha=0.20, linewidth=0.45)
    for bar, value in zip(bars, rmse):
        accuracy_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(rmse) * 0.035,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
        )

    speed_names = ("Ours", "MLP", "Physics\nmodel")
    latency = np.asarray(
        [
            transformer["timing"]["median_latency_ms"],
            mlp["timing"]["median_latency_ms"],
            physics["timing"]["median_latency_ms"],
        ]
    )
    speed_colors = (COLORS["blue"], COLORS["orange"], COLORS["gray"])
    bars = speed_axis.bar(np.arange(3), latency, width=0.62, color=speed_colors)
    speed_axis.set_yscale("log")
    speed_axis.set_xticks(np.arange(3), speed_names, rotation=0)
    speed_axis.set_ylabel("Time per sample (ms, log)")
    speed_axis.set_title("(b) Single-sample runtime", pad=2.5)
    speed_axis.set_ylim(min(latency) / 2.2, max(latency) * 2.8)
    speed_axis.grid(axis="y", which="both", alpha=0.20, linewidth=0.45)
    for bar, value in zip(bars, latency):
        label = f"{value:.3f}" if value < 10 else f"{value:.1f}"
        speed_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.23,
            label,
            ha="center",
            va="bottom",
            fontsize=5.4,
        )

    disks = np.arange(1, 12)
    for name, display_name, color in zip(model_names, display_names, colors):
        model = report["models"][name]["metrics"]
        mean = np.concatenate([[0.0], np.asarray(model["per_disk_mean_mm"])])
        p90 = np.concatenate([[0.0], np.asarray(model["per_disk_p90_mm"])])
        disk_axis.plot(
            disks,
            mean,
            marker="o",
            markersize=2.5,
            color=color,
            label=f"{display_name} mean",
        )
        disk_axis.plot(
            disks,
            p90,
            linewidth=0.9,
            linestyle=(0, (2.5, 2)),
            color=color,
            alpha=0.82,
            label=f"{display_name} P90",
        )
    disk_axis.set_xlim(0.7, 11.3)
    disk_axis.set_xticks(disks)
    disk_axis.set_xlabel("Disk index")
    disk_axis.set_ylabel("Euclidean error (mm)")
    disk_axis.set_title("(c) Diskwise shape error", pad=2.5)
    disk_axis.grid(alpha=0.20, linewidth=0.45)
    disk_axis.legend(
        frameon=False,
        ncol=2,
        loc="upper left",
        handlelength=1.7,
        columnspacing=1.0,
    )

    for axis in (accuracy_axis, speed_axis, disk_axis):
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, "forward_surrogate_comparison")


def state_estimation_comparison(
    report_path: Path,
    stem: str,
    *,
    include_diskwise: bool = True,
    aliases: tuple[str, ...] = (),
) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    methods = ("Transformer", "MLP", "Physics Model")
    labels = ("Ours", "MLP", "Physics\nmodel")
    colors = (COLORS["blue"], COLORS["orange"], COLORS["gray"])

    if include_diskwise:
        figure = plt.figure(figsize=(3.45, 2.92))
        grid = figure.add_gridspec(
            2,
            2,
            height_ratios=(0.92, 1.22),
            left=0.13,
            right=0.985,
            top=0.96,
            bottom=0.13,
            wspace=0.43,
            hspace=0.58,
        )
        error_axis = figure.add_subplot(grid[0, 0])
        time_axis = figure.add_subplot(grid[0, 1])
        disk_axis = figure.add_subplot(grid[1, :])
    else:
        figure, (error_axis, time_axis) = plt.subplots(
            1,
            2,
            figsize=(3.45, 1.48),
            gridspec_kw={
                "left": 0.13,
                "right": 0.985,
                "top": 0.91,
                "bottom": 0.27,
                "wspace": 0.43,
            },
        )
        disk_axis = None

    x = np.arange(len(methods))
    width = 0.34
    means = np.asarray(
        [
            report["methods"][name]["shape"]["all_disks_error_mm"]["mean"]
            for name in methods
        ]
    )
    p90 = np.asarray(
        [
            report["methods"][name]["shape"]["all_disks_error_mm"]["p90"]
            for name in methods
        ]
    )
    mean_bars = error_axis.bar(
        x - width / 2,
        means,
        width,
        color=colors,
        label="Mean",
    )
    p90_bars = error_axis.bar(
        x + width / 2,
        p90,
        width,
        color=colors,
        alpha=0.46,
        hatch="//",
        label="P90",
    )
    error_axis.set_xticks(x, labels, rotation=0)
    error_axis.set_ylabel("Shape error (mm)")
    error_axis.set_title("(a) State-estimation error", pad=2.5)
    # Leave a clean band for the Mean/P90 key above all value labels.
    error_axis.set_ylim(0, max(p90) * 1.34)
    error_axis.grid(axis="y", alpha=0.20, linewidth=0.45)
    error_axis.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.1)
    for bars in (mean_bars, p90_bars):
        for bar in bars:
            value = bar.get_height()
            error_axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(p90) * 0.025,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.0,
            )

    runtimes = np.asarray(
        [report["methods"][name]["runtime_ms_per_case"] for name in methods]
    )
    bars = time_axis.bar(x, runtimes, width=0.62, color=colors)
    time_axis.set_yscale("log")
    time_axis.set_xticks(x, labels, rotation=0)
    time_axis.set_ylabel("Time per case (ms, log)")
    time_axis.set_title("(b) Gradient refinement", pad=2.5)
    time_axis.set_ylim(min(runtimes) / 2.1, max(runtimes) * 2.6)
    time_axis.grid(axis="y", which="both", alpha=0.20, linewidth=0.45)
    for bar, value in zip(bars, runtimes):
        time_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.20,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.2,
        )

    if disk_axis is not None:
        disks = np.arange(1, 12)
        for name, label, color in zip(methods, labels, colors):
            errors = report["methods"][name]["shape"]["per_disk_mean_error_mm"]
            values = np.concatenate([[0.0], np.asarray(errors)])
            disk_axis.plot(
                disks,
                values,
                marker="o",
                markersize=2.4,
                color=color,
                label=label.replace("\n", " "),
            )
        disk_axis.set_xlim(0.7, 11.3)
        disk_axis.set_xticks(disks)
        disk_axis.set_xlabel("Disk index")
        disk_axis.set_ylabel("Mean Euclidean error (mm)")
        disk_axis.set_title("(c) Diskwise state-estimation error", pad=2.5)
        disk_axis.grid(alpha=0.20, linewidth=0.45)
        disk_axis.legend(
            frameon=False,
            ncol=3,
            loc="upper left",
            handlelength=1.4,
        )

    for axis in (error_axis, time_axis, disk_axis):
        if axis is None:
            continue
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, stem, aliases)


def equalize_3d(axis, points: np.ndarray) -> None:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    radius = max(float(np.max(maximum - minimum)) * 0.56, 1.0)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))


def state_estimation_examples(
    arrays_path: Path,
    stem: str,
) -> None:
    arrays = np.load(arrays_path)
    truth = np.asarray(arrays["truth_cm"])
    transformer = np.asarray(arrays["transformer_estimated_cm"])

    # Physical captures store the nominal Transformer prediction.  This is the
    # version needed by the paper: four distinct hardware configurations in a
    # single row, comparing ground truth, the terminal-pose-refined estimate,
    # and the same Transformer without terminal sensing.
    if {"transformer_prior_cm", "record_ids"}.issubset(arrays.files):
        prior = np.asarray(arrays["transformer_prior_cm"])
        identifiers = np.asarray(arrays["record_ids"])
        requested_groups = (
            ("parallel_0429", "Parallel"),
            ("5_90_6_90_0429", r"$D_5=D_6=90^\circ$"),
            ("789_-90_0429", r"$D_{7:9}=-90^\circ$"),
            (
                "3_-90_6_90_8_-90_0429",
                "$D_3=-90^\\circ,\\ D_6=90^\\circ,$\n"
                "$D_8=-90^\\circ$",
            ),
        )
        selected: list[tuple[int, str]] = []
        for group, title in requested_groups:
            candidates = [
                index
                for index, identifier in enumerate(identifiers)
                if str(identifier).startswith(f"{group}/")
            ]
            if not candidates:
                raise ValueError(f"physical configuration not found: {group}")
            # The second-most actuated capture shows a clear bend without
            # relying on an extreme endpoint case.
            selected.append((candidates[-2], title))

        base = np.zeros((1, 3), dtype=float)
        figure = plt.figure(figsize=(3.45, 3.62))
        for panel, (sample_index, title) in enumerate(selected, start=1):
            axis = figure.add_subplot(2, 2, panel, projection="3d")
            ground_truth = np.concatenate([base, truth[sample_index]], axis=0)
            refined_shape = np.concatenate(
                [base, transformer[sample_index]], axis=0
            )
            prior_shape = np.concatenate([base, prior[sample_index]], axis=0)
            axis.plot(
                *ground_truth.T,
                "-o",
                color=COLORS["dark"],
                markersize=2.0,
                linewidth=1.35,
                label="Ground Truth",
                zorder=4,
            )
            axis.plot(
                *refined_shape.T,
                "-o",
                color=COLORS["blue"],
                markersize=1.8,
                linewidth=1.15,
                label="Transformer",
                zorder=3,
            )
            axis.plot(
                *prior_shape.T,
                "--o",
                color=COLORS["orange"],
                markersize=1.55,
                linewidth=1.0,
                label="Transformer w/o terminal sensing",
                zorder=2,
            )
            equalize_3d(
                axis,
                np.concatenate(
                    [ground_truth, refined_shape, prior_shape], axis=0
                ),
            )
            # The physical robot is suspended from its base.  Keeping the
            # measured z coordinates and reversing only the display axis puts
            # the base at the top and the arm below it.
            axis.invert_zaxis()
            axis.set_title(f"({chr(96 + panel)}) {title}", pad=1.0, fontsize=5.7)
            if panel <= 2:
                axis.set_xlabel("")
                axis.set_ylabel("")
                axis.set_zlabel("")
            else:
                axis.set_xlabel("x (cm)", labelpad=-5, fontsize=5.0)
                axis.set_ylabel("y (cm)", labelpad=-5, fontsize=5.0)
                axis.set_zlabel("z (cm)", labelpad=-4, fontsize=5.0)
            axis.tick_params(pad=-1, labelsize=4.2)
            axis.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
            axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
            axis.zaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
            axis.view_init(elev=20, azim=-55)
            axis.grid(True, linewidth=0.30, alpha=0.30)
        handles, legend_labels = figure.axes[0].get_legend_handles_labels()
        legend_order = (0, 2, 1)
        figure.legend(
            [handles[index] for index in legend_order],
            [legend_labels[index] for index in legend_order],
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, -0.006),
            columnspacing=0.8,
            handlelength=1.6,
            fontsize=5.4,
        )
        figure.subplots_adjust(
            left=0.015,
            right=0.985,
            top=0.965,
            bottom=0.14,
            wspace=0.06,
            hspace=0.30,
        )
        save(figure, stem)
        return

    mlp = np.asarray(arrays["mlp_estimated_cm"])
    physics = np.asarray(arrays["physics_estimated_cm"])
    case_error = np.linalg.norm(transformer - truth, axis=2).mean(axis=1)
    order = np.argsort(case_error)
    ranks = (np.asarray([0.20, 0.45, 0.70, 0.90]) * (len(order) - 1)).astype(int)
    selected = order[ranks]
    base = np.zeros((1, 3), dtype=float)

    figure = plt.figure(figsize=(3.45, 3.42))
    for panel, sample_index in enumerate(selected, start=1):
        axis = figure.add_subplot(2, 2, panel, projection="3d")
        ground_truth = np.concatenate([base, truth[sample_index]], axis=0)
        transformer_shape = np.concatenate([base, transformer[sample_index]], axis=0)
        mlp_shape = np.concatenate([base, mlp[sample_index]], axis=0)
        physics_shape = np.concatenate([base, physics[sample_index]], axis=0)
        axis.plot(
            *ground_truth.T,
            "-o",
            color=COLORS["dark"],
            markersize=1.7,
            linewidth=1.15,
            label="Ground Truth",
        )
        axis.plot(
            *transformer_shape.T,
            "-o",
            color=COLORS["blue"],
            markersize=1.5,
            linewidth=1.0,
            label="Ours",
        )
        axis.plot(
            *mlp_shape.T,
            "--o",
            color=COLORS["orange"],
            markersize=1.35,
            linewidth=0.9,
            label="MLP",
        )
        axis.plot(
            *physics_shape.T,
            ":o",
            color=COLORS["gray"],
            markersize=1.25,
            linewidth=0.9,
            label="Physics model",
        )
        all_points = np.concatenate(
            [ground_truth, transformer_shape, mlp_shape, physics_shape], axis=0
        )
        equalize_3d(axis, all_points)
        axis.set_title(f"({chr(96 + panel)})", pad=0, fontsize=6.0)
        axis.set_xlabel("x (cm)", labelpad=-4, fontsize=5.2)
        axis.set_ylabel("y (cm)", labelpad=-4, fontsize=5.2)
        axis.set_zlabel("z (cm)", labelpad=-2, fontsize=5.2)
        axis.tick_params(pad=-1, labelsize=4.2)
        axis.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        axis.zaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        axis.view_init(elev=22, azim=-54)
        axis.grid(True, linewidth=0.32, alpha=0.32)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
        columnspacing=0.9,
        handlelength=1.7,
    )
    figure.subplots_adjust(
        left=0.025,
        right=0.975,
        top=0.97,
        bottom=0.13,
        wspace=0.12,
        hspace=0.19,
    )
    save(figure, stem)


def main() -> None:
    configure_style()
    terminal_workspace()
    grouped_disk_workspace()
    forward_surrogate_comparison()
    state_estimation_comparison(
        REAL_STATE_REPORT,
        "physical_state_estimation_comparison",
        aliases=("physical_state_estimation_comparison_with_diskwise",),
    )
    state_estimation_comparison(
        REAL_STATE_REPORT,
        "physical_state_estimation_comparison_without_diskwise",
        include_diskwise=False,
    )
    state_estimation_examples(
        REAL_STATE_ARRAYS,
        "physical_shape_examples",
    )
    state_estimation_comparison(
        SIMULATION_STATE_REPORT,
        "simulation_state_estimation_comparison",
    )
    state_estimation_examples(
        SIMULATION_STATE_ARRAYS,
        "simulation_shape_examples",
    )


if __name__ == "__main__":
    main()
