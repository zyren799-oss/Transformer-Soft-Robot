#!/usr/bin/env python3
"""Generate the publication figures for the RoboSoft paper."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = PROJECT_ROOT / "python"
FIGURE_ROOT = PAPER_ROOT / "figures"
REPORT_PATH = (
    PROJECT_ROOT / "reports" / "legacy_orientation_sim_selected_pose_inversion.json"
)
TRAINING_CSV = Path(
    "/home/robot/undergraduation program/PCS & Cosserat 2/"
    "Data_random_Lact_rotations_100000_1/"
    "all_samples_20260314_045400_uniform_voxel_1mm_first_20260314_235048.csv"
)
NEW_SIM_CSV = (
    PROJECT_ROOT
    / "data"
    / "static"
    / "all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv"
)
NEW_SIM_SPLIT = (
    PROJECT_ROOT
    / "models"
    / "static_shape_transformer_large_voxel1mm"
    / "split_indices.npz"
)

sys.path.insert(0, str(PYTHON_ROOT))


COLORS = {
    "navy": "#174A7E",
    "blue": "#2F78B7",
    "cyan": "#61B6C5",
    "orange": "#E07A2D",
    "red": "#C94A44",
    "green": "#3A8F5B",
    "purple": "#6E5AA8",
    "gray": "#737B84",
    "light": "#F3F6F8",
    "dark": "#27313A",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 7.0,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 6.3,
            "axes.linewidth": 0.65,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_ROOT / f"{stem}.pdf")
    fig.savefig(FIGURE_ROOT / f"{stem}.png", dpi=220)
    plt.close(fig)


def rounded_box(ax, xy, width, height, text, face, edge=None, fontsize=7.0):
    edge = edge or face
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.9,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["dark"],
    )
    return patch


def arrow(ax, start, end, color=None, connectionstyle="arc3"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            color=color or COLORS["dark"],
            connectionstyle=connectionstyle,
        )
    )


def platform_schematic() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    t = np.linspace(0, 1, 300)
    x = 0.12 + 0.50 * t + 0.18 * np.sin(1.25 * np.pi * t)
    y = 0.08 + 0.82 * t
    ax.plot(x, y, color=COLORS["navy"], linewidth=2.0, solid_capstyle="round")

    indices = np.linspace(0, len(t) - 1, 10).astype(int)
    tendon_x, tendon_y = [], []
    for order, index in enumerate(indices):
        dx = np.gradient(x)[index]
        dy = np.gradient(y)[index]
        tangent_angle = math.degrees(math.atan2(dy, dx))
        disk_angle = tangent_angle - 90 + (22 if order == 5 else 0)
        disk = Ellipse(
            (x[index], y[index]),
            width=0.15,
            height=0.025,
            angle=disk_angle,
            facecolor=COLORS["orange"] if order == 5 else "#E7A35E",
            edgecolor="#923D1D",
            linewidth=0.8,
            zorder=3,
        )
        ax.add_patch(disk)
        normal = np.array([-dy, dx])
        normal = normal / np.linalg.norm(normal)
        sign = -1 if order >= 5 else 1
        point = np.array([x[index], y[index]]) + sign * 0.065 * normal
        tendon_x.append(point[0])
        tendon_y.append(point[1])

    ax.plot(tendon_x, tendon_y, color=COLORS["red"], linewidth=1.4, zorder=2)
    ax.scatter(tendon_x, tendon_y, s=7, color=COLORS["red"], zorder=4)
    focus = indices[5]
    arc = Arc(
        (x[focus], y[focus]),
        0.23,
        0.16,
        angle=0,
        theta1=25,
        theta2=285,
        color=COLORS["purple"],
        linewidth=1.0,
    )
    ax.add_patch(arc)
    arrow(ax, (x[focus] + 0.11, y[focus] + 0.015), (x[focus] + 0.07, y[focus] - 0.06), COLORS["purple"])
    ax.annotate(
        r"active disk rotation $\alpha_i$",
        xy=(x[focus], y[focus]),
        xytext=(0.70, 0.55),
        textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.8, color=COLORS["dark"]),
        fontsize=6.5,
    )
    ax.annotate(
        "rerouted tendon",
        xy=(tendon_x[6], tendon_y[6]),
        xytext=(0.64, 0.26),
        textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.8, color=COLORS["red"]),
        color=COLORS["red"],
        fontsize=6.5,
    )
    ax.text(0.02, 0.02, "base", transform=ax.transAxes, fontsize=6.3)
    ax.text(0.77, 0.88, "tip", transform=ax.transAxes, fontsize=6.3)
    ax.set_xlim(-0.02, 0.90)
    ax.set_ylim(0.0, 1.00)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "platform_schematic")


def method_overview() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 2.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for x0, width, title, color in (
        (0.015, 0.275, "(a) Disk-token encoding", COLORS["blue"]),
        (0.315, 0.405, "(b) Frozen Transformer and state inversion", COLORS["green"]),
        (0.745, 0.24, "(c) Output heads", COLORS["orange"]),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (x0, 0.04),
                width,
                0.90,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                facecolor="white",
                edgecolor=color,
                linewidth=1.1,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x0, 0.84),
                width,
                0.10,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                facecolor=color,
                edgecolor=color,
                linewidth=0.8,
            )
        )
        ax.text(
            x0 + width / 2,
            0.89,
            title,
            ha="center",
            va="center",
            color="white",
            fontsize=6.15,
            fontweight="bold",
        )

    rounded_box(ax, (0.035, 0.64), 0.235, 0.11, r"$L_{act}$ and $\alpha_1,\ldots,\alpha_{10}$", "#EAF2F8", COLORS["blue"])
    arrow(ax, (0.152, 0.64), (0.152, 0.56))
    rounded_box(
        ax,
        (0.035, 0.42),
        0.235,
        0.14,
        "11 ordered disk tokens\n"
        r"$[0,L,\sin\theta_j,\cos\theta_j,\Delta\theta_j/180,j/10,b_j]$",
        "#F2F7FA",
        COLORS["cyan"],
        fontsize=6.2,
    )
    arrow(ax, (0.152, 0.42), (0.152, 0.34))
    rounded_box(ax, (0.057, 0.19), 0.19, 0.15, "standardize + linear map\n+ learned position embedding", "#F0ECF8", COLORS["purple"], fontsize=6.2)
    ax.text(0.152, 0.11, r"$H^0\in\mathbb{R}^{11\times192}$", ha="center", va="center", fontsize=7.0)

    y = 0.62
    centers = [0.375, 0.465, 0.565, 0.665]
    labels = [r"$H^0+\Delta H$", "Enc. 1--2", "Enc. 3--4", "Enc. 5--6"]
    widths = [0.090, 0.075, 0.075, 0.075]
    faces = ["#FFF1DE", "#E9F5EC", "#E9F5EC", "#E9F5EC"]
    for center, label, width, face in zip(centers, labels, widths, faces):
        rounded_box(ax, (center - width / 2, y), width, 0.12, label, face, COLORS["green"], fontsize=6.2)
    for first, second in zip(centers[:-1], centers[1:]):
        arrow(ax, (first + widths[centers.index(first)] / 2, y + 0.06), (second - widths[centers.index(second)] / 2, y + 0.06))
    ax.text(0.375, 0.78, "optimized state", ha="center", fontsize=6.0, color=COLORS["gray"])
    ax.text(0.565, 0.78, "six frozen self-attention layers", ha="center", fontsize=6.0, color=COLORS["gray"])

    rounded_box(ax, (0.348, 0.27), 0.13, 0.15, "bounded hidden\n" + r"correction $\Delta H$" + "\n(optimized only)", "#FFF1DE", COLORS["orange"], fontsize=6.1)
    arrow(ax, (0.413, 0.42), (0.375, 0.61), COLORS["orange"], "arc3,rad=0.18")
    rounded_box(ax, (0.535, 0.25), 0.155, 0.18, "tip observation\nposition $p^*$\ndirection $d^*$", "#FDECEC", COLORS["red"], fontsize=6.2)
    arrow(ax, (0.613, 0.43), (0.665, 0.60), COLORS["red"], "arc3,rad=0.18")
    ax.text(
        0.515,
        0.12,
        r"$\mathcal{L}=\mathcal{L}_{pose}+\lambda_h\|\Delta H\|^2+\lambda_s\|D\Delta H\|^2+\lambda_y\|\hat P-P_0\|^2$",
        ha="center",
        va="center",
        fontsize=5.65,
    )

    rounded_box(ax, (0.765, 0.65), 0.092, 0.12, "token\nposition head", "#FFF2E8", COLORS["orange"], fontsize=5.8)
    rounded_box(ax, (0.875, 0.65), 0.092, 0.12, "terminal-token\ndirection head", "#FFF2E8", COLORS["orange"], fontsize=5.4)
    arrow(ax, (0.811, 0.65), (0.811, 0.54))
    arrow(ax, (0.921, 0.65), (0.921, 0.54))
    rounded_box(ax, (0.765, 0.43), 0.092, 0.11, r"$\hat P$", "#FFF7F0", COLORS["orange"])
    rounded_box(ax, (0.875, 0.43), 0.092, 0.11, r"$\hat d\in\mathbb{S}^2$", "#FFF7F0", COLORS["orange"])
    arrow(ax, (0.811, 0.43), (0.850, 0.34))
    arrow(ax, (0.921, 0.43), (0.880, 0.34))
    rounded_box(ax, (0.77, 0.15), 0.19, 0.19, r"initial $(P_0,d_0)$" + "\n" + r"refined $(\hat P,\hat d)$" + "\n" + r"from optimized $H^0$", "#F2F7FA", COLORS["blue"], fontsize=5.8)
    ax.text(0.865, 0.075, "weights and actuation fixed", ha="center", fontsize=5.6, color=COLORS["gray"])
    save(fig, "method_overview")


def training_workspace() -> None:
    tips = np.genfromtxt(
        TRAINING_CSV,
        delimiter=",",
        skip_header=1,
        usecols=(12, 13, 14),
        dtype=np.float32,
    )
    valid = np.isfinite(tips).all(axis=1)
    tips = tips[valid]
    rng = np.random.default_rng(2027)
    shown = tips[rng.choice(len(tips), size=min(18000, len(tips)), replace=False)]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.50), gridspec_kw={"wspace": 0.36})
    for ax, columns, labels in (
        (axes[0], (0, 2), ("tip x (cm)", "tip z (cm)")),
        (axes[1], (1, 2), ("tip y (cm)", "tip z (cm)")),
    ):
        ax.scatter(
            shown[:, columns[0]],
            shown[:, columns[1]],
            s=0.8,
            alpha=0.16,
            color=COLORS["blue"],
            linewidths=0,
            rasterized=True,
        )
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.grid(alpha=0.18, linewidth=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("x-z projection", pad=1.5)
    axes[1].set_title("y-z projection", pad=1.5)
    fig.suptitle("99,392 samples retained by 1 mm tip-position voxels", fontsize=7.4, y=0.99)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.78, bottom=0.24)
    save(fig, "training_workspace")


def surrogate_benchmark() -> None:
    names = ["MLP", "ResMLP", "Transformer"]
    shape_rmse = np.array([4.67, 2.47, 0.78])
    tip_error = np.array([9.81, 5.18, 1.48])
    runtimes = np.array([0.258, 0.928, 0.671, 851.88])
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw={"wspace": 0.42})

    x = np.arange(len(names))
    width = 0.34
    axes[0].bar(x - width / 2, shape_rmse, width, color=COLORS["blue"], label="whole shape")
    axes[0].bar(x + width / 2, tip_error, width, color=COLORS["orange"], label="terminal disk")
    axes[0].set_xticks(x, names, rotation=18)
    axes[0].set_ylabel("error (mm)")
    axes[0].set_title("held-out PCS test set")
    axes[0].legend(frameon=False, loc="upper right", handlelength=1.0)
    axes[0].grid(axis="y", alpha=0.22, linewidth=0.5)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2g", padding=1.5, fontsize=5.6)

    time_names = ["MLP", "ResMLP", "Trans.", "PCS-\nCosserat"]
    bars = axes[1].bar(
        np.arange(4),
        runtimes,
        color=[COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["gray"]],
    )
    axes[1].set_yscale("log")
    axes[1].set_xticks(np.arange(4), time_names, rotation=18)
    axes[1].set_ylabel("time per sample (ms, log)")
    axes[1].set_title("single-sample inference")
    axes[1].grid(axis="y", which="both", alpha=0.22, linewidth=0.5)
    for bar, value in zip(bars, runtimes):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.18,
            f"{value:g}",
            ha="center",
            va="bottom",
            fontsize=5.6,
        )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "surrogate_benchmark")


def disk_error_figure(block: dict, stem: str, title: str) -> None:
    before = block["direct_forward"]["shape"]
    after = block["inverse_gradient"]["shape"]
    metrics = (
        ("per_disk_mean_error_mm", "Mean"),
        ("per_disk_p95_error_mm", "P95"),
        ("per_disk_max_error_mm", "Maximum"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.72), sharex=True, gridspec_kw={"wspace": 0.40})
    disks = np.arange(1, 11)
    for ax, (key, label) in zip(axes, metrics):
        ax.plot(disks, before[key], "--o", color=COLORS["gray"], markersize=2.2, label="prior")
        ax.plot(disks, after[key], "-o", color=COLORS["blue"], markersize=2.2, label="refined")
        ax.set_title(label, pad=1.5)
        ax.set_xticks([1, 5, 10])
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Euclidean error (mm)")
    axes[1].set_xlabel("disk index")
    axes[-1].legend(frameon=False, loc="upper left", handlelength=1.2)
    fig.suptitle(title, fontsize=7.5, y=0.98)
    fig.subplots_adjust(top=0.78, bottom=0.20)
    save(fig, stem)


def equalize_3d(ax, points: np.ndarray) -> None:
    minima = points.min(axis=0)
    maxima = points.max(axis=0)
    center = (minima + maxima) / 2
    radius = max((maxima - minima).max() / 2, 1.0)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def surrogate_shape_examples(report: dict) -> None:
    import torch

    from compare_legacy_transformer_uiuc_gatech import (
        LegacyTipPoseGradientStateEstimator,
    )
    from estimate_state_from_tip_pose import EstimatorConfig
    from evaluate_legacy_position_only_hidden_inversion import recreate_splits
    from train_static_shape_transformer import load_dataset

    data = load_dataset(TRAINING_CSV)
    _, _, test_indices = recreate_splits(len(data.lact_m), seed=42)
    candidate_indices = np.asarray(test_indices[:256], dtype=np.int64)
    estimator = LegacyTipPoseGradientStateEstimator(
        Path(report["protocol"]["checkpoint"]),
        device="auto",
        config=EstimatorConfig(steps=1),
    )
    with torch.no_grad():
        candidate_prediction, _ = estimator.forward(
            torch.as_tensor(data.lact_m[candidate_indices], device=estimator.device),
            torch.as_tensor(data.angles_deg[candidate_indices], device=estimator.device),
        )
    candidate_prediction = candidate_prediction.cpu().numpy()
    case_error = np.linalg.norm(
        candidate_prediction - data.positions_cm[candidate_indices], axis=2
    ).mean(axis=1)
    order = np.argsort(case_error)
    ranks = (np.asarray([0.20, 0.45, 0.70, 0.90]) * (len(order) - 1)).astype(np.int64)
    local_selected = order[ranks]
    selected = candidate_indices[local_selected]
    prediction = candidate_prediction[local_selected]
    truth = np.asarray(data.positions_cm[selected])

    fig = plt.figure(figsize=(3.45, 3.02))
    for panel, index in enumerate(range(4), start=1):
        ax = fig.add_subplot(2, 2, panel, projection="3d")
        ax.plot(*truth[index].T, "-o", color="black", markersize=1.8, linewidth=1.15, label="PCS truth")
        ax.plot(*prediction[index].T, "--o", color=COLORS["orange"], markersize=1.7, linewidth=1.05, label="Transformer")
        all_points = np.concatenate([truth[index], prediction[index]], axis=0)
        equalize_3d(ax, all_points)
        pull_mm = float(np.asarray(data.lact_m[selected[index]]).reshape(-1)[0]) * 1000.0
        ax.set_title(f"({chr(96 + panel)}) pull {pull_mm:.1f} mm", pad=0, fontsize=5.8)
        ax.set_xlabel("x", labelpad=-5)
        ax.set_ylabel("y", labelpad=-5)
        ax.set_zlabel("z", labelpad=-5)
        ax.tick_params(pad=-2, labelsize=4.8)
        ax.view_init(elev=22, azim=-54)
        ax.grid(True, linewidth=0.35, alpha=0.35)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.97, bottom=0.10, wspace=-0.02, hspace=0.20)
    save(fig, "surrogate_shape_examples")
    torch.cuda.empty_cache()


def simulation_shape_examples(report: dict) -> None:
    import torch

    from compare_legacy_transformer_uiuc_gatech import (
        LegacyTipPoseGradientStateEstimator,
    )
    from compare_post_input_latent_inversion_uiuc_gatech import (
        LatentConfig,
        LegacyHiddenAdapter,
        invert_hidden,
    )
    from estimate_state_from_tip_pose import EstimatorConfig
    from train_static_shape_transformer import load_dataset

    checkpoint = Path(report["protocol"]["checkpoint"])
    config = LatentConfig(**report["selection"]["selected_config"])
    data = load_dataset(NEW_SIM_CSV)
    test_indices = np.load(NEW_SIM_SPLIT)["test_indices"]
    candidate_indices = np.asarray(test_indices[:256], dtype=np.int64)
    estimator = LegacyTipPoseGradientStateEstimator(
        checkpoint,
        device="auto",
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=2)

    with torch.no_grad():
        candidate_prior, _ = estimator.forward(
            torch.as_tensor(data.lact_m[candidate_indices], device=estimator.device),
            torch.as_tensor(data.angles_deg[candidate_indices], device=estimator.device),
        )
    candidate_prior = candidate_prior.cpu().numpy()
    case_error = np.linalg.norm(
        candidate_prior - data.positions_cm[candidate_indices], axis=2
    ).mean(axis=1)
    order = np.argsort(case_error)
    ranks = (np.asarray([0.20, 0.45, 0.70, 0.90]) * (len(order) - 1)).astype(np.int64)
    selected = candidate_indices[order[ranks]]

    result = invert_hidden(
        adapter,
        data.lact_m[selected],
        data.angles_deg[selected],
        data.positions_cm[selected, -1],
        data.orientations[selected],
        config,
    )
    truth = np.asarray(data.positions_cm[selected])
    prior = np.asarray(result["prior_shape_cm"])
    refined = np.asarray(result["estimated_shape_cm"])

    fig = plt.figure(figsize=(3.45, 3.08))
    for panel, index in enumerate(range(4), start=1):
        ax = fig.add_subplot(2, 2, panel, projection="3d")
        ax.plot(*truth[index].T, "-o", color="black", markersize=1.8, linewidth=1.15, label="C++ truth")
        ax.plot(*prior[index].T, "--o", color=COLORS["gray"], markersize=1.5, linewidth=0.9, label="prior")
        ax.plot(*refined[index].T, "-o", color=COLORS["blue"], markersize=1.7, linewidth=1.1, label="refined")
        all_points = np.concatenate([truth[index], prior[index], refined[index]], axis=0)
        equalize_3d(ax, all_points)
        pull_mm = float(np.asarray(data.lact_m[selected[index]]).reshape(-1)[0]) * 1000.0
        ax.set_title(f"({chr(96 + panel)}) pull {pull_mm:.1f} mm", pad=0, fontsize=5.8)
        ax.set_xlabel("x", labelpad=-5)
        ax.set_ylabel("y", labelpad=-5)
        ax.set_zlabel("z", labelpad=-5)
        ax.tick_params(pad=-2, labelsize=4.8)
        ax.view_init(elev=22, azim=-54)
        ax.grid(True, linewidth=0.35, alpha=0.35)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.97, bottom=0.10, wspace=-0.02, hspace=0.20)
    save(fig, "simulation_shape_examples")
    torch.cuda.empty_cache()


def real_shape_examples(report: dict) -> None:
    import torch

    from compare_legacy_transformer_uiuc_gatech import (
        LegacyTipPoseGradientStateEstimator,
    )
    from compare_post_input_latent_inversion_uiuc_gatech import (
        LatentConfig,
        LegacyHiddenAdapter,
        invert_hidden,
    )
    from estimate_state_from_tip_pose import EstimatorConfig
    from evaluate_large_transformer_real_datasets import load_0429
    from validate_encoder1_latent_inversion_on_0429 import (
        DEFAULT_DATA_ROOT,
        DEFAULT_ORIENTATION_UTILS,
    )

    checkpoint = Path(report["protocol"]["checkpoint"])
    config = LatentConfig(**report["selection"]["selected_config"])
    arrays = load_0429(DEFAULT_DATA_ROOT, DEFAULT_ORIENTATION_UTILS)
    estimator = LegacyTipPoseGradientStateEstimator(
        checkpoint,
        device="auto",
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=2)
    result = invert_hidden(
        adapter,
        arrays["pulls"],
        arrays["angles"],
        arrays["truth"][:, -1],
        arrays["directions"],
        config,
    )
    prior = np.asarray(result["prior_shape_cm"])
    refined = np.asarray(result["estimated_shape_cm"])
    truth = np.asarray(arrays["truth"])
    record_ids = list(arrays["record_ids"])

    prior_errors_mm = 10.0 * np.linalg.norm(prior - truth, axis=2).ravel()
    refined_errors_mm = 10.0 * np.linalg.norm(refined - truth, axis=2).ravel()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(3.45, 1.58),
        gridspec_kw={"wspace": 0.35},
    )
    for ax, x_limit, title in zip(
        axes,
        ((0, 90), (0, 10)),
        ("all pooled errors", "target-region detail"),
    ):
        for values, label, color, style in (
            (prior_errors_mm, "prior", COLORS["gray"], "--"),
            (refined_errors_mm, "refined", COLORS["blue"], "-"),
        ):
            ordered = np.sort(values)
            cumulative = 100.0 * np.arange(1, ordered.size + 1) / ordered.size
            ax.plot(ordered, cumulative, style, color=color, label=label)
        ax.axvline(5.4, color=COLORS["red"], linewidth=0.85, linestyle=":")
        ax.set_xlim(*x_limit)
        ax.set_ylim(0, 101)
        ax.set_title(title, pad=1.5)
        ax.set_xlabel("disk-position error (mm)")
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"pooled points (\%)")
    axes[0].legend(frameon=False, loc="lower right", handlelength=1.3)
    axes[1].annotate(
        r"91.4\%",
        xy=(5.4, 91.4),
        xytext=(6.2, 70),
        arrowprops=dict(arrowstyle="->", lw=0.7, color=COLORS["red"]),
        color=COLORS["red"],
        fontsize=6.2,
    )
    fig.subplots_adjust(left=0.14, right=0.99, top=0.84, bottom=0.25)
    save(fig, "physical_error_cdf")

    preferred_groups = [
        "parallel_0429",
        "6_90_0429",
        "789_-90_0429",
        "3_-90_6_90_8_-90_0429",
    ]
    prior_case_error = np.linalg.norm(prior - truth, axis=2).mean(axis=1)
    selected = []
    for group in preferred_groups:
        available = [index for index, value in enumerate(record_ids) if value.startswith(group + "/")]
        if not available:
            continue
        selected.append(max(available, key=lambda index: prior_case_error[index]))
    if len(selected) != 4:
        selected = np.argsort(prior_case_error)[-4:].tolist()

    fig = plt.figure(figsize=(3.45, 3.18))
    for panel, index in enumerate(selected, start=1):
        ax = fig.add_subplot(2, 2, panel, projection="3d")
        ax.plot(*truth[index].T, "-o", color="black", markersize=1.8, linewidth=1.15, label="measured")
        ax.plot(*prior[index].T, "--o", color=COLORS["gray"], markersize=1.5, linewidth=0.9, label="prior")
        ax.plot(*refined[index].T, "-o", color=COLORS["blue"], markersize=1.7, linewidth=1.1, label="refined")
        all_points = np.concatenate([truth[index], prior[index], refined[index]], axis=0)
        equalize_3d(ax, all_points)
        group = record_ids[index].split("/")[0].replace("_0429", "")
        group_labels = {
            "parallel": "parallel",
            "6_90": r"$D_6=90^\circ$",
            "789_-90": r"$D_{7:9}=-90^\circ$",
            "3_-90_6_90_8_-90": r"$D_3=-90^\circ,D_6=90^\circ,D_8=-90^\circ$",
        }
        group = group_labels.get(group, group)
        pull_mm = float(arrays["pulls"][index, 0]) * 1000.0
        ax.set_title(f"({chr(96 + panel)}) {group}, {pull_mm:.0f} mm", pad=0, fontsize=5.8)
        ax.set_xlabel("x", labelpad=-5)
        ax.set_ylabel("y", labelpad=-5)
        ax.set_zlabel("z", labelpad=-5)
        ax.tick_params(pad=-2, labelsize=4.8)
        ax.view_init(elev=22, azim=-54)
        ax.grid(True, linewidth=0.35, alpha=0.35)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.97, bottom=0.10, wspace=-0.02, hspace=0.20)
    save(fig, "real_shape_examples")
    torch.cuda.empty_cache()


def main() -> None:
    configure_style()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    platform_schematic()
    method_overview()
    training_workspace()
    surrogate_benchmark()
    disk_error_figure(
        report["frozen_evaluation"]["new_physics_simulation_test"],
        "simulation_disk_errors",
        "Cross-physics simulation ($N=2048$)",
    )
    disk_error_figure(
        report["frozen_evaluation"]["0429_real"],
        "real_disk_errors",
        "Physical experiments ($N=35$)",
    )
    simulation_shape_examples(report)
    real_shape_examples(report)
    print(f"Figures written to {FIGURE_ROOT}")


if __name__ == "__main__":
    main()
