#!/usr/bin/env python3
"""Draw the legacy Transformer strictly layer by layer from input to outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import torch

from generate_legacy_transformer_architecture import (
    CHECKPOINT,
    COLORS,
    arrow,
    box,
    configure_style,
)


PAPER_ROOT = Path(__file__).resolve().parents[1]
FIGURE_ROOT = PAPER_ROOT / "figures"


def frame(ax, x: float, y: float, width: float, height: float, edge: str, face: str):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.005,rounding_size=0.009",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.9,
        zorder=0,
    )
    ax.add_patch(patch)
    return patch


def encoder_layer(
    ax,
    *,
    number: int,
    y: float,
    d_model: int,
    ff_dim: int,
    nhead: int,
    head_dim: int,
    highlighted: bool = False,
    input_label: str | None = None,
) -> None:
    height = 0.086
    edge = COLORS["orange"] if highlighted else COLORS["green"]
    face = COLORS["orange_light"] if highlighted else COLORS["green_light"]
    frame(ax, 0.040, y, 0.920, height, edge, COLORS["white"])

    ax.text(
        0.055,
        y + height - 0.014,
        f"Encoder layer {number}",
        ha="left",
        va="center",
        fontsize=5.0,
        fontweight="bold",
        color=edge,
    )

    center = y + 0.036
    component_height = 0.048
    input_face = COLORS["orange_light"] if highlighted else COLORS["light"]
    box(
        ax,
        0.060,
        center - component_height / 2,
        0.064,
        component_height,
        input_label or rf"$H^{{({number - 1})}}$",
        face=input_face,
        edge=edge if highlighted else COLORS["gray"],
        fontsize=5.0,
        radius=0.006,
    )
    box(
        ax,
        0.155,
        center - component_height / 2,
        0.157,
        component_height,
        f"{nhead}-head self-attention\n"
        + rf"$\mathrm{{softmax}}(QK^\top/\sqrt{{{head_dim}}})V$"
        + "\n"
        + f"Q, K, V: {nhead} × {head_dim}",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=3.65,
        radius=0.006,
    )
    box(
        ax,
        0.353,
        center - component_height / 2,
        0.116,
        component_height,
        "residual add\n+ LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=4.25,
        radius=0.006,
    )
    box(
        ax,
        0.510,
        center - component_height / 2,
        0.204,
        component_height,
        f"feed-forward network\n{d_model} → {ff_dim} → {d_model}\nGELU + Dropout",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=3.85,
        radius=0.006,
    )
    box(
        ax,
        0.755,
        center - component_height / 2,
        0.116,
        component_height,
        "residual add\n+ LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=4.25,
        radius=0.006,
    )
    box(
        ax,
        0.902,
        center - component_height / 2,
        0.041,
        component_height,
        rf"$H^{{({number})}}$",
        face=face,
        edge=edge,
        fontsize=4.8,
        radius=0.006,
    )

    # Main path.
    for x1, x2 in ((0.124, 0.155), (0.312, 0.353), (0.469, 0.510), (0.714, 0.755), (0.871, 0.902)):
        arrow(ax, (x1, center), (x2, center), linewidth=0.75)

    # Two post-norm residual paths, shown explicitly in every encoder layer.
    ax.plot(
        [0.124, 0.139, 0.139, 0.411],
        [center, y + 0.067, y + 0.067, y + 0.067],
        color=COLORS["gray"],
        linewidth=0.55,
        zorder=2,
    )
    arrow(
        ax,
        (0.411, y + 0.067),
        (0.411, center + component_height / 2),
        color=COLORS["gray"],
        linewidth=0.55,
    )
    ax.plot(
        [0.469, 0.487, 0.487, 0.813],
        [center, y + 0.006, y + 0.006, y + 0.006],
        color=COLORS["gray"],
        linewidth=0.55,
        zorder=2,
    )
    arrow(
        ax,
        (0.813, y + 0.006),
        (0.813, center - component_height / 2),
        color=COLORS["gray"],
        linewidth=0.55,
    )


def connect_layers(ax, upper_y: float, lower_y: float, upper_number: int) -> None:
    """Route H^l through the white gap to the next layer's input."""
    upper_center = upper_y + 0.036
    lower_center = lower_y + 0.036
    gap_y = (upper_y + lower_y + 0.086) / 2.0
    ax.plot(
        [0.943, 0.976, 0.976, 0.026, 0.026, 0.060],
        [upper_center, upper_center, gap_y, gap_y, lower_center, lower_center],
        color=COLORS["dark"],
        linewidth=0.65,
        zorder=1,
    )
    arrow(ax, (0.026, lower_center), (0.060, lower_center), linewidth=0.75)
    ax.text(
        0.500,
        gap_y + 0.003,
        rf"$H^{{({upper_number})}}\in\mathbb{{R}}^{{11\times320}}$",
        ha="center",
        va="bottom",
        fontsize=4.25,
        color=COLORS["gray"],
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
        zorder=2,
    )


def main() -> None:
    configure_style()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    d_model = int(cfg["d_model"])
    ff_dim = int(cfg["ff_dim"])
    nhead = int(cfg["nhead"])
    head_dim = d_model // nhead
    seq_len = int(cfg["seq_len"])
    in_dim = int(cfg["in_dim"])
    dropout = float(cfg["dropout"])

    fig, ax = plt.subplots(figsize=(7.15, 7.65))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.982,
        "Legacy Transformer surrogate — layer-by-layer architecture",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["dark"],
    )

    # Input and token-embedding stages are kept separate rather than collapsed.
    frame(ax, 0.040, 0.884, 0.920, 0.068, COLORS["blue"], COLORS["white"])
    input_stages = [
        (0.056, 0.120, r"commands\n$L_{act},\alpha_{2:11}$"),
        (0.205, 0.130, rf"construct tokens\n$X\in\mathbb{{R}}^{{{seq_len}\times{in_dim}}}$"),
        (0.364, 0.116, "standardize\nfeature-wise"),
        (0.509, 0.132, rf"Linear ${in_dim}\to{d_model}$\n+ LayerNorm"),
        (0.670, 0.132, rf"add learned\nposition $E\in\mathbb{{R}}^{{{seq_len}\times{d_model}}}$"),
        (0.832, 0.108, rf"$H^{{(0)}}$\n${seq_len}\times{d_model}$"),
    ]
    input_colors = [
        (COLORS["blue_light"], COLORS["blue"]),
        (COLORS["cyan_light"], COLORS["cyan"]),
        (COLORS["light"], COLORS["gray"]),
        (COLORS["purple_light"], COLORS["purple"]),
        (COLORS["orange_light"], COLORS["orange"]),
        (COLORS["green_light"], COLORS["green"]),
    ]
    for (x, width, label), (face, edge) in zip(input_stages, input_colors):
        box(
            ax,
            x,
            0.898,
            width,
            0.040,
            label.replace(r"\n", "\n"),
            face=face,
            edge=edge,
            fontsize=4.35,
            radius=0.005,
        )
    for first, second in zip(input_stages[:-1], input_stages[1:]):
        arrow(ax, (first[0] + first[1], 0.918), (second[0], 0.918), linewidth=0.7)

    layer_y = [0.774, 0.650, 0.510, 0.386, 0.262, 0.138]
    for index, y in enumerate(layer_y, start=1):
        encoder_layer(
            ax,
            number=index,
            y=y,
            d_model=d_model,
            ff_dim=ff_dim,
            nhead=nhead,
            head_dim=head_dim,
            highlighted=index == 2,
            input_label=r"$\widetilde H^{(2)}$" if index == 3 else None,
        )

    # Connect embedding to the first encoder.
    ax.plot([0.886, 0.976, 0.976, 0.026, 0.026], [0.898, 0.875, 0.866, 0.866, 0.810], color=COLORS["dark"], linewidth=0.65)
    arrow(ax, (0.026, 0.810), (0.060, 0.810), linewidth=0.75)

    connect_layers(ax, layer_y[0], layer_y[1], 1)
    # Layer 2 is followed by the explicit state-estimation insertion point.
    upper_center = layer_y[1] + 0.036
    state_y = 0.611
    ax.plot(
        [0.943, 0.976, 0.976, 0.630],
        [upper_center, upper_center, state_y + 0.013, state_y + 0.013],
        color=COLORS["dark"],
        linewidth=0.65,
    )
    box(
        ax,
        0.430,
        state_y,
        0.200,
        0.027,
        r"$\widetilde H^{(2)}=H^{(2)}+\Delta H^{(2)}$",
        face=COLORS["orange_light"],
        edge=COLORS["orange"],
        fontsize=4.8,
        radius=0.006,
    )
    ax.plot(
        [0.430, 0.026, 0.026],
        [state_y + 0.013, state_y + 0.013, layer_y[2] + 0.036],
        color=COLORS["dark"],
        linewidth=0.65,
    )
    arrow(ax, (0.026, layer_y[2] + 0.036), (0.060, layer_y[2] + 0.036), linewidth=0.75)
    box(
        ax,
        0.665,
        0.600,
        0.285,
        0.049,
        "terminal position + direction loss\noptimizes only bounded $\\Delta H^{(2)}$",
        face=COLORS["red_light"],
        edge=COLORS["red"],
        fontsize=4.35,
        radius=0.006,
    )
    arrow(
        ax,
        (0.665, 0.624),
        (0.630, state_y + 0.013),
        color=COLORS["red"],
        linestyle="--",
        linewidth=0.8,
    )
    ax.text(
        0.807,
        0.591,
        "controls and all network weights remain fixed",
        ha="center",
        va="top",
        fontsize=4.15,
        color=COLORS["red"],
    )

    connect_layers(ax, layer_y[2], layer_y[3], 3)
    connect_layers(ax, layer_y[3], layer_y[4], 4)
    connect_layers(ax, layer_y[4], layer_y[5], 5)

    # Output heads after Encoder layer 6.
    frame(ax, 0.040, 0.024, 0.920, 0.082, COLORS["orange"], COLORS["white"])
    layer6_center = layer_y[5] + 0.036
    ax.plot(
        [0.943, 0.976, 0.976, 0.500],
        [layer6_center, layer6_center, 0.118, 0.118],
        color=COLORS["dark"],
        linewidth=0.65,
    )
    arrow(ax, (0.500, 0.118), (0.500, 0.104), linewidth=0.75)
    ax.plot([0.500, 0.500, 0.260], [0.104, 0.090, 0.090], color=COLORS["dark"], linewidth=0.65)
    ax.plot([0.500, 0.500, 0.680], [0.104, 0.090, 0.090], color=COLORS["dark"], linewidth=0.65)
    arrow(ax, (0.260, 0.090), (0.260, 0.082), linewidth=0.75)
    arrow(ax, (0.680, 0.090), (0.680, 0.082), linewidth=0.75)
    box(
        ax,
        0.075,
        0.037,
        0.370,
        0.040,
        "tokens 2--11 → position MLP: LN → 320 → GELU → Dropout → 3"
        "\n"
        r"de-standardize → $\hat P\in\mathbb{R}^{10\times3}$ cm",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=4.15,
        radius=0.006,
    )
    box(
        ax,
        0.555,
        0.037,
        0.370,
        0.040,
        "last token → direction MLP: LN → 320 → GELU → Dropout → 3"
        "\n"
        r"de-standardize + unit normalize → $\hat d\in\mathbb{S}^{2}$",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.1,
        radius=0.006,
    )

    ax.text(
        0.965,
        0.972,
        f"post-norm · dropout {dropout:.1f}",
        ha="right",
        va="center",
        fontsize=4.4,
        color=COLORS["gray"],
    )

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / "legacy_transformer_layer_by_layer"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=320, facecolor="white")
    plt.close(fig)
    print(f"figure: {stem.with_suffix('.pdf')}")
    print(f"checkpoint: {CHECKPOINT}")
    print(f"config: {cfg}")


if __name__ == "__main__":
    main()
