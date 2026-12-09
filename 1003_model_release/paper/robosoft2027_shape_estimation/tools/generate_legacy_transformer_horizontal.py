#!/usr/bin/env python3
"""Generate a wide, horizontal version of the legacy Transformer diagram."""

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


def panel(ax, x, y, width, height, title, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.010",
            facecolor=COLORS["white"],
            edgecolor=color,
            linewidth=1.0,
            zorder=0,
        )
    )
    header = 0.060
    ax.add_patch(
        FancyBboxPatch(
            (x, y + height - header),
            width,
            header,
            boxstyle="round,pad=0.006,rounding_size=0.010",
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            zorder=1,
        )
    )
    ax.text(
        x + width / 2,
        y + height - header / 2,
        title,
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color=COLORS["white"],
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
    layers = int(cfg["num_layers"])
    parameters = sum(
        value.numel() for value in checkpoint["model_state_dict"].values()
    )

    fig, ax = plt.subplots(figsize=(12.0, 4.35))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.970,
        "Legacy Transformer surrogate — horizontal layer-by-layer architecture",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=COLORS["dark"],
    )

    # Top panel: every stage appears once in strict left-to-right order.
    panel(
        ax,
        0.012,
        0.600,
        0.976,
        0.315,
        f"(a) Complete forward path  ·  {layers} encoder layers  ·  {parameters / 1e6:.2f} M parameters",
        COLORS["green"],
    )
    y = 0.724
    h = 0.090
    stages = [
        (0.026, 0.064, "controls\n" + r"$L_{act},\alpha_{2:11}$", COLORS["blue_light"], COLORS["blue"]),
        (0.106, 0.068, "tokens\n" + rf"${seq_len}\times{in_dim}$", COLORS["cyan_light"], COLORS["cyan"]),
        (
            0.190,
            0.078,
            "standardize\nLinear 7→320\nLN + position",
            COLORS["purple_light"],
            COLORS["purple"],
        ),
        (0.286, 0.065, "Encoder 1\n" + r"$H^{(0)}\to H^{(1)}$", COLORS["green_light"], COLORS["green"]),
        (0.368, 0.065, "Encoder 2\n" + r"$H^{(1)}\to H^{(2)}$", COLORS["green_light"], COLORS["green"]),
        (
            0.450,
            0.076,
            "state correction\n" + r"$H^{(2)}+\Delta H^{(2)}$",
            COLORS["orange_light"],
            COLORS["orange"],
        ),
        (0.544, 0.065, "Encoder 3\n" + r"$\widetilde H^{(2)}\to H^{(3)}$", COLORS["green_light"], COLORS["green"]),
        (0.626, 0.065, "Encoder 4\n" + r"$H^{(3)}\to H^{(4)}$", COLORS["green_light"], COLORS["green"]),
        (0.708, 0.065, "Encoder 5\n" + r"$H^{(4)}\to H^{(5)}$", COLORS["green_light"], COLORS["green"]),
        (0.790, 0.065, "Encoder 6\n" + r"$H^{(5)}\to H^{(6)}$", COLORS["green_light"], COLORS["green"]),
    ]
    for x, width, label, face, edge in stages:
        box(
            ax,
            x,
            y,
            width,
            h,
            label,
            face=face,
            edge=edge,
            fontsize=4.4 if "standardize" not in label else 4.05,
            radius=0.006,
        )
    for first, second in zip(stages[:-1], stages[1:]):
        arrow(ax, (first[0] + first[1], y + h / 2), (second[0], y + h / 2), linewidth=0.8)

    junction = (0.873, y + h / 2)
    arrow(ax, (0.855, junction[1]), junction, style="-", linewidth=0.8)
    ax.plot(junction[0], junction[1], "o", ms=2.5, color=COLORS["dark"], zorder=4)
    box(
        ax,
        0.894,
        0.775,
        0.078,
        0.058,
        "position head\n" + r"$\hat P\in\mathbb{R}^{10\times3}$ cm",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=4.25,
        radius=0.006,
    )
    box(
        ax,
        0.894,
        0.678,
        0.078,
        0.058,
        "direction head\n" + r"$\hat d\in\mathbb{S}^{2}$",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.25,
        radius=0.006,
    )
    arrow(ax, junction, (0.894, 0.804), connectionstyle="arc3,rad=-0.18", linewidth=0.8)
    arrow(ax, junction, (0.894, 0.707), connectionstyle="arc3,rad=0.18", linewidth=0.8)
    ax.text(
        0.488,
        0.671,
        r"online inversion: only bounded $\Delta H^{(2)}\in\mathbb{R}^{11\times320}$ is optimized; controls and weights remain fixed",
        ha="center",
        va="center",
        fontsize=4.4,
        color=COLORS["red"],
    )

    # Bottom panel: one encoder layer, expanded horizontally.
    panel(
        ax,
        0.012,
        0.055,
        0.976,
        0.500,
        "(b) Internal structure of every Transformer encoder layer",
        COLORS["blue"],
    )
    cy = 0.285
    box(
        ax,
        0.026,
        cy - 0.045,
        0.062,
        0.090,
        rf"$H^{{(\ell-1)}}$\n${seq_len}\times{d_model}$".replace(r"\n", "\n"),
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.1,
        radius=0.006,
    )

    qkv_y = [0.385, 0.255, 0.125]
    qkv_names = ["Q", "K", "V"]
    qkv_colors = [COLORS["blue"], COLORS["purple"], COLORS["cyan"]]
    for qy, name, color in zip(qkv_y, qkv_names, qkv_colors):
        box(
            ax,
            0.118,
            qy,
            0.075,
            0.060,
            rf"$W_{name}H$\n${nhead}\times{head_dim}$".replace(r"\n", "\n"),
            face=COLORS["light"],
            edge=color,
            fontsize=4.9,
            radius=0.006,
        )
        arrow(ax, (0.088, cy), (0.118, qy + 0.030), color=color, linewidth=0.7)

    box(
        ax,
        0.228,
        0.158,
        0.210,
        0.250,
        f"{nhead} parallel attention heads\n\n"
        + rf"$A_h=\mathrm{{softmax}}\!\left(\frac{{Q_hK_h^\top}}{{\sqrt{{{head_dim}}}}}\right)V_h$"
        + "\n\n"
        + r"Concat$(A_1,\ldots,A_8)$ + $W_O$",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=4.9,
        radius=0.008,
    )
    for qy, color in zip(qkv_y, qkv_colors):
        arrow(ax, (0.193, qy + 0.030), (0.228, cy), color=color, linewidth=0.7)

    box(
        ax,
        0.478,
        cy - 0.052,
        0.100,
        0.104,
        "residual add\n+ LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=4.8,
        radius=0.006,
    )
    arrow(ax, (0.438, cy), (0.478, cy), linewidth=0.8)
    # Attention residual path above the main row.
    ax.plot([0.088, 0.102, 0.102, 0.528], [cy, 0.454, 0.454, 0.454], color=COLORS["gray"], linewidth=0.7)
    arrow(ax, (0.528, 0.454), (0.528, cy + 0.052), color=COLORS["gray"], linewidth=0.7)
    ax.text(0.455, 0.464, "residual", ha="center", va="bottom", fontsize=4.4, color=COLORS["gray"])

    box(
        ax,
        0.620,
        0.190,
        0.135,
        0.190,
        "feed-forward network\n"
        + rf"Linear ${d_model}\to{ff_dim}$"
        + "\nGELU + Dropout(0.1)\n"
        + rf"Linear ${ff_dim}\to{d_model}$",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.7,
        radius=0.008,
    )
    arrow(ax, (0.578, cy), (0.620, cy), linewidth=0.8)

    box(
        ax,
        0.800,
        cy - 0.052,
        0.100,
        0.104,
        "residual add\n+ LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=4.8,
        radius=0.006,
    )
    arrow(ax, (0.755, cy), (0.800, cy), linewidth=0.8)
    # FFN residual path below the main row.
    ax.plot([0.578, 0.594, 0.594, 0.850], [cy, 0.105, 0.105, 0.105], color=COLORS["gray"], linewidth=0.7)
    arrow(ax, (0.850, 0.105), (0.850, cy - 0.052), color=COLORS["gray"], linewidth=0.7)
    ax.text(0.720, 0.092, "residual", ha="center", va="top", fontsize=4.4, color=COLORS["gray"])

    box(
        ax,
        0.936,
        cy - 0.045,
        0.045,
        0.090,
        rf"$H^{{(\ell)}}$\n${seq_len}\times{d_model}$".replace(r"\n", "\n"),
        face=COLORS["green_light"],
        edge=COLORS["green"],
        fontsize=4.7,
        radius=0.006,
    )
    arrow(ax, (0.900, cy), (0.936, cy), linewidth=0.8)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / "legacy_transformer_horizontal"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=320, facecolor="white")
    plt.close(fig)
    print(f"figure: {stem.with_suffix('.pdf')}")
    print(f"checkpoint: {CHECKPOINT}")
    print(f"config: {cfg}")


if __name__ == "__main__":
    main()
