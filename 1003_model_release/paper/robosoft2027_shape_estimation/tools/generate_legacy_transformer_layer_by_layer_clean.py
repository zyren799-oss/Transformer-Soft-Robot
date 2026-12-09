#!/usr/bin/env python3
"""Clean layer-by-layer diagram of the deployed legacy Transformer."""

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


def panel(ax, x: float, y: float, width: float, height: float, title: str, color: str):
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
        fontsize=6.3,
        fontweight="bold",
        color=COLORS["white"],
        zorder=2,
    )


def vertical_arrow(ax, x: float, upper_y: float, lower_y: float, color: str | None = None):
    arrow(
        ax,
        (x, upper_y),
        (x, lower_y),
        color=color,
        linewidth=0.85,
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

    fig, ax = plt.subplots(figsize=(7.15, 5.25))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.976,
        "Legacy Transformer surrogate — layer-by-layer",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["dark"],
    )
    ax.text(
        0.5,
        0.946,
        f"actual deployed checkpoint: {layers} encoder layers · {parameters / 1e6:.2f} M parameters",
        ha="center",
        va="center",
        fontsize=5.0,
        color=COLORS["gray"],
    )

    panel(ax, 0.018, 0.035, 0.345, 0.885, "(a) Main network path", COLORS["green"])
    panel(ax, 0.388, 0.035, 0.594, 0.885, "(b) Inside every encoder layer", COLORS["blue"])

    # ------------------------------------------------------------------
    # Left: a single clean vertical path with all six layers separated.
    # ------------------------------------------------------------------
    cx = 0.1905
    node_x = 0.071
    node_w = 0.239
    node_h = 0.046
    nodes = [
        (0.815, "physical controls", r"$L_{act},\alpha_{2:11}$", COLORS["blue_light"], COLORS["blue"]),
        (0.744, "11 ordered tokens", rf"$X\in\mathbb{{R}}^{{{seq_len}\times{in_dim}}}$", COLORS["cyan_light"], COLORS["cyan"]),
        (
            0.673,
            "standardize → Linear 7→320 → LayerNorm",
            r"$+\ E_{pos}\;\Rightarrow\;H^{(0)}\in\mathbb{R}^{11\times320}$",
            COLORS["purple_light"],
            COLORS["purple"],
        ),
        (0.590, "Encoder layer 1", r"$H^{(0)}\rightarrow H^{(1)}$", COLORS["green_light"], COLORS["green"]),
        (0.520, "Encoder layer 2", r"$H^{(1)}\rightarrow H^{(2)}$", COLORS["green_light"], COLORS["green"]),
        (
            0.446,
            "state-estimation insertion",
            r"$\widetilde H^{(2)}=H^{(2)}+\Delta H^{(2)}$",
            COLORS["orange_light"],
            COLORS["orange"],
        ),
        (0.372, "Encoder layer 3", r"$\widetilde H^{(2)}\rightarrow H^{(3)}$", COLORS["green_light"], COLORS["green"]),
        (0.302, "Encoder layer 4", r"$H^{(3)}\rightarrow H^{(4)}$", COLORS["green_light"], COLORS["green"]),
        (0.232, "Encoder layer 5", r"$H^{(4)}\rightarrow H^{(5)}$", COLORS["green_light"], COLORS["green"]),
        (0.162, "Encoder layer 6", r"$H^{(5)}\rightarrow H^{(6)}$", COLORS["green_light"], COLORS["green"]),
    ]

    for y, title, subtitle, face, edge in nodes:
        box(
            ax,
            node_x,
            y,
            node_w,
            node_h,
            title + "\n" + subtitle,
            face=face,
            edge=edge,
            fontsize=4.55 if "standardize" not in title else 4.15,
            radius=0.006,
        )
    for upper, lower in zip(nodes[:-1], nodes[1:]):
        vertical_arrow(ax, cx, upper[0], lower[0] + node_h)

    # Final layer splits into the two actual output heads.
    split_y = 0.135
    vertical_arrow(ax, cx, 0.162, split_y)
    ax.plot([cx, 0.112, 0.269], [split_y, split_y, split_y], color=COLORS["dark"], linewidth=0.8)
    vertical_arrow(ax, 0.112, split_y, 0.111)
    vertical_arrow(ax, 0.269, split_y, 0.111)
    box(
        ax,
        0.043,
        0.055,
        0.138,
        0.056,
        "position head\ntokens 2--11\n" + r"$\hat P\in\mathbb{R}^{10\times3}$ cm",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=4.2,
        radius=0.006,
    )
    box(
        ax,
        0.200,
        0.055,
        0.138,
        0.056,
        "direction head\nlast token\n" + r"$\hat d\in\mathbb{S}^{2}$",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.2,
        radius=0.006,
    )

    # ------------------------------------------------------------------
    # Right: expand one block once, without obscuring the six-layer order.
    # ------------------------------------------------------------------
    right_cx = 0.685
    box(
        ax,
        0.617,
        0.822,
        0.136,
        0.046,
        rf"input $H^{{(\ell-1)}}$\n${seq_len}\times{d_model}$".replace(r"\n", "\n"),
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.0,
        radius=0.006,
    )
    vertical_arrow(ax, right_cx, 0.822, 0.785)
    ax.plot(right_cx, 0.783, "o", ms=2.4, color=COLORS["dark"], zorder=4)

    qkv = [
        (0.432, "Q", COLORS["blue"]),
        (0.623, "K", COLORS["purple"]),
        (0.814, "V", COLORS["cyan"]),
    ]
    for x, name, color in qkv:
        box(
            ax,
            x,
            0.704,
            0.112,
            0.055,
            rf"$W_{name}H$\n${nhead}\times{head_dim}$".replace(r"\n", "\n"),
            face=COLORS["light"],
            edge=color,
            fontsize=5.0,
            radius=0.006,
        )
        arrow(
            ax,
            (right_cx, 0.783),
            (x + 0.056, 0.759),
            color=color,
            linewidth=0.75,
            connectionstyle="arc3,rad=0.0",
        )

    box(
        ax,
        0.495,
        0.586,
        0.380,
        0.082,
        f"{nhead} parallel scaled dot-product attention heads\n"
        + rf"$A_h=\mathrm{{softmax}}\!\left(Q_hK_h^\top/\sqrt{{{head_dim}}}\right)V_h$",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=5.0,
        radius=0.008,
    )
    for x, _, color in qkv:
        arrow(
            ax,
            (x + 0.056, 0.704),
            (right_cx, 0.668),
            color=color,
            linewidth=0.75,
            connectionstyle="arc3,rad=0.0",
        )
    vertical_arrow(ax, right_cx, 0.586, 0.552)
    box(
        ax,
        0.550,
        0.503,
        0.270,
        0.049,
        r"Concat$(A_1,\ldots,A_8)$ + output projection $W_O$",
        face=COLORS["cyan_light"],
        edge=COLORS["cyan"],
        fontsize=4.4,
        radius=0.006,
    )
    vertical_arrow(ax, right_cx, 0.503, 0.470)
    box(
        ax,
        0.585,
        0.421,
        0.200,
        0.049,
        "residual add + LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.0,
        radius=0.006,
    )
    # First residual path remains outside the main vertical path.
    ax.plot(
        [0.617, 0.456, 0.456, 0.585],
        [0.845, 0.845, 0.445, 0.445],
        color=COLORS["gray"],
        linewidth=0.75,
        zorder=2,
    )
    arrow(ax, (0.560, 0.445), (0.585, 0.445), color=COLORS["gray"], linewidth=0.75)
    ax.text(
        0.450,
        0.635,
        "residual",
        ha="right",
        va="center",
        fontsize=4.5,
        color=COLORS["gray"],
    )

    vertical_arrow(ax, right_cx, 0.421, 0.385)
    box(
        ax,
        0.555,
        0.277,
        0.260,
        0.108,
        "position-wise feed-forward network\n"
        + rf"Linear ${d_model}\!\to\!{ff_dim}$"
        + "\nGELU + Dropout(0.1)\n"
        + rf"Linear ${ff_dim}\!\to\!{d_model}$",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.8,
        radius=0.008,
    )
    vertical_arrow(ax, right_cx, 0.277, 0.241)
    box(
        ax,
        0.585,
        0.192,
        0.200,
        0.049,
        "residual add + LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.0,
        radius=0.006,
    )
    # Second residual path.
    ax.plot(
        [0.785, 0.920, 0.920, 0.785],
        [0.445, 0.445, 0.216, 0.216],
        color=COLORS["gray"],
        linewidth=0.75,
        zorder=2,
    )
    arrow(ax, (0.810, 0.216), (0.785, 0.216), color=COLORS["gray"], linewidth=0.75)
    ax.text(
        0.926,
        0.330,
        "residual",
        ha="left",
        va="center",
        fontsize=4.5,
        color=COLORS["gray"],
        rotation=90,
    )
    vertical_arrow(ax, right_cx, 0.192, 0.151)
    box(
        ax,
        0.617,
        0.103,
        0.136,
        0.048,
        rf"output $H^{{(\ell)}}$\n${seq_len}\times{d_model}$".replace(r"\n", "\n"),
        face=COLORS["green_light"],
        edge=COLORS["green"],
        fontsize=5.0,
        radius=0.006,
    )
    ax.text(
        right_cx,
        0.072,
        "The six encoder layers share this structure but have independent weights.",
        ha="center",
        va="center",
        fontsize=4.7,
        color=COLORS["gray"],
    )

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / "legacy_transformer_layer_by_layer_clean"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=320, facecolor="white")
    plt.close(fig)
    print(f"figure: {stem.with_suffix('.pdf')}")
    print(f"checkpoint: {CHECKPOINT}")
    print(f"config: {cfg}")


if __name__ == "__main__":
    main()
