#!/usr/bin/env python3
"""Draw the 0930 Transformer as a left/right publication figure.

The left half gives the complete command-to-shape path and exposes the
11-by-320 pre-attention state optimized during inverse-gradient state
estimation.  The right half expands one of the six identical PyTorch
Transformer encoder layers.  Dimensions and hyperparameters are read from the
deployed 0930 checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import torch

from generate_legacy_transformer_architecture import (
    COLORS,
    arrow,
    box,
    configure_style,
)


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PAPER_ROOT.parents[1]
FIGURE_ROOT = PAPER_ROOT / "figures"
CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "0930_legacy_transformer_orientation"
    / "0930_model.pt"
)


def panel(ax, x, y, width, height, title, color):
    """Add a bordered panel with a compact colored title strip."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.010",
            facecolor=COLORS["white"],
            edgecolor=color,
            linewidth=1.15,
            zorder=0,
        )
    )
    header = 0.058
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
        fontsize=6.9,
        fontweight="bold",
        color=COLORS["white"],
        zorder=2,
    )


def small_tag(ax, x, y, width, text, face, edge, fontsize=4.5):
    return box(
        ax,
        x,
        y,
        width,
        0.050,
        text,
        face=face,
        edge=edge,
        fontsize=fontsize,
        radius=0.005,
        linewidth=0.8,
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
    dropout = float(cfg["dropout"])

    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.974,
        "0930 Transformer surrogate and pre-attention state inversion",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=COLORS["dark"],
    )

    # The page is deliberately split at the center: complete model on the left,
    # one repeated encoder layer on the right.
    panel(
        ax,
        0.014,
        0.045,
        0.474,
        0.885,
        "(a) Complete 0930 surrogate and optimized state",
        COLORS["green"],
    )
    panel(
        ax,
        0.512,
        0.045,
        0.474,
        0.885,
        f"(b) One self-attention encoder layer (repeated {layers} times)",
        COLORS["blue"],
    )

    # ------------------------------------------------------------------
    # Left panel: exact contextual inputs and token definition.
    # ------------------------------------------------------------------
    box(
        ax,
        0.036,
        0.795,
        0.430,
        0.067,
        r"actuation context: pull $L_{act}$ shared by all tokens"
        "\n"
        r"ten disk rotations $\alpha_{1:10}$; fixed base reference $\theta_0=0$",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=5.4,
        radius=0.007,
    )
    arrow(ax, (0.251, 0.793), (0.251, 0.763), linewidth=0.85)

    box(
        ax,
        0.036,
        0.674,
        0.105,
        0.086,
        "11 ordered tokens\n"
        r"$T_0$: fixed base"
        "\n"
        r"$T_{1:10}$: rotating disks",
        face=COLORS["cyan_light"],
        edge=COLORS["cyan"],
        fontsize=4.55,
        radius=0.007,
    )
    box(
        ax,
        0.157,
        0.654,
        0.309,
        0.106,
        rf"token $T_j$: $\mathbf{{x}}_j\in\mathbb{{R}}^{in_dim}$, $\theta_j=\alpha_j$"
        "\n"
        r"$[\,0,\ L_{act},\ \sin\theta_j,\ \cos\theta_j,$"
        "\n"
        r"$(\theta_j-\theta_{j-1})/180,\ j/10,\ \mathbf{1}_{j=0}\,]$",
        face=COLORS["cyan_light"],
        edge=COLORS["cyan"],
        fontsize=4.75,
        radius=0.007,
    )
    arrow(ax, (0.141, 0.717), (0.157, 0.717), linewidth=0.75)
    ax.text(
        0.251,
        0.635,
        "absolute angle + local relative angle + disk identity/order",
        ha="center",
        va="center",
        fontsize=4.25,
        color=COLORS["gray"],
    )

    arrow(ax, (0.251, 0.650), (0.251, 0.603), linewidth=0.85)
    box(
        ax,
        0.061,
        0.548,
        0.380,
        0.052,
        rf"feature standardization  $\rightarrow$  Linear ${in_dim}\!\rightarrow\!{d_model}$"
        r"  $\rightarrow$  LayerNorm  $+$ learned positional embedding",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.75,
        radius=0.006,
    )
    arrow(ax, (0.251, 0.546), (0.251, 0.514), linewidth=0.85)
    box(
        ax,
        0.158,
        0.453,
        0.186,
        0.062,
        rf"optimized pre-attention state  $H^{{(0)}}+\Delta H^{{(0)}}$"
        "\n"
        rf"$\in\mathbb{{R}}^{{{seq_len}\times{d_model}}}$",
        face=COLORS["orange_light"],
        edge=COLORS["orange"],
        fontsize=4.85,
        radius=0.007,
        linewidth=1.15,
    )
    ax.text(
        0.251,
        0.441,
        "only this bounded correction is optimized; commands and all weights stay frozen",
        ha="center",
        va="top",
        fontsize=3.95,
        color=COLORS["red"],
    )

    # Compact representation of the six frozen encoder blocks.
    ax.text(
        0.470,
        0.421,
        f"{layers} self-attention encoder layers",
        ha="right",
        va="top",
        fontsize=4.65,
        fontweight="bold",
        color=COLORS["green"],
    )
    enc_y = 0.343
    enc_h = 0.052
    encoders = [
        (0.035, 0.060, "Enc. 1"),
        (0.108, 0.060, "Enc. 2"),
        (0.181, 0.060, "Enc. 3"),
        (0.254, 0.060, "Enc. 4"),
        (0.327, 0.060, "Enc. 5"),
        (0.400, 0.060, "Enc. 6"),
    ]
    for x, width, label in encoders:
        box(
            ax,
            x,
            enc_y,
            width,
            enc_h,
            label,
            face=COLORS["green_light"],
            edge=COLORS["green"],
            fontsize=4.45,
            radius=0.005,
            linewidth=0.85,
        )
    ax.plot(
        [0.251, 0.251, 0.065],
        [0.453, 0.421, 0.421],
        color=COLORS["dark"],
        linewidth=0.8,
        zorder=2,
    )
    arrow(
        ax,
        (0.065, 0.421),
        (0.065, enc_y + enc_h),
        linewidth=0.8,
    )
    for first, second in zip(encoders[:-1], encoders[1:]):
        arrow(
            ax,
            (first[0] + first[1], enc_y + enc_h / 2),
            (second[0], enc_y + enc_h / 2),
            linewidth=0.7,
        )
    arrow(ax, (0.430, enc_y), (0.430, 0.271), linewidth=0.85)

    # Two actual output heads.
    box(
        ax,
        0.042,
        0.191,
        0.192,
        0.076,
        "position head on tokens 1–10\n"
        r"LN $\rightarrow$ Linear 320 $\rightarrow$ GELU $\rightarrow$ Dropout(0.1)"
        "\n"
        r"$\rightarrow$ Linear 3 $\rightarrow$ absolute centers $\hat P\in\mathbb{R}^{10\times3}$",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=4.15,
        radius=0.007,
    )
    box(
        ax,
        0.267,
        0.191,
        0.192,
        0.076,
        "orientation head on token 10\n"
        r"LN $\rightarrow$ Linear 320 $\rightarrow$ GELU $\rightarrow$ Dropout(0.1)"
        "\n"
        r"$\rightarrow$ Linear 3 $\rightarrow$ normalize $\hat{\mathbf{d}}_{tip}\in\mathbb{S}^{2}$",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.15,
        radius=0.007,
    )
    arrow(ax, (0.430, 0.271), (0.138, 0.267), connectionstyle="arc3,rad=0.08", linewidth=0.75)
    arrow(ax, (0.430, 0.271), (0.363, 0.267), connectionstyle="arc3,rad=0.02", linewidth=0.75)

    # Explicitly show what drives the inverse-gradient update.
    box(
        ax,
        0.047,
        0.079,
        0.407,
        0.060,
        r"state estimation: measured $(\mathbf{p}_{tip}^{*},\mathbf{d}_{tip}^{*})$"
        r" $\rightarrow$ pose loss + priors $\rightarrow \nabla_{\Delta H^{(0)}}$",
        face=COLORS["red_light"],
        edge=COLORS["red"],
        fontsize=5.0,
        radius=0.007,
        linewidth=0.95,
    )
    arrow(
        ax,
        (0.251, 0.139),
        (0.251, 0.453),
        color=COLORS["red"],
        linestyle="--",
        connectionstyle="arc3,rad=0.18",
        linewidth=0.85,
    )

    # ------------------------------------------------------------------
    # Right panel: one layer, expanded top-to-bottom for readability.
    # ------------------------------------------------------------------
    box(
        ax,
        0.681,
        0.799,
        0.136,
        0.050,
        rf"input $H^{{(\ell-1)}}$: ${seq_len}\times{d_model}$",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.2,
        radius=0.006,
    )
    arrow(ax, (0.749, 0.797), (0.749, 0.751), linewidth=0.85)

    # Attention explanation is grouped as a single readable module.
    ax.add_patch(
        FancyBboxPatch(
            (0.553, 0.568),
            0.392,
            0.181,
            boxstyle="round,pad=0.008,rounding_size=0.010",
            facecolor=COLORS["blue_light"],
            edgecolor=COLORS["blue"],
            linewidth=1.0,
            zorder=1,
        )
    )
    ax.text(
        0.749,
        0.726,
        f"multi-head self-attention + Dropout({dropout:.1f})",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=COLORS["blue"],
        zorder=3,
    )
    for x, name, edge in (
        (0.574, "Q", COLORS["blue"]),
        (0.650, "K", COLORS["purple"]),
        (0.726, "V", COLORS["cyan"]),
    ):
        box(
            ax,
            x,
            0.655,
            0.058,
            0.042,
            rf"${name}=HW_{name}$",
            face=COLORS["white"],
            edge=edge,
            fontsize=4.45,
            radius=0.004,
            linewidth=0.75,
        )
    box(
        ax,
        0.813,
        0.640,
        0.110,
        0.068,
        rf"split into {nhead} heads"
        "\n"
        rf"each ${seq_len}\times{head_dim}$",
        face=COLORS["white"],
        edge=COLORS["blue"],
        fontsize=4.25,
        radius=0.005,
        linewidth=0.75,
    )
    arrow(ax, (0.784, 0.676), (0.813, 0.676), color=COLORS["blue"], linewidth=0.7)
    ax.text(
        0.749,
        0.610,
        rf"$A_h=\mathrm{{softmax}}(Q_hK_h^\top/\sqrt{{{head_dim}}})V_h$"
        r"  $\rightarrow$  concatenate heads + output projection",
        ha="center",
        va="center",
        fontsize=4.65,
        color=COLORS["dark"],
        zorder=3,
    )
    ax.text(
        0.749,
        0.582,
        "each disk token can read information from all 11 disk tokens",
        ha="center",
        va="center",
        fontsize=4.35,
        color=COLORS["gray"],
        zorder=3,
    )
    arrow(ax, (0.749, 0.568), (0.749, 0.524), linewidth=0.85)

    box(
        ax,
        0.674,
        0.469,
        0.150,
        0.052,
        "residual add + LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.0,
        radius=0.006,
    )
    # First residual skips attention.
    ax.plot(
        [0.681, 0.535, 0.535, 0.674],
        [0.824, 0.824, 0.495, 0.495],
        color=COLORS["gray"],
        linewidth=0.75,
        zorder=2,
    )
    arrow(ax, (0.535, 0.495), (0.674, 0.495), color=COLORS["gray"], linewidth=0.75)
    ax.text(0.551, 0.505, "skip", ha="left", va="bottom", fontsize=4.2, color=COLORS["gray"])
    arrow(ax, (0.749, 0.467), (0.749, 0.429), linewidth=0.85)

    box(
        ax,
        0.613,
        0.321,
        0.272,
        0.105,
        "token-wise feed-forward network\n"
        + rf"Linear ${d_model}\!\rightarrow\!{ff_dim}$"
        + rf"  $\rightarrow$ GELU + Dropout({dropout:.1f})"
        + "\n"
        + rf"Linear ${ff_dim}\!\rightarrow\!{d_model}$"
        + rf"  $\rightarrow$ Dropout({dropout:.1f})",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=5.0,
        radius=0.008,
    )
    ax.text(
        0.749,
        0.306,
        "same MLP is applied independently to every token",
        ha="center",
        va="top",
        fontsize=4.3,
        color=COLORS["gray"],
    )
    arrow(ax, (0.749, 0.319), (0.749, 0.270), linewidth=0.85)

    box(
        ax,
        0.674,
        0.215,
        0.150,
        0.052,
        "residual add + LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.0,
        radius=0.006,
    )
    # Second residual skips the feed-forward network.
    ax.plot(
        [0.824, 0.912, 0.912, 0.824],
        [0.495, 0.495, 0.241, 0.241],
        color=COLORS["gray"],
        linewidth=0.75,
        zorder=2,
    )
    arrow(ax, (0.912, 0.241), (0.824, 0.241), color=COLORS["gray"], linewidth=0.75)
    ax.text(0.922, 0.351, "skip", ha="left", va="center", fontsize=4.2, color=COLORS["gray"], rotation=90)
    arrow(ax, (0.749, 0.213), (0.749, 0.169), linewidth=0.85)

    box(
        ax,
        0.681,
        0.112,
        0.136,
        0.054,
        rf"output $H^{{(\ell)}}$: ${seq_len}\times{d_model}$",
        face=COLORS["green_light"],
        edge=COLORS["green"],
        fontsize=5.2,
        radius=0.006,
    )
    ax.text(
        0.749,
        0.079,
        "Attention mixes information across disks; the FFN transforms each disk feature.",
        ha="center",
        va="center",
        fontsize=4.55,
        color=COLORS["dark"],
    )

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    stems = (
        FIGURE_ROOT / "0930_transformer_architecture_horizontal",
        FIGURE_ROOT / "legacy_transformer_split_horizontal",
    )
    for stem in stems:
        fig.savefig(stem.with_suffix(".pdf"), dpi=600)
        fig.savefig(stem.with_suffix(".svg"))
        fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)

    print(f"figure: {stems[0].with_suffix('.pdf')}")
    print(f"compatibility alias: {stems[1].with_suffix('.pdf')}")
    print(f"checkpoint: {CHECKPOINT}")
    print(f"config: {cfg}")


if __name__ == "__main__":
    main()
