#!/usr/bin/env python3
"""Draw the legacy network with an explicitly expanded Transformer block."""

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


def panel(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    color: str,
) -> None:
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
    header_height = 0.062
    ax.add_patch(
        FancyBboxPatch(
            (x, y + height - header_height),
            width,
            header_height,
            boxstyle="round,pad=0.006,rounding_size=0.010",
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            zorder=1,
        )
    )
    ax.text(
        x + width / 2,
        y + height - header_height / 2,
        title,
        ha="center",
        va="center",
        color=COLORS["white"],
        fontsize=6.4,
        fontweight="bold",
        zorder=2,
    )


def save(fig: plt.Figure) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / "legacy_transformer_architecture_detailed"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=320, facecolor="white")
    plt.close(fig)


def main() -> None:
    configure_style()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    d_model = int(cfg["d_model"])
    nhead = int(cfg["nhead"])
    ff_dim = int(cfg["ff_dim"])
    seq_len = int(cfg["seq_len"])
    in_dim = int(cfg["in_dim"])
    layers = int(cfg["num_layers"])
    dropout = float(cfg["dropout"])
    parameters = sum(
        value.numel() for value in checkpoint["model_state_dict"].values()
    )
    head_dim = d_model // nhead

    fig, ax = plt.subplots(figsize=(7.15, 3.60))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.978,
        "Legacy Transformer surrogate: network and encoder-block detail",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=COLORS["dark"],
    )

    # ------------------------------------------------------------------
    # (a) End-to-end model: this row shows all six encoder blocks and heads.
    # ------------------------------------------------------------------
    panel(
        ax,
        0.012,
        0.690,
        0.976,
        0.245,
        f"(a) End-to-end forward model  ·  {layers} encoder blocks  ·  {parameters / 1e6:.2f} M parameters",
        COLORS["green"],
    )
    y = 0.748
    height = 0.078
    stages = [
        (0.026, 0.092, r"$L_{act},\alpha_{2:11}$", COLORS["blue_light"], COLORS["blue"]),
        (
            0.142,
            0.100,
            rf"tokenize\n${seq_len}\times{in_dim}$",
            COLORS["cyan_light"],
            COLORS["cyan"],
        ),
        (
            0.267,
            0.116,
            rf"standardize + embed\n${in_dim}\!\to\!{d_model}$ + position",
            COLORS["purple_light"],
            COLORS["purple"],
        ),
        (
            0.411,
            0.094,
            "Encoder\nblocks 1--2",
            COLORS["green_light"],
            COLORS["green"],
        ),
        (
            0.531,
            0.080,
            rf"$H^{{(2)}}$\n${seq_len}\times{d_model}$",
            COLORS["orange_light"],
            COLORS["orange"],
        ),
        (
            0.638,
            0.094,
            "Encoder\nblocks 3--6",
            COLORS["green_light"],
            COLORS["green"],
        ),
    ]
    for x, width, label, face, edge in stages:
        # Split literal newlines from raw math strings used above.
        label = label.replace(r"\n", "\n")
        box(
            ax,
            x,
            y,
            width,
            height,
            label,
            face=face,
            edge=edge,
            fontsize=5.2,
        )
    for first, second in zip(stages[:-1], stages[1:]):
        arrow(
            ax,
            (first[0] + first[1], y + height / 2),
            (second[0], y + height / 2),
        )

    # Split the final encoded sequence into the two actual prediction heads.
    junction = (0.758, y + height / 2)
    arrow(ax, (0.732, junction[1]), junction, style="-")
    ax.plot(junction[0], junction[1], "o", ms=2.4, color=COLORS["dark"], zorder=4)
    box(
        ax,
        0.786,
        0.792,
        0.090,
        0.060,
        "tokens 2--11\nposition MLP",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=4.7,
    )
    box(
        ax,
        0.895,
        0.792,
        0.080,
        0.060,
        "last token\ndirection MLP",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.45,
    )
    arrow(ax, junction, (0.786, 0.822), connectionstyle="arc3,rad=-0.12")
    # Route the direction branch above both head boxes so it does not cross the
    # position-head label.
    ax.plot(
        [junction[0], junction[0], 0.935],
        [junction[1], 0.866, 0.866],
        color=COLORS["dark"],
        linewidth=0.9,
        zorder=3,
    )
    arrow(ax, (0.935, 0.866), (0.935, 0.854))
    box(
        ax,
        0.786,
        0.710,
        0.090,
        0.052,
        r"$\hat P\in\mathbb{R}^{10\times3}$ cm",
        face=COLORS["light"],
        edge=COLORS["orange"],
        fontsize=5.0,
    )
    box(
        ax,
        0.895,
        0.710,
        0.080,
        0.052,
        r"$\hat d\in\mathbb{S}^{2}$",
        face=COLORS["light"],
        edge=COLORS["orange"],
        fontsize=5.0,
    )
    arrow(ax, (0.831, 0.790), (0.831, 0.764))
    arrow(ax, (0.935, 0.790), (0.935, 0.764))

    # ------------------------------------------------------------------
    # (b) One TransformerEncoderLayer expanded down to Q/K/V and FFN.
    # PyTorch's default post-norm arrangement is shown exactly.
    # ------------------------------------------------------------------
    panel(
        ax,
        0.012,
        0.112,
        0.976,
        0.545,
        f"(b) Transformer encoder block $\ell$ expanded  ·  repeated {layers} times",
        COLORS["blue"],
    )

    # Input hidden sequence.
    box(
        ax,
        0.025,
        0.350,
        0.070,
        0.090,
        rf"$H^{{(\ell-1)}}$\n${seq_len}\times{d_model}$".replace(r"\n", "\n"),
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.6,
    )

    # Separate learned projections for Q, K and V.
    qkv_y = [0.474, 0.367, 0.260]
    qkv_names = ["Q", "K", "V"]
    qkv_colors = [COLORS["blue"], COLORS["purple"], COLORS["cyan"]]
    for qy, name, color in zip(qkv_y, qkv_names, qkv_colors):
        box(
            ax,
            0.130,
            qy,
            0.073,
            0.061,
            rf"$W_{name}H$\n$8\times{head_dim}$".replace(r"\n", "\n"),
            face=COLORS["light"],
            edge=color,
            fontsize=5.0,
        )
        arrow(
            ax,
            (0.095, 0.395),
            (0.130, qy + 0.0305),
            color=color,
            connectionstyle="arc3,rad=0.0",
        )

    # Eight-head scaled dot-product attention.
    box(
        ax,
        0.246,
        0.248,
        0.196,
        0.286,
        "",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=5.0,
    )
    ax.text(
        0.344,
        0.505,
        f"Multi-head self-attention ({nhead} heads)",
        ha="center",
        va="center",
        fontsize=5.45,
        color=COLORS["dark"],
    )
    box(
        ax,
        0.269,
        0.390,
        0.150,
        0.078,
        rf"head $h$:  $A_h=\mathrm{{softmax}}\!\left(\frac{{Q_hK_h^\top}}{{\sqrt{{{head_dim}}}}}\right)V_h$",
        face=COLORS["white"],
        edge=COLORS["blue"],
        fontsize=4.55,
        radius=0.008,
    )
    ax.text(
        0.344,
        0.355,
        r"$h=1,\ldots,8$ computed in parallel",
        ha="center",
        va="center",
        fontsize=5.0,
        color=COLORS["gray"],
    )
    ax.text(
        0.344,
        0.310,
        f"attention dropout = {dropout:.1f}",
        ha="center",
        va="center",
        fontsize=4.9,
        color=COLORS["gray"],
    )
    for qy, color in zip(qkv_y, qkv_colors):
        arrow(
            ax,
            (0.203, qy + 0.0305),
            (0.246, 0.391),
            color=color,
            connectionstyle="arc3,rad=0.0",
        )

    box(
        ax,
        0.467,
        0.350,
        0.090,
        0.090,
        r"Concat$(A_1{:}A_8)$\n$\times W_O$".replace(r"\n", "\n"),
        face=COLORS["cyan_light"],
        edge=COLORS["cyan"],
        fontsize=5.0,
    )
    arrow(ax, (0.442, 0.395), (0.467, 0.395))

    box(
        ax,
        0.590,
        0.350,
        0.082,
        0.090,
        "residual add\n+ LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=4.9,
    )
    arrow(ax, (0.557, 0.395), (0.590, 0.395))
    # Residual path around the attention sublayer.
    arrow(
        ax,
        (0.060, 0.442),
        (0.631, 0.442),
        color=COLORS["gray"],
        style="-|>",
        connectionstyle="arc3,rad=-0.19",
        linewidth=0.8,
    )
    ax.text(
        0.485,
        0.555,
        "residual path",
        ha="center",
        va="center",
        fontsize=4.7,
        color=COLORS["gray"],
    )

    box(
        ax,
        0.707,
        0.296,
        0.128,
        0.198,
        "feed-forward network\n"
        rf"Linear ${d_model}\!\to\!{ff_dim}$"
        "\nGELU + Dropout"
        "\n"
        rf"Linear ${ff_dim}\!\to\!{d_model}$",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=5.0,
    )
    arrow(ax, (0.672, 0.395), (0.707, 0.395))

    box(
        ax,
        0.871,
        0.350,
        0.082,
        0.090,
        "residual add\n+ LayerNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=4.9,
    )
    arrow(ax, (0.835, 0.395), (0.871, 0.395))
    # Residual path around the FFN sublayer.
    arrow(
        ax,
        (0.631, 0.347),
        (0.912, 0.347),
        color=COLORS["gray"],
        style="-|>",
        connectionstyle="arc3,rad=0.25",
        linewidth=0.8,
    )
    ax.text(
        0.774,
        0.236,
        "residual path",
        ha="center",
        va="center",
        fontsize=4.7,
        color=COLORS["gray"],
    )
    arrow(ax, (0.953, 0.395), (0.979, 0.395))
    ax.text(
        0.979,
        0.445,
        rf"$H^{{(\ell)}}$\n${seq_len}\times{d_model}$".replace(r"\n", "\n"),
        ha="right",
        va="center",
        fontsize=5.25,
        color=COLORS["dark"],
    )

    # Online inverse-gradient hook.  The dashed connection ends precisely at H2.
    box(
        ax,
        0.225,
        0.012,
        0.750,
        0.064,
        r"Online inversion: measured terminal position and direction $\rightarrow$ terminal-pose loss"
        "\n"
        rf"optimize bounded $\Delta H^{{(2)}}\in\mathbb{{R}}^{{{seq_len}\times{d_model}}}$ only; commanded controls and all weights are frozen",
        face=COLORS["red_light"],
        edge=COLORS["red"],
        fontsize=4.75,
    )
    arrow(
        ax,
        (0.590, 0.076),
        (0.571, y - 0.002),
        color=COLORS["red"],
        linestyle="--",
        linewidth=1.0,
        connectionstyle="arc3,rad=-0.07",
    )
    ax.text(
        0.553,
        0.094,
        "pose gradient",
        ha="center",
        va="center",
        fontsize=4.7,
        color=COLORS["red"],
    )

    save(fig)
    print(f"checkpoint: {CHECKPOINT}")
    print(f"model_config: {cfg}")
    print(f"parameters: {parameters}")
    print(f"figure: {FIGURE_ROOT / 'legacy_transformer_architecture_detailed.pdf'}")


if __name__ == "__main__":
    main()
