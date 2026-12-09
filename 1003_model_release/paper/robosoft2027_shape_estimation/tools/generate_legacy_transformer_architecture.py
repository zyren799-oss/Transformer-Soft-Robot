#!/usr/bin/env python3
"""Generate the publication-ready architecture of the legacy Transformer.

The dimensions are read from the checkpoint used by the old hidden-layer
inversion experiments.  The drawing documents the actual implementation in
``train_forward_all_disks_transformer.py`` rather than an abstract Transformer.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import torch


PAPER_ROOT = Path(__file__).resolve().parents[1]
FIGURE_ROOT = PAPER_ROOT / "figures"
CHECKPOINT = Path(
    "/home/robot/undergraduation program/PCS & Cosserat 2/"
    "NN_forward_results_transformer_all_disks_and_orientation/"
    "forward_all_disks_orientation_transformer.pt"
)

COLORS = {
    "dark": "#28323C",
    "gray": "#727B84",
    "light": "#F5F7F8",
    "blue": "#327CB8",
    "blue_light": "#EAF3F9",
    "cyan": "#58AFBF",
    "cyan_light": "#EAF7F8",
    "green": "#3B8D59",
    "green_light": "#EBF5ED",
    "orange": "#DF792C",
    "orange_light": "#FFF1E5",
    "purple": "#705AA7",
    "purple_light": "#F1EDF8",
    "red": "#C84B47",
    "red_light": "#FBEDEC",
    "white": "#FFFFFF",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 7.0,
            "mathtext.fontset": "dejavuserif",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
        }
    )


def box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    face: str,
    edge: str,
    fontsize: float = 6.5,
    linewidth: float = 0.9,
    text_color: str | None = None,
    radius: float = 0.012,
    zorder: int = 2,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=text_color or COLORS["dark"],
        zorder=zorder + 1,
    )
    return patch


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str | None = None,
    style: str = "-|>",
    linestyle: str = "-",
    linewidth: float = 0.9,
    connectionstyle: str = "arc3",
    zorder: int = 3,
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=7.5,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color or COLORS["dark"],
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def panel(ax, x: float, width: float, title: str, color: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, 0.18),
            width,
            0.74,
            boxstyle="round,pad=0.007,rounding_size=0.012",
            facecolor=COLORS["white"],
            edgecolor=color,
            linewidth=1.0,
            zorder=0,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, 0.84),
            width,
            0.08,
            boxstyle="round,pad=0.007,rounding_size=0.012",
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            zorder=1,
        )
    )
    ax.text(
        x + width / 2,
        0.88,
        title,
        ha="center",
        va="center",
        color=COLORS["white"],
        fontsize=5.75,
        fontweight="bold",
        zorder=2,
    )


def main() -> None:
    configure_style()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    parameter_count = sum(
        tensor.numel() for tensor in checkpoint["model_state_dict"].values()
    )
    if cfg.get("chain_koopman", False):
        raise ValueError("diagram assumes the deployed legacy checkpoint has no Koopman head")

    d_model = int(cfg["d_model"])
    nhead = int(cfg["nhead"])
    layers = int(cfg["num_layers"])
    ff_dim = int(cfg["ff_dim"])
    dropout = float(cfg["dropout"])
    seq_len = int(cfg["seq_len"])
    in_dim = int(cfg["in_dim"])

    fig, ax = plt.subplots(figsize=(7.15, 2.72))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.968,
        "Legacy ordered-token Transformer surrogate",
        ha="center",
        va="center",
        fontsize=7.8,
        color=COLORS["dark"],
        fontweight="bold",
    )
    panel(ax, 0.012, 0.260, "(a) Command-to-token encoding", COLORS["blue"])
    panel(ax, 0.289, 0.410, "(b) Shared Transformer backbone", COLORS["green"])
    panel(ax, 0.716, 0.272, "(c) Position and direction heads", COLORS["orange"])

    # Panel (a): exact seven-dimensional token definition.
    box(
        ax,
        0.034,
        0.702,
        0.216,
        0.075,
        r"pull $L_{act}$  +  rotations $\alpha_{2:11}$",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=6.5,
    )
    arrow(ax, (0.142, 0.700), (0.142, 0.655))
    box(
        ax,
        0.027,
        0.525,
        0.230,
        0.128,
        rf"{seq_len} ordered disk tokens, each $\mathbf{{x}}_j\in\mathbb{{R}}^{in_dim}$"
        "\n"
        r"$[0,L_{act},\sin\alpha_j,\cos\alpha_j,$"
        "\n"
        r"$\Delta\alpha_j/180,\;j/10,\;b_j]$",
        face=COLORS["cyan_light"],
        edge=COLORS["cyan"],
        fontsize=4.95,
    )
    arrow(ax, (0.142, 0.523), (0.142, 0.475))
    box(
        ax,
        0.036,
        0.360,
        0.212,
        0.112,
        rf"standardize + Linear ${in_dim}\!\rightarrow\!{d_model}$"
        "\nLayerNorm"
        "\n+ learned position embedding",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.85,
    )
    arrow(ax, (0.142, 0.358), (0.142, 0.300))
    box(
        ax,
        0.064,
        0.238,
        0.156,
        0.060,
        rf"$H^{{(0)}}\in\mathbb{{R}}^{{{seq_len}\times{d_model}}}$",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=6.5,
    )

    # Panel (b): six actual PyTorch encoder blocks with the layer-2 tap.
    y_flow = 0.668
    enc_x = [0.306, 0.373, 0.474, 0.564, 0.635]
    enc_w = [0.055, 0.055, 0.074, 0.062, 0.048]
    enc_labels = ["Enc. 1", "Enc. 2", r"$H^{(2)}$", "Enc. 3--5", "Enc. 6"]
    enc_faces = [
        COLORS["green_light"],
        COLORS["green_light"],
        COLORS["orange_light"],
        COLORS["green_light"],
        COLORS["green_light"],
    ]
    enc_edges = [
        COLORS["green"],
        COLORS["green"],
        COLORS["orange"],
        COLORS["green"],
        COLORS["green"],
    ]
    for x, width, label, face, edge in zip(
        enc_x, enc_w, enc_labels, enc_faces, enc_edges
    ):
        box(
            ax,
            x,
            y_flow,
            width,
            0.080,
            label,
            face=face,
            edge=edge,
            fontsize=5.3,
        )
    for index in range(len(enc_x) - 1):
        arrow(
            ax,
            (enc_x[index] + enc_w[index], y_flow + 0.040),
            (enc_x[index + 1], y_flow + 0.040),
        )
    ax.text(
        0.511,
        0.777,
        rf"$H^{{(\ell)}}\in\mathbb{{R}}^{{{seq_len}\times{d_model}}}$ for every block",
        ha="center",
        va="center",
        fontsize=5.8,
        color=COLORS["gray"],
    )

    ax.text(
        0.494,
        0.600,
        "one encoder block",
        ha="center",
        va="center",
        fontsize=5.7,
        color=COLORS["gray"],
    )
    detail_y = 0.446
    box(
        ax,
        0.316,
        detail_y,
        0.092,
        0.102,
        f"{nhead}-head\nself-attention",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=5.7,
    )
    box(
        ax,
        0.430,
        detail_y,
        0.078,
        0.102,
        "Add &\nNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=5.25,
    )
    box(
        ax,
        0.530,
        detail_y,
        0.100,
        0.102,
        "FFN + GELU\n" + rf"{d_model} $\rightarrow$ {ff_dim} $\rightarrow$ {d_model}",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=4.25,
    )
    box(
        ax,
        0.649,
        detail_y,
        0.034,
        0.102,
        "Add &\nNorm",
        face=COLORS["light"],
        edge=COLORS["gray"],
        fontsize=4.65,
    )
    arrow(ax, (0.408, detail_y + 0.051), (0.430, detail_y + 0.051))
    arrow(ax, (0.508, detail_y + 0.051), (0.530, detail_y + 0.051))
    arrow(ax, (0.630, detail_y + 0.051), (0.649, detail_y + 0.051))
    ax.text(
        0.500,
        0.405,
        f"Dropout {dropout:.1f} in attention, FFN, and output MLPs",
        ha="center",
        va="center",
        fontsize=5.45,
        color=COLORS["gray"],
    )
    box(
        ax,
        0.375,
        0.282,
        0.238,
        0.074,
        rf"shared encoded sequence $H^{{(6)}}\in\mathbb{{R}}^{{{seq_len}\times{d_model}}}$",
        face=COLORS["green_light"],
        edge=COLORS["green"],
        fontsize=6.0,
    )
    arrow(ax, (0.659, y_flow), (0.556, 0.358), connectionstyle="arc3,rad=0.10")

    # Panel (c): actual two-head implementation.
    arrow(ax, (0.683, y_flow + 0.040), (0.735, 0.642), connectionstyle="arc3,rad=-0.08")
    arrow(ax, (0.683, y_flow + 0.040), (0.866, 0.642), connectionstyle="arc3,rad=-0.10")
    box(
        ax,
        0.735,
        0.590,
        0.112,
        0.104,
        "tokens 2--11\n(token-wise)",
        face=COLORS["blue_light"],
        edge=COLORS["blue"],
        fontsize=5.75,
    )
    box(
        ax,
        0.866,
        0.590,
        0.104,
        0.104,
        "last token\n(readout)",
        face=COLORS["purple_light"],
        edge=COLORS["purple"],
        fontsize=5.75,
    )
    arrow(ax, (0.791, 0.588), (0.791, 0.530))
    arrow(ax, (0.918, 0.588), (0.918, 0.530))
    box(
        ax,
        0.732,
        0.414,
        0.118,
        0.114,
        "position MLP\nLN → 320\nGELU / Dropout → 3",
        face=COLORS["orange_light"],
        edge=COLORS["orange"],
        fontsize=4.55,
    )
    box(
        ax,
        0.861,
        0.414,
        0.114,
        0.114,
        "direction MLP\nLN → 320\nGELU / Dropout → 3",
        face=COLORS["orange_light"],
        edge=COLORS["orange"],
        fontsize=4.45,
    )
    arrow(ax, (0.791, 0.412), (0.791, 0.354))
    arrow(ax, (0.918, 0.412), (0.918, 0.354))
    box(
        ax,
        0.733,
        0.245,
        0.116,
        0.107,
        "de-standardize\n" + r"$\hat P\in\mathbb{R}^{10\times3}$ cm",
        face=COLORS["light"],
        edge=COLORS["orange"],
        fontsize=5.6,
    )
    box(
        ax,
        0.861,
        0.245,
        0.114,
        0.107,
        "de-standardize\n+ unit normalize\n" + r"$\hat d\in\mathbb{S}^{2}$",
        face=COLORS["light"],
        edge=COLORS["orange"],
        fontsize=5.2,
    )

    # Online hidden-state inversion is an inference-time hook, not a trainable head.
    box(
        ax,
        0.294,
        0.010,
        0.688,
        0.130,
        r"Online hidden-state inversion: measured tip $(p^*,d^*)$  $\rightarrow$  terminal-pose loss"
        "\n"
        rf"optimize bounded $\Delta H^{{(2)}}\in\mathbb{{R}}^{{{seq_len}\times{d_model}}}$ only"
        "\n"
        f"commanded actuation and all {parameter_count / 1e6:.2f} M network parameters remain fixed",
        face=COLORS["red_light"],
        edge=COLORS["red"],
        fontsize=4.75,
        linewidth=0.9,
    )
    arrow(
        ax,
        (0.440, 0.134),
        (0.511, y_flow - 0.006),
        color=COLORS["red"],
        linestyle="--",
        linewidth=1.05,
        connectionstyle="arc3,rad=-0.15",
    )
    ax.text(
        0.421,
        0.194,
        "pose gradient",
        ha="center",
        va="center",
        fontsize=5.2,
        color=COLORS["red"],
    )

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    for extension, kwargs in (
        ("pdf", {}),
        ("svg", {}),
        ("png", {"dpi": 320}),
    ):
        fig.savefig(
            FIGURE_ROOT / f"legacy_transformer_architecture.{extension}",
            facecolor="white",
            **kwargs,
        )
    plt.close(fig)
    print(f"checkpoint: {CHECKPOINT}")
    print(f"config: {cfg}")
    print(f"parameters: {parameter_count}")
    print(f"figure: {FIGURE_ROOT / 'legacy_transformer_architecture.pdf'}")


if __name__ == "__main__":
    main()
