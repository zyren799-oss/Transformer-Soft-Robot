#!/usr/bin/env python3
"""Plot representative N0 shape estimates from the 250-case unloaded test."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/no_load_250/state_estimation"
ARRAYS = RESULTS / "state_estimation_arrays.npz"
OUTPUT_STEM = RESULTS / "no_load_n0_shape_examples_2x2"

SERIES = (
    ("Ground Truth", "truth_cm", "#202020", 2.4, "o"),
    ("1003", "n0_transformer_estimated_cm", "#2878B5", 1.7, "o"),
    ("MLP", "n0_mlp_estimated_cm", "#E07A1F", 1.5, "s"),
    ("Physics", "n0_physics_estimated_cm", "#4A9D6F", 1.5, "^"),
)


def farthest_examples(tips: np.ndarray, count: int = 4) -> list[int]:
    center = tips.mean(axis=0)
    selected = [int(np.argmax(np.linalg.norm(tips - center, axis=1)))]
    while len(selected) < count:
        distance = np.min(
            np.stack(
                [np.linalg.norm(tips - tips[index], axis=1) for index in selected]
            ),
            axis=0,
        )
        distance[selected] = -np.inf
        selected.append(int(np.argmax(distance)))
    return selected


def equal_axes(axis, points: np.ndarray) -> None:
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = 0.5 * (lower + upper)
    radius = max(0.5 * np.max(upper - lower), 1.0)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] + radius, center[2] - radius)
    axis.set_box_aspect((1, 1, 1))


def main() -> None:
    arrays = np.load(ARRAYS)
    examples = farthest_examples(arrays["truth_cm"][:, -1])
    pulls_mm = arrays["pulls_m"].reshape(-1) * 1000.0

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8.5,
            "savefig.dpi": 300,
        }
    )
    figure = plt.figure(figsize=(7.2, 7.3))
    legend_handles = None
    for panel, sample in enumerate(examples, start=1):
        axis = figure.add_subplot(2, 2, panel, projection="3d")
        handles = []
        all_points = []
        for label, key, color, width, marker in SERIES:
            shape_mm = np.concatenate(
                (np.zeros((1, 3)), arrays[key][sample]), axis=0
            ) * 10.0
            line, = axis.plot(
                *shape_mm.T,
                color=color,
                lw=width,
                marker=marker,
                ms=3.0 if label == "Ground Truth" else 2.4,
                label=label,
                alpha=0.96,
            )
            handles.append(line)
            all_points.append(shape_mm)
        if legend_handles is None:
            legend_handles = handles
        equal_axes(axis, np.concatenate(all_points, axis=0))
        axis.set_title(f"Case {sample + 1}   pull={pulls_mm[sample]:.1f} mm", pad=1)
        axis.set_xlabel("X (mm)", labelpad=0)
        axis.set_ylabel("Y (mm)", labelpad=0)
        axis.set_zlabel("Z downward (mm)", labelpad=0)
        axis.tick_params(pad=-2, labelsize=7)
        axis.view_init(elev=22, azim=-58)
        axis.grid(True, alpha=0.25)

    figure.legend(
        legend_handles,
        [handle.get_label() for handle in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncols=4,
        frameon=False,
    )
    figure.subplots_adjust(
        left=0.01, right=0.99, bottom=0.02, top=0.92, wspace=0.03, hspace=0.19
    )
    for suffix in ("png", "pdf"):
        figure.savefig(OUTPUT_STEM.with_suffix(f".{suffix}"), bbox_inches="tight")
    plt.close(figure)
    (RESULTS / "no_load_n0_shape_examples_indices.json").write_text(
        json.dumps({"one_based_case_indices": [i + 1 for i in examples]}, indent=2),
        encoding="utf-8",
    )
    print(OUTPUT_STEM.with_suffix(".png"))
    print([i + 1 for i in examples])


if __name__ == "__main__":
    main()
