#!/usr/bin/env python3
"""Generate grouped 3-D previews for every usable 0429 physical capture."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = PROJECT_ROOT / "python"
REPORT_PATH = PROJECT_ROOT / "reports" / "legacy_orientation_sim_selected_pose_inversion.json"
DEFAULT_OUTPUT = PAPER_ROOT / "figures" / "real_shape_examples_all"

sys.path.insert(0, str(PYTHON_ROOT))

from compare_legacy_transformer_uiuc_gatech import (  # noqa: E402
    LegacyTipPoseGradientStateEstimator,
)
from compare_post_input_latent_inversion_uiuc_gatech import (  # noqa: E402
    LatentConfig,
    LegacyHiddenAdapter,
    invert_hidden,
)
from estimate_state_from_tip_pose import EstimatorConfig  # noqa: E402
from evaluate_large_transformer_real_datasets import load_0429  # noqa: E402
from validate_encoder1_latent_inversion_on_0429 import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_ORIENTATION_UTILS,
)


GROUP_ORDER = [
    "parallel_0429",
    "6_90_0429",
    "6_90_9_-90_0429",
    "5_90_6_90_0429",
    "789_-90_0429",
    "3_-90_6_90_8_-90_0429",
]

GROUP_LABELS = {
    "parallel_0429": "parallel",
    "6_90_0429": r"$D_6=90^\circ$",
    "6_90_9_-90_0429": r"$D_6=90^\circ, D_9=-90^\circ$",
    "5_90_6_90_0429": r"$D_5=90^\circ, D_6=90^\circ$",
    "789_-90_0429": r"$D_{7:9}=-90^\circ$",
    "3_-90_6_90_8_-90_0429": r"$D_3=-90^\circ, D_6=90^\circ, D_8=-90^\circ$",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--title-stat",
        choices=["max", "p90"],
        default="p90",
        help="second error statistic displayed in each subplot title",
    )
    parser.add_argument("--json", action="store_true", help="print compact preview data as JSON")
    return parser.parse_args()


def add_base(points: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros((1, 3), dtype=points.dtype), points], axis=0)


def equalize_3d(ax, points: np.ndarray) -> None:
    minima = points.min(axis=0)
    maxima = points.max(axis=0)
    center = (minima + maxima) / 2.0
    radius = max(float((maxima - minima).max()) / 2.0, 1.0) * 1.06
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def compute(device: str) -> tuple[dict, dict]:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    arrays = load_0429(DEFAULT_DATA_ROOT, DEFAULT_ORIENTATION_UTILS)
    estimator = LegacyTipPoseGradientStateEstimator(
        Path(report["protocol"]["checkpoint"]),
        device=device,
        config=EstimatorConfig(steps=1),
    )
    adapter = LegacyHiddenAdapter(estimator, latent_depth=2)
    result = invert_hidden(
        adapter,
        arrays["pulls"],
        arrays["angles"],
        arrays["truth"][:, -1],
        arrays["directions"],
        LatentConfig(**report["selection"]["selected_config"]),
    )
    return arrays, result


def make_case_data(arrays: dict, result: dict) -> list[dict]:
    truth = np.asarray(arrays["truth"])
    prior = np.asarray(result["prior_shape_cm"])
    refined = np.asarray(result["estimated_shape_cm"])
    cases = []
    for index, record_id in enumerate(arrays["record_ids"]):
        group, capture = record_id.split("/", 1)
        prior_errors = 10.0 * np.linalg.norm(prior[index] - truth[index], axis=1)
        refined_errors = 10.0 * np.linalg.norm(refined[index] - truth[index], axis=1)
        cases.append(
            {
                "index": index + 1,
                "group": group,
                "capture": capture,
                "pull_mm": float(arrays["pulls"][index, 0] * 1000.0),
                "angles_deg": np.asarray(arrays["angles"][index]).round(4).tolist(),
                "measured_direction": np.asarray(arrays["directions"][index]).round(5).tolist(),
                "measured": add_base(truth[index]).round(4).tolist(),
                "prior": add_base(prior[index]).round(4).tolist(),
                "refined": add_base(refined[index]).round(4).tolist(),
                "prior_mean_mm": float(prior_errors.mean()),
                "refined_mean_mm": float(refined_errors.mean()),
                "refined_p90_mm": float(np.percentile(refined_errors, 90)),
                "refined_max_mm": float(refined_errors.max()),
                "refined_tip_mm": float(refined_errors[-1]),
                "refined_orientation_deg": float(result["estimated_direction_error_deg"][index]),
            }
        )
    return cases


def render_group(
    group: str, cases: list[dict], output_dir: Path, title_stat: str
) -> None:
    rows = [case for case in cases if case["group"] == group]
    fig = plt.figure(figsize=(7.15, 4.55))
    for panel, case in enumerate(rows, start=1):
        ax = fig.add_subplot(2, 3, panel, projection="3d")
        measured = np.asarray(case["measured"])
        prior = np.asarray(case["prior"])
        refined = np.asarray(case["refined"])
        ax.plot(*measured.T, "-o", color="#151515", markersize=2.5, linewidth=1.35, label="measured")
        ax.plot(*prior.T, "--o", color="#7B838C", markersize=2.0, linewidth=1.0, label="direct")
        ax.plot(*refined.T, "-o", color="#2879B9", markersize=2.3, linewidth=1.25, label="refined")
        equalize_3d(ax, np.concatenate([measured, prior, refined], axis=0))
        second_label = "P90" if title_stat == "p90" else "max"
        second_value = case["refined_p90_mm"] if title_stat == "p90" else case["refined_max_mm"]
        ax.set_title(
            f"{case['pull_mm']:.0f} mm | mean {case['refined_mean_mm']:.2f} mm | "
            f"{second_label} {second_value:.2f} mm",
            fontsize=8,
            pad=1,
        )
        ax.set_xlabel("x (cm)", labelpad=-2)
        ax.set_ylabel("y (cm)", labelpad=-2)
        ax.set_zlabel("z (cm)", labelpad=-2)
        ax.tick_params(labelsize=6, pad=-1)
        ax.view_init(elev=22, azim=-54)
        ax.grid(True, linewidth=0.35, alpha=0.35)
    if len(rows) < 6:
        for panel in range(len(rows) + 1, 7):
            ax = fig.add_subplot(2, 3, panel)
            ax.axis("off")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"0429 physical data: {GROUP_LABELS[group]}", fontsize=10, y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.10, wspace=0.02, hspace=0.22)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = group.removesuffix("_0429")
    fig.savefig(output_dir / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    arrays, result = compute(args.device)
    cases = make_case_data(arrays, result)
    for group in GROUP_ORDER:
        render_group(group, cases, args.output_dir, args.title_stat)
    manifest = {
        "method": "legacy pose Transformer, encoder-block-2 hidden-state inversion",
        "subplot_title_statistic": args.title_stat,
        "num_cases": len(cases),
        "groups": GROUP_ORDER,
        "cases": cases,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    else:
        print(f"Wrote {len(cases)} previews to {args.output_dir}")


if __name__ == "__main__":
    main()
