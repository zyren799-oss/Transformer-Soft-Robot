#!/usr/bin/env python3
"""Render every physical and MuJoCo shape case for the 1003 model.

Each page contains four 3-D comparisons and reports our model's mean/P90 disk
error. Internal dataset date codes are omitted from visible figure text.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


PAPER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_ROOT = PROJECT_ROOT / "reports/unfiltered_from_filtered_best"
FIGURE_ROOT = PAPER_ROOT / "figures/1003"

COLORS = {
    "truth": "#20262E",
    "transformer": "#0072B2",
    "mlp": "#D55E00",
    "physics": "#6C757D",
}

PHYSICAL_GROUP_ORDER = [
    "parallel_0429",
    "6_90_0429",
    "6_90_9_-90_0429",
    "5_90_6_90_0429",
    "789_-90_0429",
    "3_-90_6_90_8_-90_0429",
]

PHYSICAL_GROUP_LABELS = {
    "parallel_0429": "Parallel disks",
    "6_90_0429": r"$D_6=90^\circ$",
    "6_90_9_-90_0429": r"$D_6=90^\circ,\ D_9=-90^\circ$",
    "5_90_6_90_0429": r"$D_5=90^\circ,\ D_6=90^\circ$",
    "789_-90_0429": r"$D_{7:9}=-90^\circ$",
    "3_-90_6_90_8_-90_0429": (
        r"$D_3=-90^\circ,\ D_6=90^\circ,\ D_8=-90^\circ$"
    ),
}

PHYSICAL_GROUP_STEMS = {
    "parallel_0429": "parallel",
    "6_90_0429": "disk6_90",
    "6_90_9_-90_0429": "disk6_90_disk9_minus90",
    "5_90_6_90_0429": "disk5_90_disk6_90",
    "789_-90_0429": "disks7to9_minus90",
    "3_-90_6_90_8_-90_0429": "disk3_minus90_disk6_90_disk8_minus90",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 6.4,
            "axes.titlesize": 6.4,
            "axes.labelsize": 5.6,
            "xtick.labelsize": 4.3,
            "ytick.labelsize": 4.3,
            "legend.fontsize": 5.5,
            "axes.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.015,
        }
    )


def add_base(points: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros((1, 3), dtype=points.dtype), points], axis=0)


def distribution_mm(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    values = 10.0 * np.linalg.norm(prediction - truth, axis=1)
    return {
        "mean": float(values.mean()),
        "p90": float(np.quantile(values, 0.90)),
        "max": float(values.max()),
    }


def equalize_3d(axis: plt.Axes, points: np.ndarray) -> None:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    radius = max(float(np.max(maximum - minimum)) * 0.56, 1.0)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))


def build_cases(arrays_path: Path, identifier_key: str) -> list[dict]:
    arrays = np.load(arrays_path)
    truth = np.asarray(arrays["truth_cm"])
    transformer = np.asarray(arrays["transformer_estimated_cm"])
    mlp = np.asarray(arrays["mlp_estimated_cm"])
    physics = np.asarray(arrays["physics_estimated_cm"])
    identifiers = np.asarray(arrays[identifier_key])
    cases = []
    for index in range(len(truth)):
        identifier = identifiers[index].item()
        case = {
            "source_index": index,
            "identifier": str(identifier),
            "truth": truth[index],
            "transformer": transformer[index],
            "mlp": mlp[index],
            "physics": physics[index],
            "metrics": {
                "transformer": distribution_mm(transformer[index], truth[index]),
                "mlp": distribution_mm(mlp[index], truth[index]),
                "physics": distribution_mm(physics[index], truth[index]),
            },
        }
        cases.append(case)
    return cases


def draw_page(cases: list[dict], page_title: str) -> plt.Figure:
    figure = plt.figure(figsize=(3.45, 3.42))
    for panel, case in enumerate(cases, start=1):
        axis = figure.add_subplot(2, 2, panel, projection="3d")
        shapes = {
            "Ground Truth": add_base(case["truth"]),
            "Ours": add_base(case["transformer"]),
            "MLP": add_base(case["mlp"]),
            "Physics model": add_base(case["physics"]),
        }
        axis.plot(
            *shapes["Ground Truth"].T,
            "-o",
            color=COLORS["truth"],
            markersize=1.65,
            linewidth=1.1,
            label="Ground Truth",
        )
        axis.plot(
            *shapes["Ours"].T,
            "-o",
            color=COLORS["transformer"],
            markersize=1.5,
            linewidth=1.0,
            label="Ours",
        )
        axis.plot(
            *shapes["MLP"].T,
            "--o",
            color=COLORS["mlp"],
            markersize=1.3,
            linewidth=0.85,
            label="MLP",
        )
        axis.plot(
            *shapes["Physics model"].T,
            ":o",
            color=COLORS["physics"],
            markersize=1.2,
            linewidth=0.85,
            label="Physics model",
        )
        equalize_3d(axis, np.concatenate(list(shapes.values()), axis=0))
        metric = case["metrics"]["transformer"]
        axis.set_title(
            f"({chr(96 + panel)}) mean {metric['mean']:.2f}, P90 {metric['p90']:.2f} mm",
            pad=0.0,
        )
        # Keep the four-panel single-column layout readable. Units are stated
        # once in the page title instead of repeating three long axis labels
        # that collide with the lower-row panel titles.
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.set_zlabel("")
        axis.tick_params(pad=-1)
        axis.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        axis.zaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        axis.view_init(elev=22, azim=-54)
        axis.grid(True, linewidth=0.3, alpha=0.30)
    for panel in range(len(cases) + 1, 5):
        axis = figure.add_subplot(2, 2, panel)
        axis.axis("off")
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.006),
        columnspacing=0.85,
        handlelength=1.7,
    )
    figure.suptitle(f"{page_title} (coordinates in cm)", y=0.995, fontsize=7.0)
    figure.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.94,
        bottom=0.13,
        wspace=0.10,
        hspace=0.18,
    )
    return figure


def save_page(
    figure: plt.Figure,
    output_dir: Path,
    stem: str,
    combined_pdf: PdfPages,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_pdf.savefig(figure, bbox_inches="tight", pad_inches=0.015)
    figure.savefig(output_dir / f"{stem}.pdf")
    figure.savefig(output_dir / f"{stem}.png", dpi=400)
    plt.close(figure)


def serializable_case(case: dict) -> dict:
    return {
        "source_index": case["source_index"],
        "identifier": case["identifier"],
        "metrics_mm": case["metrics"],
    }


def render_physical() -> None:
    output_dir = FIGURE_ROOT / "physical_all_previews"
    cases = build_cases(
        REPORT_ROOT / "physical_state_estimation.npz", "record_ids"
    )
    grouped: dict[str, list[dict]] = {group: [] for group in PHYSICAL_GROUP_ORDER}
    for case in cases:
        group = case["identifier"].split("/", 1)[0]
        if group not in grouped:
            raise ValueError(f"unexpected physical configuration: {group}")
        grouped[group].append(case)

    pages = []
    output_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_dir / "physical_all_cases.pdf") as combined:
        for group in PHYSICAL_GROUP_ORDER:
            rows = grouped[group]
            for start in range(0, len(rows), 4):
                page_rows = rows[start : start + 4]
                page_number = start // 4 + 1
                stem = f"{PHYSICAL_GROUP_STEMS[group]}_page_{page_number:02d}"
                title = f"Physical captures: {PHYSICAL_GROUP_LABELS[group]}"
                figure = draw_page(page_rows, title)
                save_page(figure, output_dir, stem, combined)
                pages.append(
                    {
                        "file_stem": stem,
                        "configuration": PHYSICAL_GROUP_LABELS[group],
                        "cases": [serializable_case(case) for case in page_rows],
                    }
                )
    manifest = {
        "population": "physical robot captures",
        "num_cases": len(cases),
        "cases_per_page": 4,
        "subplot_statistic": "Ours mean and P90 disk error",
        "visible_date_codes": False,
        "pages": pages,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def render_simulation() -> None:
    output_dir = FIGURE_ROOT / "simulation_all_previews"
    cases = build_cases(
        REPORT_ROOT / "simulation_state_estimation.npz", "sample_ids"
    )
    pages = []
    output_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_dir / "simulation_all_cases.pdf") as combined:
        for start in range(0, len(cases), 4):
            page_rows = cases[start : start + 4]
            page_number = start // 4 + 1
            stem = f"simulation_page_{page_number:02d}"
            title = (
                f"Independent simulation cases {start + 1}–"
                f"{start + len(page_rows)}"
            )
            figure = draw_page(page_rows, title)
            save_page(figure, output_dir, stem, combined)
            pages.append(
                {
                    "file_stem": stem,
                    "display_case_range": [start + 1, start + len(page_rows)],
                    "cases": [serializable_case(case) for case in page_rows],
                }
            )
    manifest = {
        "population": "independent MuJoCo equilibria",
        "num_cases": len(cases),
        "cases_per_page": 4,
        "subplot_statistic": "Ours mean and P90 disk error",
        "pages": pages,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    configure_style()
    render_physical()
    render_simulation()
    print(
        f"Saved all physical and simulation previews under {FIGURE_ROOT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
