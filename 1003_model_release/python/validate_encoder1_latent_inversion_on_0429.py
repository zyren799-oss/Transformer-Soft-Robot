#!/usr/bin/env python3
"""Independent 0429 validation of UIUC-selected Encoder-1 latent inversion."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from compare_legacy_transformer_uiuc_gatech import (
    DEFAULT_LEGACY_POSITION_CHECKPOINT,
    LegacyTipPoseGradientStateEstimator,
    shape_metrics,
)
from compare_post_input_latent_inversion_uiuc_gatech import (
    CONFIGS,
    LegacyHiddenAdapter,
    NewHiddenAdapter,
    invert_hidden,
)
from estimate_state_from_tip_pose import (
    DEFAULT_CHECKPOINT as DEFAULT_NEW_CHECKPOINT,
    EstimatorConfig,
    TipPoseGradientStateEstimator,
)
from validate_uiuc_gatech_tip_pose import summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = PROJECT_ROOT.parent / "experiment_0429"
DEFAULT_DATA_ROOT = LEGACY_ROOT / "0429"
DEFAULT_ORIENTATION_UTILS = LEGACY_ROOT / "0429_orientation_utils.py"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "encoder1_latent_inversion_0429.json"
TARGET_MM = 5.4


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_records(data_root: Path, orientation_utils: Path) -> list[dict]:
    orientation = load_module("orientation_0429_encoder1_validation", orientation_utils)
    records: list[dict] = []
    dataset_dirs = sorted(
        path for path in data_root.iterdir() if path.is_dir() and path.name.endswith("_0429")
    )
    for dataset_dir in dataset_dirs:
        angles = orientation.parse_folder_angles_deg(dataset_dir.name, negate=True)
        captures = orientation.list_dataset_captures(dataset_dir)
        for capture_index, capture_dir in enumerate(captures):
            record = orientation.load_capture_record(
                capture_dir,
                dataset_dir.name,
                capture_index,
                negate_angles=True,
            )
            if record["nominal_lact_mm"] is None:
                continue
            measured = orientation.parse_measured_disks_cm(
                Path(record["transformed_log_path"])
            )
            direction = np.asarray(
                record["orientation_estimator_unit"], dtype=np.float32
            )
            if measured.shape != (10, 3) or direction.shape != (3,):
                raise ValueError(
                    f"unexpected record shapes for {dataset_dir.name}/{capture_dir.name}"
                )
            records.append(
                {
                    "dataset": dataset_dir.name,
                    "capture": capture_dir.name,
                    "pull_m": float(record["nominal_lact_mm"]) / 1000.0,
                    "angles_deg": np.asarray(angles, dtype=np.float32),
                    "measured_disks_cm": measured.astype(np.float32),
                    "tip_direction": direction,
                    "meta_path": record["meta_path"],
                    "transformed_log_path": record["transformed_log_path"],
                }
            )
    return records


def fixed_config(name: str):
    for config in CONFIGS:
        if config.name == name:
            return config
    raise KeyError(name)


def metrics_from_result(result: dict, truth: np.ndarray) -> dict:
    correction = result["absolute_normalized_hidden_correction"].reshape(-1)
    return {
        "prior_shape": shape_metrics(result["prior_shape_cm"], truth),
        "estimated_shape": shape_metrics(result["estimated_shape_cm"], truth),
        "prior_orientation_error_deg": summary(
            result["prior_direction_error_deg"]
        ),
        "estimated_orientation_error_deg": summary(
            result["estimated_direction_error_deg"]
        ),
        "hidden_correction": {
            "absolute_normalized": summary(correction),
            "fraction_at_99pct_bound": float(np.mean(correction >= 0.99)),
        },
        "runtime_seconds": float(result["runtime_seconds"]),
    }


def group_breakdown(
    predicted: np.ndarray, truth: np.ndarray, records: list[dict]
) -> dict:
    output: dict[str, dict] = {}
    labels = np.asarray([record["dataset"] for record in records])
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        output[label] = {
            "count": int(mask.sum()),
            **shape_metrics(predicted[mask], truth[mask]),
        }
    return output


def per_case(
    predicted: np.ndarray, truth: np.ndarray, records: list[dict]
) -> list[dict]:
    errors = np.linalg.vector_norm(predicted - truth, axis=2) * 10.0
    rows = []
    for index, record in enumerate(records):
        rows.append(
            {
                "dataset": record["dataset"],
                "capture": record["capture"],
                "pull_mm": 1000.0 * record["pull_m"],
                "all_disk_error_mm": summary(errors[index]),
                "hidden_disk1_to_9_error_mm": summary(errors[index, :9]),
                "tip_error_mm": float(errors[index, -1]),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--orientation-utils", type=Path, default=DEFAULT_ORIENTATION_UTILS)
    parser.add_argument("--new-checkpoint", type=Path, default=DEFAULT_NEW_CHECKPOINT)
    parser.add_argument(
        "--legacy-position-checkpoint",
        type=Path,
        default=DEFAULT_LEGACY_POSITION_CHECKPOINT,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.data_root, args.orientation_utils)
    if len(records) != 35:
        raise ValueError(f"expected 35 usable 0429 records, got {len(records)}")
    pulls = np.asarray([[record["pull_m"]] for record in records], dtype=np.float32)
    angles = np.stack([record["angles_deg"] for record in records])
    truth = np.stack([record["measured_disks_cm"] for record in records])
    measured_direction = np.stack([record["tip_direction"] for record in records])

    estimator_config = EstimatorConfig(steps=1)
    new_adapter = NewHiddenAdapter(
        TipPoseGradientStateEstimator(
            args.new_checkpoint, device=args.device, config=estimator_config
        ),
        latent_depth=1,
    )
    legacy_adapter = LegacyHiddenAdapter(
        LegacyTipPoseGradientStateEstimator(
            args.legacy_position_checkpoint,
            device=args.device,
            config=estimator_config,
        ),
        latent_depth=1,
    )
    frozen = {
        "new_cosserat_transformer": (new_adapter, fixed_config("balanced")),
        "legacy_position_only_transformer_with_terminal_chord": (
            legacy_adapter,
            fixed_config("offset_0p20"),
        ),
    }
    models: dict[str, dict] = {}
    for model_name, (adapter, config) in frozen.items():
        result_cache: dict[str, dict] = {}

        def run(candidate):
            if candidate.name not in result_cache:
                result_cache[candidate.name] = invert_hidden(
                    adapter,
                    pulls,
                    angles,
                    truth[:, -1],
                    measured_direction,
                    candidate,
                )
            return result_cache[candidate.name]

        result = run(config)
        metrics = metrics_from_result(result, truth)
        predicted = result["estimated_shape_cm"]
        sensitivity = []
        for candidate in CONFIGS:
            candidate_metrics = metrics_from_result(run(candidate), truth)
            sensitivity.append(
                {
                    "config": candidate.__dict__,
                    "metrics": candidate_metrics,
                }
            )
        exploratory_best_index = int(
            np.argmin(
                [
                    item["metrics"]["estimated_shape"]["all_disks_error_mm"]["p90"]
                    for item in sensitivity
                ]
            )
        )
        models[model_name] = {
            "frozen_config_source": "selected on UIUC/Gatech release before 0429 scoring",
            "config": config.__dict__,
            "metrics": metrics,
            "per_dataset": group_breakdown(predicted, truth, records),
            "per_case": per_case(predicted, truth, records),
            "0429_sensitivity_is_not_independent_validation": True,
            "0429_exploratory_best": sensitivity[exploratory_best_index],
            "0429_sensitivity_candidates": sensitivity,
        }
        score = metrics["estimated_shape"]["all_disks_error_mm"]
        print(
            f"{model_name}: mean={score['mean']:.3f} mm, "
            f"P90={score['p90']:.3f} mm, max={score['max']:.3f} mm, "
            f"<=5.4mm={score['fraction_le_target']:.3f}, "
            f"pass={score['p90_target_pass']}"
        )

    new_unnegated = invert_hidden(
        new_adapter,
        pulls,
        -angles,
        truth[:, -1],
        measured_direction,
        fixed_config("balanced"),
    )
    new_unnegated_metrics = metrics_from_result(new_unnegated, truth)

    report = {
        "protocol": {
            "dataset": str(args.data_root.resolve()),
            "num_cases": len(records),
            "datasets": sorted(set(record["dataset"] for record in records)),
            "method": "hidden-token inversion after Transformer encoder block 1",
            "configuration_frozen_before_0429_scoring": True,
            "configuration_selection_dataset": "UIUC/Gatech expData_newfolder.m",
            "gradient_reaches_physical_controls": False,
            "physical_controls_held_fixed": True,
            "observations": ["measured Disk10 position", "capture_meta terminal direction axis"],
            "intermediate_disks_used_by_optimizer": False,
            "intermediate_disks_used_for_final_scoring_only": True,
            "alignment": "none; fixed base origin and existing model coordinate convention",
            "angles_negated_by_fixed_actuator_convention": True,
            "target": f"pooled moving-disk 3D position error P90 <= {TARGET_MM} mm",
            "angle_sign_sensitivity": {
                "new_model_negated_fixed_convention_p90_mm": models[
                    "new_cosserat_transformer"
                ]["metrics"]["estimated_shape"]["all_disks_error_mm"]["p90"],
                "new_model_unnegated_p90_mm": new_unnegated_metrics[
                    "estimated_shape"
                ]["all_disks_error_mm"]["p90"],
                "conclusion": "the historical negated actuator convention is better",
            },
        },
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
