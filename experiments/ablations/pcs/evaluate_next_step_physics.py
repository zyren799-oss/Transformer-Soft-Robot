"""Compare command-only PCS and previous-tip PCS correction on held-out 0429 pairs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import ablation_paths
from evaluate_0429 import RELEASE, pair_targets
from pcs_solver import E, NOMINAL_E_PA, NOMINAL_NU, NU, TENDON_EA, solve
from train_command_pose import score_prediction
from train_next_shape import POSITION_SCALE
from train_one_history import metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--learned", type=Path, nargs="*", default=[])
    cli.add_argument("--calibrated-backbone", action="store_true",
                     help="Use the material-bounded NiTi parameters instead of the archived baseline")
    cli.add_argument("--system-calibration", type=Path,
                     help="Use best all-data profile in a 0429 system report (in-sample on 0429)")
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a fresh output directory")

    sys.path.insert(0, str(RELEASE / "python"))
    from evaluate_large_transformer_real_datasets import load_0429

    physical = RELEASE.parent / "experiment_0429"
    real = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    ids = np.asarray(real["record_ids"])
    groups = np.asarray([record.split("/")[0] for record in ids])
    pulls = real["pulls"].ravel() * 1000
    target, windows = pair_targets(groups, real["angles"], pulls, history=1)
    previous = windows[:, 0]
    modulus, poisson = (E, NU) if args.calibrated_backbone else (NOMINAL_E_PA, NOMINAL_NU)
    pcs_label = "pcs_calibrated_0429" if args.calibrated_backbone else "pcs_nominal"
    rotation = np.eye(3)
    pull_scale, pull_offset, ea = 1.0, 0.0, TENDON_EA
    family = None
    if args.system_calibration:
        profile = json.loads(args.system_calibration.read_text(encoding="utf-8"))
        family = profile["best_family"]
        selected = profile["families"][family]
        params = selected["parameters"]
        rotation = np.asarray(selected["rotation"])
        pull_scale, pull_offset = params["pull_scale"], params["pull_offset_mm"]
        ea = params["ea_ratio"] * profile["nominal_tendon_ea_n"]
        modulus, poisson = profile["backbone_gpa"] * 1e9, profile["poisson_ratio"]
        pcs_label = "pcs_system_0429_in_sample"
    positions, axes = [], []
    for theta, pull in zip(real["angles"], pulls, strict=True):
        _, pos, axis, tension, residual = solve(float(pull) * pull_scale + pull_offset, theta,
                                              young_modulus_pa=modulus, poisson_ratio=poisson, tendon_ea_n=ea)
        if (not np.isfinite(pos).all() or not np.isfinite(axis).all() or
                not np.isfinite(tension) or not np.isfinite(residual) or tension < 0 or residual > 1e-8):
            raise ValueError(f"Invalid PCS solve at pull={pull} mm and angles={theta}")
        positions.append((pos[1:] @ rotation) * 1000)
        axes.append(axis[1:] @ rotation)
    pcs, all_axes = np.asarray(positions), np.asarray(axes)
    axis = all_axes[target]
    truth, truth_axis = real["truth"][target] * 10, real["directions"][target]
    previous_tip = real["truth"][previous, -1] * 10
    previous_tip_error = previous_tip - pcs[previous, -1]
    weights = (np.arange(1, 11) / 10) ** 2
    adjusted = pcs[target] + weights[None, :, None] * previous_tip_error[:, None, :]
    np.testing.assert_allclose(adjusted[:, -1], previous_tip + pcs[target, -1] - pcs[previous, -1])

    def score(pos, direction):
        tip_axis = direction[:, -1] if direction.ndim == 3 else direction
        return score_prediction((pos / POSITION_SCALE, tip_axis), truth, truth_axis)

    models = {"copy_previous_tip": {"position": {"tip": metrics(previous_tip, truth[:, -1])}},
              pcs_label: score(pcs[target], axis),
              "pcs_previous_tip_offset": score(adjusted, axis)}
    for path in args.learned:
        name = path.parent.name
        if name in models:
            cli.error(f"Duplicate model: {name}")
        with np.load(path, allow_pickle=False) as pred:
            np.testing.assert_array_equal(pred["real_target_id"], ids[target])
            np.testing.assert_array_equal(pred["real_previous_id"], ids[previous])
            np.testing.assert_array_equal(pred["real_xyz_mm"], truth)
            np.testing.assert_array_equal(pred["real_tip_axis"], truth_axis)
            if "real_inputs" in pred and pred["real_inputs"].shape[1] == 25:
                np.testing.assert_allclose(pred["real_inputs"][:, -3:] * POSITION_SCALE, previous_tip,
                                           atol=2e-5, rtol=1e-6)
            models[name] = score(pred["real_pred_xyz_mm"], pred["real_pred_axes"])

    report = {"protocol": "Same-group nominal +5 mm pairs; no current measurement used as input",
              "backbone_modulus_gpa": modulus / 1e9,
              "backbone_poisson_ratio": poisson,
              "system_calibration": ({"family": family, "source": str(args.system_calibration),
                                      "in_sample_on_0429": True} if family is not None else None),
              "pairs": len(target), "groups": len(np.unique(groups[target])),
              "all_records": {"count": len(ids), pcs_label: score_prediction(
                  (pcs / POSITION_SCALE, all_axes[:, -1]), real["truth"] * 10, real["directions"])},
              "offset_rule": "Add previous measured-minus-PCS tip error weighted by (disk index / 10)^2",
              "models": models}
    args.output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output / "report.json").write_text(text, encoding="utf-8")
    np.savez_compressed(args.output / "predictions.npz", previous_id=ids[previous], target_id=ids[target],
                        truth_xyz_mm=truth, truth_tip_axis=truth_axis, previous_tip_xyz_mm=previous_tip,
                        pcs_xyz_mm=pcs[target], pcs_axes=axis, adjusted_xyz_mm=adjusted,
                        record_id=ids, pull_mm=pulls, all_truth_xyz_mm=real["truth"] * 10,
                        all_truth_tip_axis=real["directions"], all_pcs_xyz_mm=pcs, all_pcs_axes=all_axes)
    print(text)


if __name__ == "__main__":
    main()
