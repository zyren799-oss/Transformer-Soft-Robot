"""Predict the next ten disk centers and axes from the preceding PCS state only."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ablation_paths import PCS
from pcs_backbones import SpatialBackbone
from evaluate_0429 import RELEASE, pair_targets
from train_command_pose import MLP_WIDTHS, pose_scores, predict, score_prediction
from train_next_shape import POSITION_SCALE, SPLITS


def load_pairs(path, include_target_pull=False):
    with np.load(path, allow_pickle=False) as data:
        scan, prev, next_ = (data[k] for k in ("h1_scan_idx", "h1_history_idx", "h1_target_idx"))
        positions, axes = data["positions_mm"], data["disk_axes"]
        pulls = np.broadcast_to(data["pull_mm"], positions.shape[:2])
        if (np.any(prev < 0) or not np.array_equal(next_, prev + 1)
                or not np.allclose(pulls[scan, next_] - pulls[scan, prev], 5)):
            raise ValueError("Expected adjacent +5 mm PCS pairs")
        theta = np.deg2rad(data["angles_deg"][scan])
        prev_xyz, prev_axis = positions[scan, prev, 1:], axes[scan, prev, 1:]
        x = np.column_stack((np.sin(theta), np.cos(theta), pulls[scan, prev] / 40,
                             prev_xyz.reshape(-1, 30) / POSITION_SCALE,
                             prev_axis.reshape(-1, 30))).astype(np.float32)
        if include_target_pull:
            x = np.column_stack((x, (pulls[scan, next_] / 40).astype(np.float32)))
        y = np.concatenate((positions[scan, next_, 1:] / POSITION_SCALE,
                            axes[scan, next_, 1:]), axis=-1).astype(np.float32)
        split, ids = data["split"][scan], data["scan_ids"][scan]
    subsets = {s: np.flatnonzero(split == s) for s in SPLITS}
    if (not all(len(i) for i in subsets.values()) or set(split) != set(SPLITS)
            or sum(len(np.unique(ids[i])) for i in subsets.values()) != len(np.unique(ids))):
        raise ValueError("Expected disjoint train, validation, and test scans")
    if (not np.isfinite(x).all() or not np.isfinite(y).all() or y.shape[1:] != (10, 6)
            or not np.allclose(np.linalg.norm(prev_axis, axis=-1), 1, atol=1e-5)
            or not np.allclose(np.linalg.norm(y[..., 3:], axis=-1), 1, atol=1e-5)):
        raise ValueError("Expected finite centers and unit axes for ten disks")
    return x, y, subsets, ids, prev, next_


class PreviousPose(nn.Module):
    def __init__(self, model, target_axes="all", include_target_pull=False):
        super().__init__()
        self.spatial = model != "mlp_five"
        self.tip_only = target_axes == "tip"
        self.include_target_pull = include_target_pull
        if not self.spatial:
            layers, width = [], 81 + int(include_target_pull)
            for hidden in MLP_WIDTHS[model]:
                layers.extend((nn.Linear(width, hidden), nn.GELU()))
                width = hidden
            self.net = nn.Sequential(*layers, nn.Linear(width, 33 if self.tip_only else 60))
        else:
            self.net = SpatialBackbone(model, width=32, layers=2, dropout=0,
                                       heads=4, ff_mult=2, previous_pose_only=True,
                                       global_dim=int(include_target_pull))
            self.net.head[-1] = nn.Linear(64, 3 if self.tip_only else 6)
            if self.tip_only:
                self.net.head[-1] = nn.Identity()
                self.position_head = nn.Linear(64, 3)
                self.axis_head = nn.Linear(64, 3)

    def forward(self, x):
        raw = self.net(x[:, :81], x[:, 81:]) if self.spatial and self.include_target_pull else self.net(x)
        if self.tip_only:
            xyz, axis = ((self.position_head(raw), self.axis_head(raw[:, -1])) if self.spatial else
                         (raw[:, :30].reshape(-1, 10, 3), raw[:, 30:]))
            return xyz, F.normalize(axis, dim=-1, eps=1e-6)
        raw = raw.reshape(-1, 10, 6)
        return torch.cat((raw[..., :3], F.normalize(raw[..., 3:], dim=-1, eps=1e-6)), dim=-1)


def evaluate(prediction, target):
    if isinstance(prediction, tuple):
        return score_prediction(prediction, target[..., :3] * POSITION_SCALE, target[:, -1, 3:])
    return pose_scores(prediction, target[..., :3] * POSITION_SCALE, target[..., 3:])


def evaluate_0429_tip(model, batch_size):
    sys.path.insert(0, str(RELEASE / "python"))
    from evaluate_large_transformer_real_datasets import load_0429

    physical = RELEASE.parent / "experiment_0429"
    real = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    ids = np.asarray(real["record_ids"])
    groups = np.asarray([record.split("/")[0] for record in ids])
    pulls = real["pulls"].ravel() * 1000
    target, windows = pair_targets(groups, real["angles"], pulls, history=1)
    previous = windows[:, 0]
    theta = np.deg2rad(real["angles"][previous])
    previous_xyz = real["truth"][previous] * 10
    previous_axis = real["directions"][previous]
    x = np.column_stack((np.sin(theta), np.cos(theta), pulls[previous] / 40,
                         previous_xyz.reshape(-1, 30) / POSITION_SCALE,
                         np.zeros((len(previous), 27)), previous_axis)).astype(np.float32)
    if model.include_target_pull:
        x = np.column_stack((x, (pulls[target] / 40).astype(np.float32)))
    xyz, axis = real["truth"][target] * 10, real["directions"][target]
    pred_xyz, pred_axis = predict(model, torch.from_numpy(x), batch_size)
    metrics = {"0429": score_prediction((pred_xyz, pred_axis), xyz, axis),
               "0429_copy_previous": score_prediction((previous_xyz / POSITION_SCALE, previous_axis), xyz, axis),
               "0429_pairs": len(target), "0429_groups": len(np.unique(groups[target]))}
    arrays = {"real_inputs": x, "real_target_id": ids[target], "real_previous_id": ids[previous],
              "real_xyz_mm": xyz, "real_tip_axis": axis, "real_pred_xyz_mm": pred_xyz * POSITION_SCALE,
              "real_pred_axes": pred_axis}
    return metrics, arrays


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=PCS / "random_offset_2000/scans.npz")
    cli.add_argument("--model", choices=("timer", "itransformer", "mlp_five"), required=True)
    cli.add_argument("--history-axes", choices=("all", "tip", "none"), required=True)
    cli.add_argument("--target-axes", choices=("all", "tip"), default="all")
    cli.add_argument("--include-target-pull", action="store_true",
                     help="Condition on the next pull command, not the next measured pose")
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--batch-size", type=int, default=256)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    tip_only = args.target_axes == "tip"
    if min(args.epochs, args.batch_size, args.threads) < 1 or (
            args.output.exists() and any(args.output.iterdir())):
        cli.error("Expected positive epochs/batch size/threads and a fresh output directory")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    x, y, subsets, ids, prev, next_ = load_pairs(args.data, args.include_target_pull)
    tr, va, te = (subsets[s] for s in SPLITS)
    previous_pose = np.stack((x[te, 21:51], x[te, 51:81]), axis=1).reshape(-1, 2, 10, 3)
    copy_prediction = ((previous_pose[:, 0], previous_pose[:, 1, -1]) if tip_only else
                       np.concatenate((previous_pose[:, 0], previous_pose[:, 1]), axis=-1))
    copy = evaluate(copy_prediction, y[te])
    x[:, 51:{"all": 51, "tip": 78, "none": 81}[args.history_axes]] = 0
    xt = torch.from_numpy(x)
    loader = DataLoader(TensorDataset(xt[tr], torch.from_numpy(y[tr])), batch_size=args.batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    model = PreviousPose(args.model, args.target_axes, args.include_target_pull)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=5e-5)
    best, state, history = float("inf"), None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for a, target in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(a)
            pred_xyz, pred_axis = pred if tip_only else (pred[..., :3], pred[..., 3:])
            true_axis = target[:, -1, 3:] if tip_only else target[..., 3:]
            loss_xyz = F.smooth_l1_loss(pred_xyz, target[..., :3], beta=.01)
            loss_axis = .5 * (pred_axis - true_axis).square().sum(dim=-1).mean()
            (loss_xyz + loss_axis).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        val = evaluate(predict(model, xt[va], args.batch_size), y[va])
        pos = val["position"]["all_ten"]["mean_mm"]
        axis = val["tip_axis" if tip_only else "all_axes"]["mean_deg"]
        history.append({"position_mean_mm": pos, "axis_mean_deg": axis})
        if pos + axis < best:
            best, best_epoch = pos + axis, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"{args.model}/{args.history_axes} {epoch}/{args.epochs}: validation "
                  f"{pos:.3f} mm, {axis:.3f} deg", flush=True)
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(state)
    pred = predict(model, xt[te], args.batch_size)
    pred_xyz, pred_axes = pred if tip_only else (pred[..., :3], pred[..., 3:])
    if not np.isfinite(pred_xyz).all() or not np.allclose(np.linalg.norm(pred_axes, axis=-1), 1, atol=1e-5):
        raise RuntimeError("Invalid predictions")
    real_metrics, real_arrays = (evaluate_0429_tip(model, args.batch_size)
                                 if tip_only and args.history_axes == "tip" else ({}, {}))
    report = {"model": args.model, "history_axes": args.history_axes, "seed": args.seed,
              "target_axes": args.target_axes,
              "include_target_pull": args.include_target_pull,
              "data": str(args.data), "epochs": args.epochs, "batch_size": args.batch_size,
              "updates": args.epochs * len(loader), "best_epoch": best_epoch,
              "input": ("routing sin/cos, previous pull, previous ten XYZ and configured previous axes"
                        + (", target pull command" if args.include_target_pull else "")),
              "target": "next ten XYZ and tip axis" if tip_only else "next ten XYZ and axes, including tip",
              "pair_step_mm": 5, "checkpoint_selection": (
                  "validation mean position mm + " + ("tip" if tip_only else "mean ten") + " axis error deg"),
              "parameters": sum(p.numel() for p in model.parameters()),
              "sample_counts": {s: len(i) for s, i in subsets.items()},
              "validation_history": history, "pcs_test": evaluate(pred, y[te]),
              "copy_previous_pose": copy, **real_metrics}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    torch.save({"model": args.model, "history_axes": args.history_axes, "target_axes": args.target_axes,
                "include_target_pull": args.include_target_pull,
                "state_dict": state},
               args.output / "pose.pt")
    np.savez_compressed(args.output / "predictions.npz", scan_id=ids[te], previous_step=prev[te],
                        target_step=next_[te], inputs=x[te], pred_xyz_mm=pred_xyz * POSITION_SCALE,
                        pred_axes=pred_axes, xyz_mm=y[te, ..., :3] * POSITION_SCALE,
                        axes=y[te, -1, 3:] if tip_only else y[te, ..., 3:], **real_arrays)
    print(json.dumps({"pcs_test": report["pcs_test"], **real_metrics}, indent=2))


if __name__ == "__main__":
    main()
