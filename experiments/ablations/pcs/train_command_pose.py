"""Predict current disk centers and axes from commands and optional previous tip XYZ."""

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
from evaluate_0429 import RELEASE, pair_targets
from pcs_backbones import SpatialBackbone
from train_next_shape import POSITION_SCALE, SPLITS, scores

MLP_WIDTHS = {"mlp": (144, 144), "mlp_five": (128, 64, 128, 32, 16)}
JOINT_OBSERVATION = "all_xyz_tip_axis"
OBSERVATIONS = ("tip_xyz", "tip_pose", "all_xyz", JOINT_OBSERVATION)


def features(angles_deg, previous_pull, target_pull, previous_tip=None):
    angle = np.deg2rad(angles_deg)
    columns = [np.sin(angle), np.cos(angle), previous_pull / 40, target_pull / 40]
    if previous_tip is not None:
        columns.append(previous_tip / POSITION_SCALE)
    return np.column_stack(columns).astype(np.float32)


def matched_features(angles, previous_pull, target_pull, previous_xyz, previous_axis, mode):
    xyz = np.zeros_like(previous_xyz)
    if mode in ("all_xyz", JOINT_OBSERVATION):
        xyz[:] = previous_xyz
    else:
        xyz[:, -1] = previous_xyz[:, -1]
    axis = previous_axis if mode in ("tip_pose", JOINT_OBSERVATION) else np.zeros_like(previous_axis)
    return np.column_stack((features(angles, previous_pull, target_pull),
                            xyz.reshape(-1, 30) / POSITION_SCALE, axis)).astype(np.float32)


def pose_scores(pred, xyz, axes):
    def axis_scores(pred_axis, true_axis):
        dot = np.sum(pred_axis.astype(np.float64) * true_axis, axis=-1)
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(pred_axis, true_axis), axis=-1), dot))
        return {"mean_deg": float(angle.mean()), "p90_deg": float(np.percentile(angle, 90))}

    pred_xyz = pred[..., :3] * POSITION_SCALE
    return {"position": scores(pred_xyz, xyz),
            "position_coordinate_rmse_mm": float(np.sqrt(np.mean((pred_xyz - xyz)**2))),
            "tip_axis": axis_scores(pred[:, -1, 3:], axes[:, -1] if axes.ndim == 3 else axes),
            **({"all_axes": axis_scores(pred[..., 3:], axes)} if axes.ndim == 3 else {})}


class JointPose(nn.Module):
    """Shared trunk with a ten-disk position head and a Disk11 axis head."""

    def __init__(self, kind):
        super().__init__()
        self.spatial = kind not in MLP_WIDTHS
        if self.spatial:
            self.trunk = SpatialBackbone(kind, width=32, layers=2, dropout=0, heads=4, ff_mult=2,
                                         global_dim=6)
            hidden = self.trunk.head[-1].in_features
            self.trunk.head[-1] = nn.Identity()
        else:
            layers, hidden = [], 55
            for width in MLP_WIDTHS[kind]:
                layers.extend((nn.Linear(hidden, width), nn.GELU()))
                hidden = width
            self.trunk = nn.Sequential(*layers)
        self.position_head = nn.Linear(hidden, 3 if self.spatial else 30)
        self.axis_head = nn.Linear(hidden, 3)

    def forward(self, x):
        h = self.trunk(x[:, :52], x[:, 49:55]) if self.spatial else self.trunk(x)
        xyz = self.position_head(h).reshape(-1, 10, 3)
        axis = F.normalize(self.axis_head(h[:, -1] if self.spatial else h), dim=-1, eps=1e-6)
        return xyz, axis


class CommandPose(nn.Module):
    def __init__(self, kind, previous_tip=False, observation=None):
        super().__init__()
        self.kind = kind
        self.previous_tip = previous_tip
        self.observation = observation
        if kind in MLP_WIDTHS:
            layers = []
            input_width = 55 if observation else (25 if previous_tip else 22)
            for width in MLP_WIDTHS[kind]:
                layers.extend((nn.Linear(input_width, width), nn.GELU()))
                input_width = width
            self.network = nn.Sequential(*layers, nn.Linear(input_width, 60))
        else:
            self.network = SpatialBackbone(kind, width=32, layers=2, dropout=0, heads=4, ff_mult=2,
                                           global_dim=6 if observation else 0)
            self.network.head[-1] = nn.Linear(64, 6)

    def forward(self, commands):
        if self.kind in MLP_WIDTHS:
            raw = self.network(commands).reshape(-1, 10, 6)
        elif self.observation:
            raw = self.network(commands[:, :52], commands[:, 49:55])
        else:
            # Only the previous tip slot may carry an observation; the interior slots are zero.
            inputs = (torch.cat((F.pad(commands[:, :22], (0, 27)), commands[:, 22:]), dim=1)
                      if self.previous_tip else F.pad(commands, (0, 30)))
            raw = self.network(inputs)
        return torch.cat((raw[..., :3], F.normalize(raw[..., 3:], dim=-1, eps=1e-6)), dim=-1)


@torch.inference_mode()
def predict(model, x, batch_size):
    model.eval()
    batches = [model(a) for a in x.split(batch_size)]
    if isinstance(batches[0], tuple):
        return tuple(torch.cat(parts).numpy() for parts in zip(*batches, strict=True))
    return torch.cat(batches).numpy()


def unpack_prediction(pred):
    return pred if isinstance(pred, tuple) else (pred[..., :3], pred[..., 3:])


def score_prediction(pred, xyz, axes):
    if not isinstance(pred, tuple):
        return pose_scores(pred, xyz, axes)
    position, tip_axis = pred
    return pose_scores(np.concatenate((position, np.broadcast_to(tip_axis[:, None], position.shape)),
                                      axis=-1), xyz, axes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=PCS / "random_offset_2000/scans.npz")
    cli.add_argument("--model", choices=("timer", "itransformer", *MLP_WIDTHS), required=True)
    obs = cli.add_mutually_exclusive_group()
    obs.add_argument("--previous-tip", action="store_true", help="Use the legacy previous-tip input")
    obs.add_argument("--observation", choices=OBSERVATIONS, help="Use matched feature slots and global tip conditioning")
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--batch-size", type=int, default=256)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    joint = args.observation == JOINT_OBSERVATION
    if min(args.epochs, args.batch_size, args.threads) < 1 or (args.output.exists() and any(args.output.iterdir())):
        cli.error("Expected positive epochs/batch size and a fresh output directory")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    with np.load(args.data, allow_pickle=False) as data:
        scan, previous, target = (data[k] for k in ("h1_scan_idx", "h1_history_idx", "h1_target_idx"))
        grid = data["pull_mm"]
        xyz = data["positions_mm"]
        disk_axes = data["disk_axes"]
        pulls = np.broadcast_to(grid, xyz.shape[:2])
        previous_pull, target_pull = pulls[scan, previous], pulls[scan, target]
        if np.any(previous < 0) or not np.array_equal(target, previous + 1) or not np.allclose(target_pull - previous_pull, 5):
            raise ValueError("Expected adjacent +5 mm pairs")
        previous_tip = xyz[scan, previous, -1] if args.previous_tip else None
        theta = data["angles_deg"][scan]
        x = (matched_features(theta, previous_pull, target_pull, xyz[scan, previous, 1:],
                              disk_axes[scan, previous, -1], args.observation) if args.observation else
             features(theta, previous_pull, target_pull, previous_tip))
        xyz = xyz[scan, target, 1:].astype(np.float32)
        axes = disk_axes[scan, target, 1:].astype(np.float32)
        split, ids = data["split"][scan], data["scan_ids"][scan]
    if (not np.isfinite(x).all() or not np.isfinite(xyz).all() or
            axes.shape != xyz.shape or xyz.shape[1:] != (10, 3) or
            not np.allclose(np.linalg.norm(axes, axis=-1), 1, atol=1e-5)):
        raise ValueError("Expected finite inputs, positions and unit-vector axes for ten disks")
    if joint:
        axes = axes[:, -1]
        if not np.allclose(np.linalg.norm(x[:, 52:], axis=-1), 1, atol=1e-5):
            raise ValueError("Expected unit-vector previous tip axes")
    subsets = {s: np.flatnonzero(split == s) for s in SPLITS}
    if (not all(len(i) for i in subsets.values()) or set(split) != set(SPLITS) or
            sum(len(np.unique(ids[i])) for i in subsets.values()) != len(np.unique(ids))):
        raise ValueError("Expected disjoint nonempty scan-level splits")
    tr, va, te = (subsets[s] for s in SPLITS)
    xt = torch.from_numpy(x)
    dataset = TensorDataset(xt[tr], torch.from_numpy(xyz[tr] / POSITION_SCALE), torch.from_numpy(axes[tr]))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    model = JointPose(args.model) if joint else CommandPose(
        args.model, previous_tip=args.previous_tip, observation=args.observation)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=5e-5)
    best, state, history = float("inf"), None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for a, p, u in loader:
            opt.zero_grad(set_to_none=True)
            pred_xyz, pred_axis = unpack_prediction(model(a))
            loss_xyz = F.smooth_l1_loss(pred_xyz, p, beta=.01)
            loss_axis = 0.5 * (pred_axis - u).square().sum(dim=-1).mean()
            (loss_xyz + loss_axis).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()
        val = score_prediction(predict(model, xt[va], args.batch_size), xyz[va], axes[va])
        pos = val["position"]["all_ten"]["mean_mm"]
        axis = val["tip_axis" if joint else "all_axes"]["mean_deg"]
        history.append({"position_mean_mm": pos, "axis_mean_deg": axis})
        # Validation score balances 1 mm position and 1 degree axis deviations.
        if pos + axis < best:
            best, best_epoch = pos + axis, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"{args.model} {epoch}/{args.epochs}: validation {pos:.3f} mm, {axis:.3f} deg", flush=True)
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(state)
    pred = predict(model, xt[te], args.batch_size)
    pcs = score_prediction(pred, xyz[te], axes[te])

    sys.path.insert(0, str(RELEASE / "python"))
    from evaluate_large_transformer_real_datasets import load_0429

    physical = RELEASE.parent / "experiment_0429"
    real = load_0429(physical / "0429", physical / "0429_orientation_utils.py")
    record_ids = np.asarray(real["record_ids"])
    groups = np.asarray([record.split("/")[0] for record in record_ids])
    real_pulls = real["pulls"].ravel() * 1000
    target_ids, windows = pair_targets(groups, real["angles"], real_pulls, history=1)
    real_previous = windows[:, 0]
    real_previous_xyz = real["truth"][real_previous] * 10
    real_x = (matched_features(real["angles"][target_ids], real_pulls[real_previous], real_pulls[target_ids],
                               real_previous_xyz, real["directions"][real_previous], args.observation)
              if args.observation else
              features(real["angles"][target_ids], real_pulls[real_previous], real_pulls[target_ids],
                       real_previous_xyz[:, -1] if args.previous_tip else None))
    real_pred = predict(model, torch.from_numpy(real_x), args.batch_size)
    real_xyz = real["truth"][target_ids] * 10
    real_axes = real["directions"][target_ids]
    real_scores = score_prediction(real_pred, real_xyz, real_axes)
    report = {"model": args.model, "data": str(args.data), "seed": 42, "epochs": args.epochs,
              "batch_size": args.batch_size, "best_epoch": best_epoch,
              "input": ("ten routing angles (sin/cos), previous and target pull; "
                        + (args.observation or ("previous Disk11 XYZ only" if args.previous_tip else "no observed XYZ"))),
              "previous_tip": args.previous_tip, "hidden_widths": MLP_WIDTHS.get(args.model),
              "observation": args.observation, "updates": args.epochs * len(loader),
              "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "target": "ten disk XYZ and Disk11 axis" if joint else "ten disk XYZ and ten axes",
              "checkpoint_selection": "validation mean position mm + mean axis deg",
              "sample_counts": {s: len(i) for s, i in subsets.items()},
              "validation_history": history, "pcs": pcs,
              "0429_pairs": len(target_ids), "0429_groups": len(np.unique(groups[target_ids])),
              "0429": real_scores}
    if joint:
        report["copy_previous"] = {
            name: score_prediction((inputs[:, 22:52].reshape(-1, 10, 3), inputs[:, 52:]),
                                   true_xyz, true_axis)
            for name, inputs, true_xyz, true_axis in (
                ("pcs", x[te], xyz[te], axes[te]), ("0429", real_x, real_xyz, real_axes))
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    torch.save({"model": args.model, "previous_tip": args.previous_tip, "observation": args.observation, "state_dict": state},
               args.output / "pose.pt")
    pcs_pred_xyz, pcs_pred_axes = unpack_prediction(pred)
    real_pred_xyz, real_pred_axes = unpack_prediction(real_pred)
    np.savez_compressed(args.output / "predictions.npz", scan_id=ids[te], target_step=target[te],
                        pcs_inputs=x[te], real_inputs=real_x,
                        pcs_pred_xyz_mm=pcs_pred_xyz * POSITION_SCALE, pcs_pred_axes=pcs_pred_axes,
                        pcs_xyz_mm=xyz[te], pcs_axes=axes[te],
                        real_target_id=record_ids[target_ids], real_previous_id=record_ids[windows[:, 0]],
                        real_pred_xyz_mm=real_pred_xyz * POSITION_SCALE,
                        real_pred_axes=real_pred_axes, real_xyz_mm=real_xyz, real_tip_axis=real_axes)
    print(json.dumps({k: report[k] for k in ("best_epoch", "pcs", "0429")}, indent=2))


if __name__ == "__main__":
    main()
