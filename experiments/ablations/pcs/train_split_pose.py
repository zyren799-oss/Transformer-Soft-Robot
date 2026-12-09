"""Train independent next-position and next-axis models on the same PCS pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ablation_paths import PCS
from pcs_backbones import SpatialBackbone
from train_next_shape import POSITION_SCALE, NextShape, load_pairs, scores


MODELS = ("timer", "itransformer", "mlp_five", "mlp_two", "mlp_w32")
WIDTHS = {"mlp_five": (128, 64, 128, 32, 16), "mlp_two": (144, 144), "mlp_w32": (32,) * 5}


class Predictor(nn.Module):
    def __init__(self, model, task):
        super().__init__()
        self.axis = task in ("axis", "tip_axis")
        self.tip_only = task == "tip_axis"
        self.spatial = model not in WIDTHS
        if self.spatial:
            self.net = SpatialBackbone(model, width=32, layers=2, dropout=0, heads=4, ff_mult=2,
                                       global_dim=3 if self.tip_only else (30 if self.axis else 0))
        elif self.tip_only:
            layers, width = [], 25
            for hidden in WIDTHS[model]:
                layers.extend((nn.Linear(width, hidden), nn.GELU()))
                width = hidden
            self.net = nn.Sequential(*layers, nn.Linear(width, 3))
        else:
            self.net = NextShape("mlp", "1003", history_shape="all", mlp_hidden_sizes=WIDTHS[model])
            if self.axis:
                self.net.network[0] = nn.Linear(82, WIDTHS[model][0])

    def forward(self, x):
        if self.tip_only:
            if self.spatial:
                pred = self.net(F.pad(x[:, :22], (0, 30)), x[:, 22:])[:, -1:]
            else:
                pred = self.net(x)[:, None]
        elif self.spatial:
            pred = self.net(x[:, :52], x[:, 52:] if self.axis else None)
        else:
            pred = self.net(x)
        return F.normalize(pred, dim=-1, eps=1e-6) if self.axis else pred


def axis_scores(pred, target):
    pred, target = pred.astype(np.float64), target.astype(np.float64)
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(pred, target), axis=-1),
                                 (pred * target).sum(axis=-1)))
    groups = (("tip", angle[:, -1]),) if angle.shape[1] == 1 else (
        ("all_ten", angle), ("middle_nine", angle[:, :-1]), ("tip", angle[:, -1]))
    return {k: {"mean_deg": float(a.mean()), "p90_deg": float(np.percentile(a, 90))}
            for k, a in groups}


@torch.inference_mode()
def predict(model, x, batch):
    model.eval()
    return torch.cat([model(a) for a in x.split(batch)]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, default=PCS / "random_offset_2000/scans.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tip-axis-only", action="store_true",
                        help="Use commands and previous Disk11 axis to predict next Disk11 axis")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Expected positive training settings and a fresh output directory")
    torch.set_num_threads(args.threads)
    x, xyz, split, ids, previous, target = load_pairs(args.data, "all")
    with np.load(args.data, allow_pickle=False) as data:
        scan = data["h1_scan_idx"]
        axes = data["disk_axes"]
        prev_axis = axes[scan, previous, 1:].astype(np.float32)
        axes = axes[scan, target, 1:].astype(np.float32)
    for a in (prev_axis, axes):
        if a.shape != xyz.shape or not np.allclose(np.linalg.norm(a, axis=-1), 1, atol=1e-5):
            raise ValueError("Expected unit-vector axes for all ten disks")
    tr, va, te = (np.flatnonzero(split == name) for name in ("train", "validation", "test"))
    report = {"model": args.model, "epochs": args.epochs, "batch_size": args.batch_size, "seed": 42,
              "data": str(args.data), "counts": dict(train=len(tr), validation=len(va), test=len(te)),
              "copy_previous": {"position": scores(x[te, 22:].reshape(-1, 10, 3) * POSITION_SCALE, xyz[te]),
                                "axis": axis_scores(prev_axis[te], axes[te])}}
    arrays = dict(scan_id=ids[te], previous_step=previous[te], target_step=target[te],
                  xyz_mm=xyz[te], axis=axes[te], previous_axis=prev_axis[te], position_inputs=x[te])
    if args.tip_axis_only:
        prev_axis, axes = prev_axis[:, -1:], axes[:, -1:]
        report["input"] = "routing angles (sin/cos), previous and target pull, previous Disk11 axis"
        report["target"] = "next Disk11 axis"
        report["copy_previous"] = {"axis": axis_scores(prev_axis[te], axes[te])}
        arrays = dict(scan_id=ids[te], previous_step=previous[te], target_step=target[te],
                      axis=axes[te], previous_axis=prev_axis[te])
    args.output.mkdir(parents=True, exist_ok=True)
    for task in (("tip_axis",) if args.tip_axis_only else ("position", "axis")):
        is_axis = task != "position"
        inputs = (np.column_stack((x[:, :22], prev_axis[:, 0])) if args.tip_axis_only else
                  np.column_stack((x, prev_axis.reshape(-1, 30))) if is_axis else x)
        xt = torch.from_numpy(inputs)
        if args.tip_axis_only:
            arrays["inputs"] = inputs[te]
        labels = axes if is_axis else xyz / POSITION_SCALE
        loader = DataLoader(TensorDataset(xt[tr], torch.from_numpy(labels[tr])),
                            batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(42))
        torch.manual_seed(42)
        model = Predictor(args.model, task)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=5e-5)

        def evaluate(idx):
            raw = predict(model, xt[idx], args.batch_size)
            if is_axis:
                return raw, axis_scores(raw, axes[idx])
            raw = raw * POSITION_SCALE
            return raw, scores(raw, xyz[idx])

        best, state, history = float("inf"), None, []
        unit = "deg" if is_axis else "mm"
        for epoch in range(1, args.epochs + 1):
            model.train()
            for a, b in loader:
                optimizer.zero_grad(set_to_none=True)
                p = model(a)
                loss = (0.5 * (p - b).square().sum(dim=-1).mean() if is_axis else
                        F.smooth_l1_loss(p, b, beta=.01))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            _, val = evaluate(va)
            value = val["tip" if args.tip_axis_only else "all_ten"][f"mean_{unit}"]
            history.append(value)
            if value < best:
                best, best_epoch = value, epoch
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                print(f"{args.model} {task} {epoch}/{args.epochs}: validation {value:.3f} {unit}", flush=True)
        if state is None:
            raise RuntimeError(f"No finite checkpoint for {task}")
        model.load_state_dict(state)
        arrays[f"pred_{task}"], test = evaluate(te)
        report[task] = {"best_epoch": best_epoch, "validation": history, "test": test,
                        "parameters": sum(p.numel() for p in model.parameters())}
        if not is_axis:
            report[task]["coordinate_rmse_mm"] = float(np.sqrt(np.mean((arrays["pred_position"] - xyz[te])**2)))
        torch.save({"model": args.model, "task": task, "state_dict": state}, args.output / f"{task}.pt")
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
