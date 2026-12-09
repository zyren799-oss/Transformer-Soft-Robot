"""Compare MLP and attention over ordered PCS equilibria, not time frames."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_next_shape import POSITION_SCALE, SPLITS, predict, scores

DATA = Path(__file__).resolve().parent / "random_offset_15000" / "scans.npz"


def load_windows(path):
    with np.load(path, allow_pickle=False) as data:
        scan, step, history = (data[key] for key in
                               ("common_scan_idx", "common_target_idx", "common_h3_history_idx"))
        if np.any(history < 0) or not np.array_equal(history, step[:, None] - [3, 2, 1]):
            raise ValueError("Expected the preceding three states in the same scan")
        xyz = data["positions_mm"]
        pull = np.broadcast_to(data["pull_mm"], xyz.shape[:2])
        steps = np.column_stack((history, step))
        commands = pull[scan[:, None], steps]
        if not np.allclose(np.diff(commands, axis=1), 5, rtol=0, atol=1e-6):
            raise ValueError("Expected 5 mm increments")
        target = xyz[scan, step, 1:].astype(np.float32)
        past = xyz[scan[:, None], history, 1:].reshape(-1, 3, 30)
        angles = np.deg2rad(data["angles_deg"][scan])
        tokens = np.zeros((len(scan), 4, 52), dtype=np.float32)
        tokens[:, :, :20] = np.column_stack((np.sin(angles), np.cos(angles)))[:, None]
        tokens[:, :, 20] = commands / 40
        tokens[:, :, 21] = np.arange(-3, 1) / 3
        tokens[:, :3, 22:] = past / POSITION_SCALE
        split, ids = data["split"][scan], data["scan_ids"][scan]
    groups = {s: np.flatnonzero(split == s) for s in SPLITS}
    routes = {s: np.unique(ids[i]) for s, i in groups.items()}
    if (set(split) != set(SPLITS) or sum(map(len, routes.values())) != len(np.unique(ids))
            or target.shape != (len(scan), 10, 3)
            or not (np.isfinite(tokens).all() and np.isfinite(target).all())):
        raise ValueError("Expected disjoint scan splits and finite ten-disk labels")
    return tokens, target, groups, ids, step, past[:, -1].reshape(-1, 10, 3)


class ShapeModel(nn.Module):
    def __init__(self, family, slots):
        super().__init__()
        self.slots = slots
        self.attention = family == "transformer"
        if self.attention:
            self.project = nn.Linear(52, 32)
            layer = nn.TransformerEncoderLayer(32, 4, 64, 0., "gelu", batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.Linear(32 + 21, 96), nn.GELU(), nn.Linear(96, 30))
        else:
            self.head = nn.Sequential(nn.Linear(21 + (3 * 31 if slots > 1 else 0), 144),
                                      nn.GELU(), nn.Linear(144, 144), nn.GELU(), nn.Linear(144, 30))

    def forward(self, x):
        now = x[:, -1, :21]
        if self.attention:
            z = self.encoder(self.project(x[:, -self.slots:]))[:, -1]
            now = torch.cat((now, z), dim=1)
        elif self.slots > 1:
            now = torch.cat((now, x[:, :-1, 20:21].flatten(1), x[:, :-1, 22:].flatten(1)), dim=1)
        return self.head(now).reshape(-1, 10, 3)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--batch-size", type=int, default=512)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if min(args.epochs, args.batch_size) < 1 or (args.output.exists() and any(args.output.iterdir())):
        cli.error("Use positive epochs and batch size and a fresh output directory")
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, groups, ids, steps, last = load_windows(args.data)
    vi, ti = groups["validation"], groups["test"]
    datasets = {s: TensorDataset(torch.from_numpy(x[i]), torch.from_numpy(y[i] / POSITION_SCALE))
                for s, i in groups.items()}
    val, test = (DataLoader(datasets[s], batch_size=args.batch_size) for s in SPLITS[1:])
    report = {"data": str(args.data), "device": device, "epochs": args.epochs, "seed": args.seed,
              "batch_size": args.batch_size, "prediction": "direct_xyz", "step_mm": 5,
              "split_pairs": {s: len(i) for s, i in groups.items()},
              "split_scans": {s: len(np.unique(ids[i])) for s, i in groups.items()},
              "copy_previous_test": scores(last[ti], y[ti]), "models": {}}
    arrays = {"scan_id": ids[ti], "target_step": steps[ti], "truth_mm": y[ti], "previous_mm": last[ti]}
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    for family in ("mlp", "transformer"):
        for slots in (1, 4):
            name = f"{family}_h{slots - 1}"
            torch.manual_seed(args.seed)
            model = ShapeModel(family, slots).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00005)
            train = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                               generator=torch.Generator().manual_seed(args.seed))
            started = perf_counter()
            best, state, history = float("inf"), None, []
            for epoch in range(1, args.epochs + 1):
                model.train()
                for features, target in train:
                    opt.zero_grad(set_to_none=True)
                    pred = model(features.to(device))
                    loss = nn.functional.smooth_l1_loss(pred, target.to(device), beta=.01)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                scheduler.step()
                value = scores(predict(model, val, device), y[vi])["all_ten"]["mean_mm"]
                history.append(value)
                if value < best:
                    best, best_epoch = value, epoch
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                    print(f"{name} {epoch}/{args.epochs}: validation {value:.3f} mm", flush=True)
            if state is None:
                raise RuntimeError(f"No finite checkpoint for {name}")
            model.load_state_dict(state)
            pred = predict(model, test, device)
            arrays[name] = pred
            report["models"][name] = {"best_epoch": best_epoch, "validation_mm": history,
                                      "test": scores(pred, y[ti]), "elapsed_s": perf_counter() - started,
                                      "parameters": sum(p.numel() for p in model.parameters())}
            torch.save({"state_dict": state, "family": family, "slots": slots}, args.output / f"{name}.pt")
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"{name} test: {report['models'][name]['test']}", flush=True)
    np.savez_compressed(args.output / "test_predictions.npz", **arrays)


if __name__ == "__main__":
    main()
