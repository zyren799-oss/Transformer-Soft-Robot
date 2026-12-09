"""Compare geometry-conditioned temporal attention and MLP shape estimators."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_temporal_pilot import load_data, metrics, paired_delta


class GeometryModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("s", torch.arange(1, 10).reshape(1, 9, 1) / 10)
        self.register_buffer("depth", torch.eye(9))
        self.register_buffer("base_axis", torch.tensor([0., 0., 1.]))
        self.query = nn.Sequential(nn.Linear(57, 96), nn.GELU(), nn.Linear(96, 64))
        if mode == "attention":
            self.token = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64))
            self.mixer = nn.MultiheadAttention(64, 4, batch_first=True)
        elif mode == "mlp":
            self.token = nn.Sequential(nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 64))
        self.head = nn.Sequential(nn.Linear(128, 96), nn.GELU(), nn.Linear(96, 64),
                                  nn.GELU(), nn.Linear(64, 3))

    def forward(self, routing, obs, kin):
        current = obs[:, -1]
        tip, tip_axis = current[:, None, 1:4] * 100, current[:, None, 4:7]
        s = self.s
        tangent_scale = tip.norm(dim=-1, keepdim=True)
        curve = ((3 * s**2 - 2 * s**3) * tip
                 + (s - 2 * s**2 + s**3) * tangent_scale * self.base_axis
                 + (s**3 - s**2) * tangent_scale * tip_axis)
        holes = routing.reshape(-1, 10, 2)
        holes = torch.cat((torch.zeros_like(holes[:, :1]) + holes.new_tensor([1., 0.]), holes), dim=1)
        neighbors = torch.cat((holes[:, :-2], holes[:, 1:-1], holes[:, 2:]), dim=-1)
        curvature = holes[:, :-2] - 2 * holes[:, 1:-1] + holes[:, 2:]
        prefix = curvature.cumsum(dim=1)
        context = torch.cat((routing, current, kin if self.mode != "current" else torch.zeros_like(kin)), dim=-1)
        q = self.query(torch.cat((context[:, None].expand(-1, 9, -1), curve / 100,
                                  neighbors, curvature, prefix, self.depth.expand(len(obs), -1, -1),
                                  s.expand(len(obs), -1, -1)), dim=-1))
        if self.mode == "current":
            z = torch.zeros_like(q)
        else:
            valid = obs[..., -1:].bool()
            tokens = torch.cat((obs, (obs[..., :7] - current[:, None, :7]) * valid), dim=-1)
            if self.mode == "attention":
                k = self.token(tokens)
                z, _ = self.mixer(q, k, k, key_padding_mask=~valid.squeeze(-1), need_weights=False)
            else:
                z = self.token(tokens.flatten(1))[:, None].expand(-1, 9, -1)
        return curve + 10 * self.head(torch.cat((q, z), dim=-1))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return torch.cat([model(x.to(device), o.to(device), k.to(device)).cpu()
                      for x, o, k, _ in loader]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Expected positive epochs/threads and an empty output directory")
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    angles, pull, truth, obs, kin, split, traj, groups, reversal, down20 = load_data(args.data_root)
    _, route = np.unique(angles, axis=0, return_inverse=True)
    tr, va, te = (np.flatnonzero(split == i) for i in range(3))
    assert all(len(i) for i in (tr, va, te))
    assert sum(len(np.unique(route[i])) for i in (tr, va, te)) == len(np.unique(route))
    rad = np.deg2rad(angles)
    routing = np.stack((np.cos(rad), np.sin(rad)), axis=-1).reshape(-1, 20)
    data = [TensorDataset(*(torch.from_numpy(x[i]) for x in (routing, obs, kin, truth))) for i in (tr, va, te)]
    val, test = (DataLoader(d, batch_size=512) for d in data[1:])
    masks = {"all": np.ones(len(te), bool), "after_reversal_0p5s": reversal[te],
             "descending_20mm": down20[te]}
    with np.load(args.baseline, allow_pickle=False) as reference:
        for key, expected in (("truth_mm", truth[te]), ("trajectory", traj[te]), ("group", groups[te]),
                              ("routing_index", route[te]), ("pull_mm", pull[te])):
            np.testing.assert_array_equal(reference[key], expected)
        predictions = {"archived_strong_mlp": reference["disk_mlp_long"]}
    report = {"seed": args.seed, "epochs": args.epochs, "device": device,
              "data_root": str(args.data_root), "baseline": str(args.baseline),
              "split_counts": [len(i) for i in (tr, va, te)], "models": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in ("mlp", "current", "attention"):
        torch.manual_seed(args.seed)
        model = GeometryModel(mode).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.0002)
        train = DataLoader(data[0], batch_size=512, shuffle=True,
                           generator=torch.Generator().manual_seed(args.seed))
        best, state, history = float("inf"), None, []
        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, o, k, y in train:
                pred = model(x.to(device), o.to(device), k.to(device))
                loss = ((pred - y.to(device)).square().sum(dim=-1) + .04).sqrt().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
            sched.step()
            value = metrics(predict(model, val, device), truth[va])["mean_mm"]
            history.append(value)
            if value < best:
                best, best_epoch = value, epoch
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                print(f"{mode} epoch {epoch}: validation {value:.4f} mm", flush=True)
        if state is None:
            raise RuntimeError(f"No finite validation result for {mode}")
        model.load_state_dict(state)
        predictions[mode] = predict(model, test, device)
        report["models"][mode] = {"best_epoch": best_epoch, "validation_mm": history,
                                  "parameters": sum(p.numel() for p in model.parameters())}
        torch.save({"mode": mode, "state_dict": state}, args.output / f"{mode}.pt")
    report["test"] = {
        name: {key: {"frames": int(mask.sum()), **metrics(pred[mask], truth[te][mask])}
               for key, mask in masks.items() if mask.any()}
        for name, pred in predictions.items()
    }
    report["attention_vs"] = {
        name: {key: paired_delta(predictions["attention"][mask], pred[mask], truth[te][mask], route[te][mask])
               for key, mask in masks.items() if mask.any()}
        for name, pred in predictions.items() if name != "attention"
    }
    report["attention_mean_reduction_percent"] = {
        name: 100 * (1 - report["test"]["attention"]["all"]["mean_mm"] / score["all"]["mean_mm"])
        for name, score in report["test"].items() if name != "attention"
    }
    np.savez_compressed(args.output / "test_predictions.npz", **predictions, **masks,
                        truth_mm=truth[te], trajectory=traj[te], routing_index=route[te], group=groups[te])
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
