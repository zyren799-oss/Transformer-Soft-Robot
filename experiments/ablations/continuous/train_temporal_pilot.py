"""Compare fixed history windows on the archived MuJoCo trajectories."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Method1/internal"))
from train_one_history import DEFAULT_1003, load_nominal, metrics, nominal_shape

WINDOWS = {"current": 1, "short": 4, "long": 16}
STRIDE = 10  # Stored spacing is 0.01 s; learn at 0.1 s intervals.
AXES = "xyz"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def make_chunk(angles, obs, truth, time, current, down20, split, tid, group):
    slots = current[:, None] - STRIDE * np.arange(WINDOWS["long"] - 1, -1, -1)
    valid = slots >= 0
    relative_time = (slots - current[:, None]) * .01
    tokens = obs[slots.clip(min=0)] / np.array([40, 100, 100, 100, 1, 1, 1])
    tokens = np.concatenate((tokens, relative_time[..., None]), axis=-1)
    tokens = np.concatenate((tokens * valid[..., None], valid[..., None]), axis=-1)

    vel = np.r_[0., np.diff(obs[:, 0]) / np.diff(time)]
    direction, peak, last_reversal = 0, obs[0, 0], 0
    features, near_reverse = [], []
    for j, velocity in enumerate(vel):
        sign = np.sign(velocity) if abs(velocity) > 1e-3 else 0
        if sign and direction and sign != direction:
            last_reversal = j
        if sign:
            direction = sign
        peak = max(peak, obs[j, 0])
        age = time[j] - time[last_reversal]
        features.append((velocity / 25, direction, min(age, 2) / 2,
                         float(last_reversal > 0), peak / 40))
        near_reverse.append(last_reversal > 0 and age <= .5)
    return (np.broadcast_to(angles, (len(current), 10)), obs[current, 0],
            truth[current].reshape(-1, 9, 3), tokens.astype(np.float32),
            np.asarray(features, np.float32)[current], np.repeat(split, len(current)),
            np.repeat(tid, len(current)), np.repeat(group, len(current)),
            np.asarray(near_reverse)[current], current == down20)


def load_packed(path):
    with np.load(path, allow_pickle=False) as packed:
        data = dict(packed)
    if not np.isclose(data["frame_dt_s"], .01) or data["target_stride"] != STRIDE:
        raise ValueError("Unexpected packed sample interval")
    chunks = []
    for i, route in enumerate(data["trajectory_routing"]):
        start, stop = data["trajectory_offsets"][i:i + 2]
        begin, end = data["target_offsets"][i:i + 2]
        frame = slice(start, stop)
        pos = data["positions_mm"][frame]
        obs = np.column_stack((data["pull_mm"][frame], pos[:, -1], data["tip_axis"][frame]))
        speed, peak = data["speed_peak"][i]
        chunks.append(make_chunk(
            data["angles_deg"][route].astype(np.float32), obs, pos[:, 1:10],
            np.arange(stop - start) * .01, data["target_local_indices"][begin:end],
            data["arrival_local_indices"][i, 1], data["split_by_routing"][route],
            f"traj_{i + 1:05d}", f"route_{route:04d}/{speed}/{peak}",
        ))
    return tuple(map(np.concatenate, zip(*chunks, strict=True)))


def load_data(root=HERE):
    if (root / "trajectories.npz").is_file():
        return load_packed(root / "trajectories.npz")
    specs = list(read_csv(root / "matched_20mm.csv"))
    routes = sorted({r["routing"] for r in specs})
    speeds = sorted({int(r["speed_mm_s"]) for r in specs})
    peaks = sorted({int(r["peak_pull_mm"]) for r in specs})
    records = {r["trajectory_id"]: [] for r in specs}
    angles_cols = [f"disk{d}_deg" for d in range(2, 12)]
    obs_cols = ["pull_mm", *(f"tip_{a}_mm" for a in AXES), *(f"tip_axis_{a}" for a in AXES)]
    target_cols = [f"disk{d}_{a}_mm" for d in range(2, 11) for a in AXES]
    for row in read_csv(root / "trajectories.csv"):
        records[row["trajectory_id"]].append(row)

    chunks = []
    for spec in specs:
        tid = spec["trajectory_id"]
        rows = records[tid]
        time = np.array([float(r["time_s"]) for r in rows])
        if not np.allclose(np.diff(time), .01) or not np.array_equal(
            [int(r["frame_index"]) for r in rows], np.arange(len(rows))
        ):
            raise ValueError(f"Unexpected time grid in {tid}")
        def columns(names):
            return np.array([[float(r[k]) for k in names] for r in rows], dtype=np.float32)

        angles, obs, truth = map(columns, (angles_cols, obs_cols, target_cols))
        current = np.arange(0, len(rows), STRIDE)
        down20 = int(spec["arrival_down_frame"])
        current = np.unique(np.r_[current, down20, int(spec["arrival_up_frame"])])
        route, speed, upper = spec["routing"], int(spec["speed_mm_s"]), int(spec["peak_pull_mm"])
        split = (routes.index(route) + speeds.index(speed) + peaks.index(upper)) % 3
        chunks.append(make_chunk(angles[current], obs, truth, time, current, down20,
                                 split, tid, f"{route}/{speed}/{upper}"))
    return tuple(map(np.concatenate, zip(*chunks, strict=True)))


class Corrector(nn.Module):
    def __init__(self, arch, slots, command_features=False, relative=False):
        super().__init__()
        self.arch = arch
        self.slots = slots
        self.command_features = command_features or arch == "kinematic"
        self.relative = relative
        width = 48
        token_dim = 16 if relative else 9
        if arch in ("transformer", "query"):
            self.project = nn.Linear(47 + token_dim, width)
            if arch == "query":
                self.attention = nn.MultiheadAttention(width, 4, dropout=.1, batch_first=True)
                self.norm = nn.LayerNorm(width)
            else:
                self.encoder = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(width, 4, 96, .1, "gelu", batch_first=True), 2,
                    enable_nested_tensor=False)
        elif arch == "gru":
            self.encoder = nn.GRU(47 + token_dim, width, batch_first=True)
        dim = width + 47 if arch in ("gru", "transformer", "query") else 47 + slots * token_dim
        dim += 5 if self.command_features else 0
        self.head = nn.Sequential(nn.Linear(dim, 96), nn.GELU(), nn.Linear(96, 96),
                                  nn.GELU(), nn.Linear(96, 27))

    def forward(self, context, tokens, kinematic):
        tokens = tokens[:, -self.slots:]
        valid = tokens[..., -1:] != 0
        if self.relative:
            tokens = torch.cat((tokens, (tokens[..., :7] - tokens[:, -1:, :7]) * valid), dim=-1)
        if self.arch in ("gru", "transformer", "query"):
            x = torch.cat((context[:, None].expand(-1, self.slots, -1), tokens), dim=-1)
            if self.arch == "gru":
                x, _ = self.encoder(x)
            elif self.arch == "query":
                x = self.project(x)
                q = x[:, -1:]
                update, _ = self.attention(q, x, x, key_padding_mask=~valid.squeeze(-1), need_weights=False)
                x = self.norm(q + update)
            else:
                x = self.encoder(self.project(x), src_key_padding_mask=~valid.squeeze(-1))
            x = x[:, -1]
        else:
            x = tokens.flatten(1)
        if self.command_features:
            x = torch.cat((x, kinematic), dim=1)
        return self.head(torch.cat((context, x), dim=1)).reshape(-1, 9, 3) * 10


class DiskCorrector(nn.Module):
    """Use the same per-disk geometry and decoder for both history mixers."""

    def __init__(self, arch, slots, mlp_history_width=96):
        super().__init__()
        self.slots = slots
        self.relative = True
        self.command_features = slots > 1
        width = 48
        self.query = nn.Sequential(nn.Linear(47 + 9 + 5 + 6, 96), nn.GELU(), nn.Linear(96, width))
        self.register_buffer("disk_depth", torch.linspace(.1, .9, 9).reshape(1, 9, 1))
        if arch == "disk_attention":
            self.token = nn.Sequential(nn.Linear(16, width), nn.GELU(), nn.Linear(width, width))
            self.mixer = nn.MultiheadAttention(width, 4, batch_first=True)
        else:
            self.token = nn.Sequential(nn.Linear(slots * 16, mlp_history_width), nn.GELU(),
                                       nn.Linear(mlp_history_width, width))
            self.mixer = None
        self.spatial = (
            nn.TransformerEncoderLayer(width, 4, 96, 0., "gelu", batch_first=True, norm_first=True)
            if arch == "disk_spatial" else None
        )
        self.head = nn.Sequential(nn.Linear(2 * width, 96), nn.GELU(), nn.Linear(96, 3))

    def forward(self, context, tokens, kinematic):
        tokens = tokens[:, -self.slots:]
        valid = tokens[..., -1:].bool()
        current = tokens[:, -1]
        kinematic = kinematic if self.command_features else torch.zeros_like(kinematic)
        geometry = torch.cat((context[:, :9, None], context[:, 10:19, None],
                              context[:, 20:].reshape(-1, 9, 3),
                              self.disk_depth.expand(len(context), -1, -1)), dim=-1)
        global_input = torch.cat((context, current, kinematic), dim=-1)
        q = self.query(torch.cat((global_input[:, None].expand(-1, 9, -1), geometry), dim=-1))
        if self.spatial is not None:
            q = self.spatial(q)
        x = torch.cat((tokens, (tokens[..., :7] - current[:, None, :7]) * valid), dim=-1)
        if self.mixer is not None:
            z = self.token(x)
            z, _ = self.mixer(q, z, z, key_padding_mask=~valid.squeeze(-1), need_weights=False)
        else:
            z = self.token(x.flatten(1))[:, None].expand(-1, 9, -1)
        return self.head(torch.cat((q, z), dim=-1)) * 10


class HistoryResidual(nn.Module):
    def __init__(self, arch, checkpoint, mlp_history_width=96):
        super().__init__()
        self.current = DiskCorrector("disk_mlp", 1)
        self.current.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
        self.current.requires_grad_(False)
        self.residual = DiskCorrector(arch, WINDOWS["long"], mlp_history_width)
        nn.init.zeros_(self.residual.head[-1].weight)
        nn.init.zeros_(self.residual.head[-1].bias)
        self.command_features = True
        self.relative = True

    def forward(self, context, tokens, kinematic):
        return self.current(context, tokens, kinematic) + self.residual(context, tokens, kinematic)


def paired_delta(candidate, baseline, truth, routing):
    err = lambda p: np.linalg.norm(p - truth, axis=-1).mean(axis=1)
    delta = err(candidate) - err(baseline)
    _, group = np.unique(routing, return_inverse=True)
    sums = np.bincount(group, weights=delta)
    counts = np.bincount(group)
    samples = np.random.default_rng(3108).integers(len(sums), size=(5000, len(sums)))
    boot = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return {"candidate_minus_baseline_mm": float(delta.mean()),
            "routing_bootstrap_95_ci_mm": np.quantile(boot, [.025, .975]).tolist(),
            "routings": len(sums)}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return torch.cat([p + model(c.to(device), x.to(device), k.to(device)).cpu()
                      for c, x, k, p, _ in loader]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=HERE)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--split", choices=("protocol", "routing"), default="protocol",
                        help="Hold out protocol combinations or entire disk-angle configurations")
    parser.add_argument("--matched-command", action="store_true",
                        help="Give every model the same causal command features")
    parser.add_argument("--query-study", action="store_true",
                        help="Compare current-query attention against sequence baselines with matched features")
    parser.add_argument("--disk-study", action="store_true",
                        help="Compare per-disk attention with per-disk MLP ablations")
    parser.add_argument("--history-residual-base", type=Path,
                        help="Freeze this disk_mlp_current checkpoint and train history residuals")
    parser.add_argument("--residual-mlp-width", type=int, default=96,
                        help="Hidden width of the flattened MLP history mixer; 41 matches the attention budget")
    parser.add_argument("--model", help="Run only the named model from the selected comparison")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.batch_size) < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Expected positive epochs/threads/batch size and a new or empty output directory")
    if args.disk_study and (args.query_study or args.split != "routing" or not args.matched_command):
        parser.error("--disk-study requires --split routing --matched-command without --query-study")
    if args.history_residual_base and (not args.disk_study or not args.history_residual_base.is_file()):
        parser.error("--history-residual-base requires --disk-study and an existing checkpoint")
    if args.residual_mlp_width < 1 or (args.residual_mlp_width != 96 and not args.history_residual_base):
        parser.error("A custom positive --residual-mlp-width requires --history-residual-base")
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    angles, pull, truth, obs, kin, split, traj, groups, reverse, down20 = load_data(args.data_root)
    _, route_index = np.unique(angles, axis=0, return_inverse=True)
    packed = (args.data_root / "trajectories.npz").is_file()
    if packed and (args.split != "routing" or args.fold != 0):
        parser.error("Packed data uses its fixed routing split; pass --split routing and omit --fold")
    if args.query_study and (args.split != "routing" or not args.matched_command or args.fold != 0):
        parser.error("--query-study requires --split routing --matched-command and fold 0")
    if args.query_study and not packed:
        n = int(route_index.max()) + 1
        if n < 12:
            parser.error("--query-study needs at least 12 distinct configurations")
        order = np.random.default_rng(3108).permutation(n)
        memberships = np.zeros(n, dtype=int)
        holdout = max(2, n // 6)
        memberships[order[-2 * holdout:-holdout]] = 1
        memberships[order[-holdout:]] = 2
        split = memberships[route_index]
    elif args.split == "routing" and not packed:
        if len(np.unique(route_index)) != 3:
            raise ValueError("Expected three distinct angle configurations for three folds")
        split = route_index
    subsets = [np.flatnonzero(split == (i + args.fold) % 3) for i in range(3)]
    assert sum(len(np.unique(groups[i])) for i in subsets) == len(np.unique(groups))
    if args.split == "routing":
        assert sum(len(np.unique(route_index[i])) for i in subsets) == len(np.unique(route_index))
    angles, pull, obs, kin = map(torch.from_numpy, (angles, pull, obs, kin))
    p = nominal_shape(load_nominal(DEFAULT_1003, device), pull[:, None], angles)
    angles = torch.deg2rad(angles)
    c = torch.cat((angles.sin(), angles.cos(), p.flatten(1) / 100), dim=1)
    data = [TensorDataset(c[i], obs[i], kin[i], p[i], torch.from_numpy(truth[i])) for i in subsets]
    val, test = [DataLoader(d, batch_size=args.batch_size) for d in data[1:]]
    vi, ti = subsets[1:]
    masks = {"all": np.ones(len(ti), bool), "after_reversal_0p5s": reverse[ti], "descending_20mm": down20[ti]}

    def score(pred):
        return {name: {"frames": int(mask.sum()), **metrics(pred[mask], truth[ti][mask])}
                for name, mask in masks.items() if mask.any()}

    report = {"seed": args.seed, "fold": args.fold, "epochs": args.epochs, "device": device,
              "split_policy": args.split, "matched_command": args.matched_command, "window_slots": WINDOWS,
              "data_root": str(args.data_root), "query_study": args.query_study,
              "disk_study": args.disk_study, "batch_size": args.batch_size,
              "history_residual_base": str(args.history_residual_base) if args.history_residual_base else None,
              "residual_mlp_width": args.residual_mlp_width,
              "sample_interval_s": .1, "split_counts": {
                  name: {"frames": len(i), "trajectories": len(np.unique(traj[i])),
                         "routings": len(np.unique(route_index[i])),
                         "protocol_groups": np.unique(groups[i]).tolist()}
                  for name, i in zip(("train", "validation", "test"), subsets, strict=True)},
              "prior": score(p[ti].numpy()), "models": {}}
    arrays = {"trajectory": traj[ti], "truth_mm": truth[ti], "prior_mm": p[ti].numpy(),
              "routing_index": route_index[ti],
              "pull_mm": pull[ti].numpy(), "group": groups[ti], **masks}
    settings = [(arch, window) for arch in ("mlp", "gru", "transformer") for window in WINDOWS]
    if args.disk_study:
        settings = [("disk_mlp", "current"), ("disk_mlp", "long"), ("disk_attention", "long"),
                    ("mlp", "long")]
        if args.model == "disk_spatial_current":
            settings = [("disk_spatial", "current")]
        if args.history_residual_base:
            settings = [("disk_mlp", "long"), ("disk_attention", "long")]
    elif args.query_study:
        settings = [("mlp", "current"), ("mlp", "long"), ("gru", "long"),
                    ("transformer", "current"), ("transformer", "long"),
                    ("query", "current"), ("query", "long")]
    elif args.matched_command:
        settings = [("mlp", "current"), ("mlp", "long"), ("gru", "long"),
                    ("transformer", "current"), ("transformer", "short"), ("transformer", "long")]
    else:
        settings.append(("kinematic", "current"))
    if args.model:
        settings = [(arch, window) for arch, window in settings if f"{arch}_{window}" == args.model]
        if not settings:
            parser.error("--model is not part of the selected comparison")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.history_residual_base:
        base = DiskCorrector("disk_mlp", 1).to(device)
        base.load_state_dict(torch.load(args.history_residual_base, map_location="cpu", weights_only=True)["state_dict"])
        arrays["disk_mlp_current"] = predict(base, test, device)
        report["frozen_current"] = score(arrays["disk_mlp_current"])
    for arch, window in settings:
        mode = f"{arch}_{window}"
        torch.manual_seed(args.seed)
        model = (DiskCorrector(arch, WINDOWS[window]) if arch.startswith("disk_")
                 else Corrector(arch, WINDOWS[window], args.matched_command,
                                args.query_study or args.disk_study)).to(device)
        if args.history_residual_base:
            model = HistoryResidual(arch, args.history_residual_base, args.residual_mlp_width).to(device)
        train = DataLoader(data[0], batch_size=args.batch_size, shuffle=True,
                           generator=torch.Generator().manual_seed(args.seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        best, state, history = float("inf"), None, []
        if args.history_residual_base:
            best = metrics(predict(model, val, device), truth[vi])["mean_mm"]
            best_epoch, state = 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for epoch in range(1, args.epochs + 1):
            model.train()
            for context, x, k, prior, y in train:
                correction = model(context.to(device), x.to(device), k.to(device))
                loss = nn.functional.smooth_l1_loss(correction, (y - prior).to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            value = metrics(predict(model, val, device), truth[vi])["mean_mm"]
            history.append(value)
            if value < best:
                best, best_epoch = value, epoch
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                print(f"{mode} epoch {epoch}/{args.epochs}: validation {value:.4f} mm", flush=True)
        if state is None:
            raise RuntimeError(f"No finite checkpoint for {mode}")
        model.load_state_dict(state)
        pred = predict(model, test, device)
        arrays[mode] = pred
        report["models"][mode] = {"best_epoch": best_epoch, "validation_mm": history, "test": score(pred),
                                  "parameters": sum(q.numel() for q in model.parameters()),
                                  "trainable_parameters": sum(q.numel() for q in model.parameters()
                                                              if q.requires_grad)}
        torch.save({"state_dict": state, "architecture": arch, "slots": WINDOWS[window],
                    "command_features": model.command_features, "relative": model.relative,
                    "history_residual": bool(args.history_residual_base),
                    "residual_mlp_width": args.residual_mlp_width},
                   args.output / f"{mode}.pt")
        print(mode, report["models"][mode]["test"], flush=True)
    if args.disk_study:
        comparisons = (("disk_attention_long", "disk_mlp_long"), ("disk_attention_long", "mlp_long"),
                       ("disk_attention_long", "disk_mlp_current"),
                       ("disk_mlp_long", "disk_mlp_current"))
        report["paired_test_differences"] = {
            f"{a}_vs_{b}": {
                name: paired_delta(arrays[a][mask], arrays[b][mask], truth[ti][mask], route_index[ti][mask])
                for name, mask in masks.items() if mask.any()
            }
            for a, b in comparisons if a in arrays and b in arrays
        }
    np.savez_compressed(args.output / "test_predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
