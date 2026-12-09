"""Predict ten target disk centers from commands and previous XYZ observations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_one_history import TRANSFORMER_CONFIGS, metrics
from pcs_backbones import MODELS as UPSTREAM_MODELS, REVISIONS, SpatialBackbone

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "energy_elastic_pcs/random_offset_2000/scans.npz"
SPLITS = ("train", "validation", "test")
POSITION_SCALE = 100.0


def load_pairs(path, history_shape="tip", routing_angles=True):
    with np.load(path, allow_pickle=False) as data:
        scan, target, previous = (data[k] for k in ("h1_scan_idx", "h1_target_idx", "h1_history_idx"))
        if np.any(previous < 0) or not np.array_equal(target, previous + 1):
            raise ValueError("Expected one previous state per target in the same scan")
        grid = data["pull_mm"]
        positions = data["positions_mm"]
        pulls = np.broadcast_to(grid, positions.shape[:2])
        previous_pull, target_pull = pulls[scan, previous], pulls[scan, target]
        if not np.allclose(target_pull - previous_pull, 5, atol=1e-6, rtol=0):
            raise ValueError("Expected a 5 mm command increment")
        history_xyz = (positions[scan, previous, -1] if history_shape == "tip"
                       else positions[scan, previous, 1:].reshape(-1, 30))
        features = (previous_pull / 40, target_pull / 40, history_xyz / POSITION_SCALE)
        if routing_angles:
            angles = np.deg2rad(data["angles_deg"][scan])
            features = (np.sin(angles), np.cos(angles), *features)
        x = np.column_stack(features).astype(np.float32)
        y = positions[scan, target, 1:].astype(np.float32)
        split, ids = data["split"][scan], data["scan_ids"][scan]
    if y.shape != (len(x), 10, 3) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite inputs and ten target disk centers")
    if set(split) != set(SPLITS) or sum(len(np.unique(ids[split == s])) for s in SPLITS) != len(np.unique(ids)):
        raise ValueError("Expected disjoint scan IDs across train, validation and test")
    return x, y, split, ids, previous, target


class NextShape(nn.Module):
    def __init__(self, model, transformer_size, history=True, history_shape="tip", mlp_width=144,
                 mlp_hidden_sizes=None, routing_angles=True):
        super().__init__()
        self.model = model
        self.history = history
        self.history_shape = history_shape
        input_dim = 25 if history_shape == "tip" else 52
        if not routing_angles:
            if model != "mlp" or not history or history_shape != "all":
                raise ValueError("Angle-free NextShape requires MLP with all history XYZ")
            input_dim -= 20
        if model == "mlp":
            hidden_sizes = mlp_hidden_sizes if mlp_hidden_sizes is not None else (mlp_width,) * 2
            layers = []
            for width in hidden_sizes:
                layers.extend((nn.Linear(input_dim, width), nn.GELU()))
                input_dim = width
            self.network = nn.Sequential(*layers, nn.Linear(input_dim, 30))
        else:
            self.register_buffer("depth", torch.arange(1, 11).reshape(1, 10, 1) / 10)
            self.register_buffer("disk_id", torch.eye(10).unsqueeze(0))
            features = input_dim + 2 + 1 + 10 + (3 if history_shape == "all" else 0)
            if model == "cnn":
                self.network = nn.Sequential(
                    nn.Conv1d(features, 64, 3, padding=1), nn.ReLU(),
                    nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(),
                    nn.Conv1d(64, 3, 1),
                )
                return
            config = TRANSFORMER_CONFIGS[transformer_size]
            width = config["d_model"]
            self.disk = nn.Linear(features, width)
            layer = nn.TransformerEncoderLayer(width, config["nhead"], config["ff_dim"], config["dropout"],
                                               activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, config["num_layers"], enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                      nn.Linear(width, 3))

    def forward(self, x):
        if not self.history:
            x = torch.cat((x[:, :22], torch.zeros_like(x[:, 22:])), dim=1)
        if self.model == "mlp":
            return self.network(x).reshape(-1, 10, 3)
        local_angle = torch.stack((x[:, :10], x[:, 10:20]), dim=-1)
        if self.history_shape == "all":
            local_angle = torch.cat((local_angle, x[:, 22:].reshape(-1, 10, 3)), dim=-1)
        features = torch.cat((x[:, None].expand(-1, 10, -1), local_angle,
                              self.depth.expand(len(x), -1, -1),
                              self.disk_id.expand(len(x), -1, -1)), dim=-1)
        if self.model == "cnn":
            return self.network(features.transpose(1, 2)).transpose(1, 2)
        return self.head(self.encoder(self.disk(features)))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x, _ in loader]).numpy() * POSITION_SCALE


def scores(pred, truth):
    return {"all_ten": metrics(pred, truth), "middle_nine": metrics(pred[:, :-1], truth[:, :-1]),
            "tip": metrics(pred[:, -1], truth[:, -1])}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", choices=("transformer", "mlp", "cnn", "both", *UPSTREAM_MODELS),
                     default="transformer")
    cli.add_argument("--history-shape", choices=("tip", "all"), default="tip",
                     help="Use the previous tip XYZ or all ten previous disk positions")
    cli.add_argument("--no-history", action="store_true", help="Do not give the model previous XYZ")
    cli.add_argument("--no-routing-angles", action="store_true", help="Use only two pulls and previous ten XYZ")
    cli.add_argument("--no-chord", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--transformer-size", choices=tuple(TRANSFORMER_CONFIGS), default="1003",
                     help="Encoder dimensions only; all weights are always trained from scratch")
    cli.add_argument("--epochs", type=int, default=80)
    mlp_options = cli.add_mutually_exclusive_group()
    mlp_options.add_argument("--mlp-width", type=int, default=144,
                             help="Width of each of the two MLP hidden layers")
    mlp_options.add_argument("--mlp-hidden-sizes", type=int, nargs="+", metavar="WIDTH",
                             help="Widths of the MLP hidden layers, in order")
    cli.add_argument("--upstream-dropout", type=float, default=.05,
                     help="Dropout for the spatial adaptations of upstream models")
    cli.add_argument("--upstream-width", type=int, default=32)
    cli.add_argument("--upstream-layers", type=int, default=2)
    cli.add_argument("--upstream-heads", type=int, default=4)
    cli.add_argument("--upstream-ff-mult", type=int, default=2)
    cli.add_argument("--lr", type=float, default=None, help="Override the default learning rate")
    cli.add_argument("--validation-only", action="store_true",
                     help="Screen a configuration without scoring or exporting test predictions")
    cli.add_argument("--batch-size", type=int, default=128)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--smoke", action="store_true", help="Run one epoch on up to 32 pairs per split")
    args = cli.parse_args()
    if args.mlp_width < 1:
        cli.error("--mlp-width must be positive")
    if args.mlp_hidden_sizes is not None and min(args.mlp_hidden_sizes) < 1:
        cli.error("--mlp-hidden-sizes must contain only positive widths")
    if min(args.epochs, args.batch_size) < 1 or (args.output.exists() and any(args.output.iterdir())):
        cli.error("Expected positive epochs/batch size and a new or empty output directory")
    upstream = args.model in UPSTREAM_MODELS
    routing_angles = not args.no_routing_angles
    if not routing_angles and (args.model not in ("timer", "itransformer", "mlp")
                               or args.history_shape != "all" or args.no_history):
        cli.error("Angle-free input requires Timer, iTransformer or MLP with all history XYZ")
    if upstream and (args.history_shape != "all" or args.no_history):
        cli.error("Upstream spatial models require --history-shape all")
    if not 0 <= args.upstream_dropout < 1:
        cli.error("--upstream-dropout must be in [0, 1)")
    if (min(args.upstream_width, args.upstream_layers, args.upstream_heads, args.upstream_ff_mult) < 1
            or args.upstream_width % args.upstream_heads):
        cli.error("Expected positive upstream dimensions and width divisible by head count")
    if args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        cli.error("--lr must be finite and positive")
    torch.set_num_threads(4)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    x, y, split, ids, previous, target = load_pairs(args.data, args.history_shape, routing_angles)
    pull_start = 20 if routing_angles else 0
    subsets = {s: np.flatnonzero(split == s) for s in SPLITS}
    if args.smoke:
        subsets = {s: idx[:32] for s, idx in subsets.items()}
    datasets = {s: TensorDataset(torch.from_numpy(x[idx]), torch.from_numpy(y[idx] / POSITION_SCALE))
                for s, idx in subsets.items() if not args.validation_only or s != "test"}
    val = DataLoader(datasets["validation"], batch_size=args.batch_size)
    vi, ti = (subsets[s] for s in SPLITS[1:])
    if not args.validation_only:
        test = DataLoader(datasets["test"], batch_size=args.batch_size)
        arrays = {"truth_mm": y[ti], "scan_id": ids[ti], "previous_step": previous[ti], "target_step": target[ti],
                  "previous_pull_mm": x[ti, pull_start] * 40, "target_pull_mm": x[ti, pull_start + 1] * 40,
                  "previous_tip_mm": x[ti, -3:] * POSITION_SCALE, "disk_numbers": np.arange(2, 12)}
        if args.history_shape == "all":
            arrays["previous_positions_mm"] = x[ti, pull_start + 2:].reshape(-1, 10, 3) * POSITION_SCALE
    epochs = 1 if args.smoke else args.epochs
    report = {"data": str(args.data), "device": device, "seed": args.seed, "smoke": args.smoke,
              "epochs": epochs, "batch_size": args.batch_size, "validation_only": args.validation_only,
              "transformer_size": args.transformer_size,
              "previous_tip_input": not args.no_history, "prediction": "direct_xyz",
              "history_shape": "none" if args.no_history else args.history_shape,
              "transformer_config": TRANSFORMER_CONFIGS[args.transformer_size],
              "sample_counts": {s: len(idx) for s, idx in subsets.items()},
              "routing_angles": routing_angles, "input_features": x.shape[1], "models": {}}
    if args.history_shape == "all" and not args.validation_only:
        report["copy_previous_test"] = scores(arrays["previous_positions_mm"], y[ti])
    args.output.mkdir(parents=True, exist_ok=True)
    for name in (("transformer", "mlp") if args.model == "both" else (args.model,)):
        torch.manual_seed(args.seed)
        model = (SpatialBackbone(name, width=args.upstream_width, layers=args.upstream_layers,
                                 dropout=args.upstream_dropout, heads=args.upstream_heads,
                                 ff_mult=args.upstream_ff_mult, routing_angles=routing_angles) if upstream else
                 NextShape(name, args.transformer_size, not args.no_history, args.history_shape,
                           mlp_width=args.mlp_width, mlp_hidden_sizes=args.mlp_hidden_sizes,
                           routing_angles=routing_angles)).to(device)
        if upstream:
            report.pop("transformer_config")
            report.pop("transformer_size")
            report["spatial_adapter"] = {"checkout": model.source, "revision": REVISIONS[model.source],
                                         "width": args.upstream_width, "layers": args.upstream_layers,
                                         "heads": args.upstream_heads, "ff_mult": args.upstream_ff_mult,
                                         "dropout": args.upstream_dropout,
                                         "spatial_patch_disks": None if name == "itransformer" else 2}
        lr = args.lr if args.lr is not None else (5e-4 if name == "transformer" else 1e-3)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=min(5e-5, lr))
                     if name == "transformer" or upstream else None)
        train = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                           generator=torch.Generator().manual_seed(args.seed))
        best, state, history = float("inf"), None, []
        train_history = []
        start = perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            train_distance = torch.zeros((), device=device)
            for a, b in train:
                opt.zero_grad(set_to_none=True)
                pred, target_y = model(a.to(device)), b.to(device)
                loss = nn.functional.smooth_l1_loss(pred, target_y, beta=.01)
                train_distance += (pred.detach() - target_y).norm(dim=-1).sum()
                loss.backward()
                if name == "transformer" or upstream:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if scheduler is not None:
                scheduler.step()
            train_value = train_distance.item() * POSITION_SCALE / (10 * len(datasets["train"]))
            train_history.append(train_value)
            value = metrics(predict(model, val, device), y[vi])["mean_mm"]
            history.append(value)
            if value < best:
                best, best_epoch = value, epoch
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(f"{name} {epoch}/{epochs}: train {train_value:.3f} mm, "
                      f"validation {value:.3f} mm, elapsed {perf_counter() - start:.1f}s", flush=True)
        if state is None:
            raise RuntimeError(f"No finite validation checkpoint for {name}")
        report["models"][name] = {"best_epoch": best_epoch, "train_mm": train_history,
                                  "validation_mm": history, "best_validation_mm": best, "learning_rate": lr,
                                  "updates": epochs * len(train), "elapsed_s": perf_counter() - start,
                                  "parameters": sum(p.numel() for p in model.parameters())}
        if args.validation_only:
            print(f"{name} best validation: {best:.3f} mm at epoch {best_epoch}", flush=True)
            continue
        model.load_state_dict(state)
        pred = predict(model, test, device)
        arrays[f"{name}_pred_mm"] = pred
        results = scores(pred, y[ti])
        report["models"][name]["test"] = results
        mlp_config = {}
        if name == "mlp":
            if args.mlp_hidden_sizes is None:
                mlp_config = {"mlp_width": args.mlp_width}
            else:
                mlp_config = {"mlp_hidden_sizes": args.mlp_hidden_sizes}
        report["models"][name].update(mlp_config)
        torch.save({"state_dict": state, "model": name, "transformer_size": args.transformer_size,
                    **mlp_config,
                    "history": not args.no_history, "history_shape": args.history_shape,
                    "routing_angles": routing_angles,
                    "spatial_adapter": report.get("spatial_adapter"),
                    "prediction": "direct_xyz"},
                   args.output / f"{name}.pt")
        print(f"{name} test: {results}", flush=True)
    if not args.validation_only:
        np.savez_compressed(args.output / "test_predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
