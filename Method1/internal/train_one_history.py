"""Train matched endpoint-only residual estimators on fixed PCS scan splits."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT / "1003_model_release"
DEFAULT_DATA = ROOT / "energy_elastic_pcs/random_offset_2000/scans.npz"
DEFAULT_1003 = RELEASE / "models" / "1003" / "1003_transformer.pt"
CONTEXT_DIM = 47  # sin/cos of ten angles, plus 27 nominal coordinates
TOKEN_DIM = 7  # pull, tip position, tip axis
MODES = ("current_mlp", "previous_mlp", "previous_transformer")
ABLATION_MODES = {f"h{h}_{arch}": (arch, h + 1)
                  for arch in ("mlp", "transformer") for h in (0, 1, 3)}
MODEL_SPECS = dict(zip(MODES, (("mlp", 1), ("mlp", 2), ("transformer", 2)))) | ABLATION_MODES
CNN_MODE = "h3_cnn"
MODEL_SPECS[CNN_MODE] = ("cnn", 4)
TRANSFORMER_CONFIGS = {
    "1003": {"d_model": 192, "nhead": 8, "num_layers": 6, "ff_dim": 576, "dropout": 0.10},
    "small": {"d_model": 48, "nhead": 4, "num_layers": 2, "ff_dim": 96, "dropout": 0.10},
}


class ResidualEstimator(nn.Module):
    def __init__(self, mode, transformer_size="1003"):
        super().__init__()
        self.arch, self.slots = MODEL_SPECS[mode]
        if self.arch == "transformer":
            config = TRANSFORMER_CONFIGS[transformer_size]
            width = config["d_model"]
            self.project = nn.Linear(CONTEXT_DIM + TOKEN_DIM, width)
            self.order = nn.Parameter(torch.zeros(1, self.slots, width))
            layer = nn.TransformerEncoderLayer(
                d_model=width, nhead=config["nhead"], dim_feedforward=config["ff_dim"],
                dropout=config["dropout"], activation="gelu", batch_first=True, norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(layer, config["num_layers"])
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 27))
        elif self.arch == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv1d(CONTEXT_DIM + TOKEN_DIM, 64, kernel_size=2), nn.GELU(),
                nn.Conv1d(64, 144, kernel_size=3), nn.GELU(),
            )
            self.head = nn.Linear(144, 27)
        else:
            self.head = nn.Sequential(
                nn.Linear(CONTEXT_DIM + self.slots * TOKEN_DIM, 144), nn.GELU(),
                nn.Linear(144, 144), nn.GELU(), nn.Linear(144, 27),
            )

    def forward(self, context, observation):
        observation = observation[:, -self.slots:]
        if self.arch in ("transformer", "cnn"):
            shared = context[:, None].expand(-1, self.slots, -1)
            tokens = torch.cat((observation, shared), dim=-1)
            if self.arch == "cnn":
                return self.head(self.encoder(tokens.transpose(1, 2))[:, :, -1])
            return self.head(self.encoder(self.project(tokens) + self.order)[:, -1])
        return self.head(torch.cat((context, observation.flatten(1)), dim=-1))


def make_features(angles_deg, pull_mm, tip_mm, tip_axis, nominal_mm):
    """Observations are ordered oldest to newest. No shape labels."""
    angles = torch.deg2rad(angles_deg)
    context = torch.cat((angles.sin(), angles.cos(), nominal_mm.flatten(1) / 100), dim=1)
    obs = torch.cat((pull_mm.unsqueeze(-1) / 40, tip_mm / 100, tip_axis), dim=-1)
    return context, obs


def load_pairs(path, common=False):
    with np.load(path, allow_pickle=False) as data:
        if common:
            scan, current, history = (data[k] for k in (
                "common_scan_idx", "common_target_idx", "common_h3_history_idx"))
        else:
            scan, current, previous = (data[k] for k in ("h1_scan_idx", "h1_target_idx", "h1_history_idx"))
            history = previous[:, None]
        offsets = np.arange(3 if common else 1, 0, -1)
        if not np.array_equal(history, current[:, None] - offsets) or np.any(history < 0):
            raise ValueError("Invalid history indices")
        steps = np.column_stack((history, current))
        pulls = data["pull_mm"][scan[:, None], steps]
        if not np.allclose(np.diff(pulls, axis=1), 5):
            raise ValueError("Expected consecutive 5 mm pull steps in the same scan")
        memberships = data["split"][scan]
        return (
            data["angles_deg"][scan], pulls, data["tip_position_mm"][scan[:, None], steps],
            data["tip_axis"][scan[:, None], steps], data["positions_mm"][scan, current, 1:10],
            memberships, data["scan_ids"][scan], current,
        )


def load_nominal(checkpoint, device):
    sys.path.insert(0, str(RELEASE / "python"))
    from compare_legacy_transformer_uiuc_gatech import LegacyTipPoseGradientStateEstimator
    from estimate_state_from_tip_pose import EstimatorConfig

    return LegacyTipPoseGradientStateEstimator(checkpoint, device=device, config=EstimatorConfig(steps=1))


@torch.no_grad()
def nominal_shape(estimator, pulls, angles, batch_size=256):
    outputs = []
    for i in range(0, len(pulls), batch_size):
        sl = slice(i, i + batch_size)
        cm, _ = estimator.forward(pulls[sl, -1].to(estimator.device) / 1000,
                                  angles[sl].to(estimator.device))
        outputs.append((cm[:, :9] * 10).cpu())
    return torch.cat(outputs)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return torch.cat([
        prior + model(context.to(device), obs.to(device)).cpu().reshape(-1, 9, 3)
        for context, obs, prior, _ in loader
    ])


def metrics(pred, truth):
    error = np.linalg.norm(pred - truth, axis=-1)
    return {"mean_mm": float(error.mean()), "p90_mm": float(np.quantile(error, .9))}


def paired_comparisons(arrays, seed):
    truth = arrays["truth_mm"]
    _, scan_index, counts = np.unique(arrays["scan_id"], return_inverse=True, return_counts=True)
    draws = np.random.default_rng(seed).integers(len(counts), size=(10000, len(counts)))
    scan_errors = {}
    for mode in ABLATION_MODES:
        per_state = np.linalg.norm(arrays[f"{mode}_pred_mm"] - truth, axis=-1).mean(axis=1)
        scan_errors[mode] = np.bincount(scan_index, weights=per_state)
    pairs = [(f"h{h}_{arch}", f"h{ref}_{arch}")
             for arch in ("mlp", "transformer") for h, ref in ((1, 0), (3, 0), (3, 1))]
    pairs += [(f"h{h}_transformer", f"h{h}_mlp") for h in (0, 1, 3)]
    comparisons = {}
    for model, reference in pairs:
        difference = scan_errors[model] - scan_errors[reference]
        resampled = difference[draws].sum(axis=1) / counts[draws].sum(axis=1)
        comparisons[f"{model}_minus_{reference}"] = {
            "mean_diff_mm": float(difference.sum() / counts.sum()),
            "scan_bootstrap_ci95_mm": np.quantile(resampled, [.025, .975]).tolist(),
        }
    return comparisons


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
    cli.add_argument("--nominal-checkpoint", type=Path, default=DEFAULT_1003)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=80)
    cli.add_argument("--batch-size", type=int, default=128)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--transformer-size", choices=tuple(TRANSFORMER_CONFIGS), default="1003",
                     help="Use the original 1003 encoder dimensions or reproduce the earlier small encoder")
    study = cli.add_mutually_exclusive_group()
    study.add_argument("--history-ablation", action="store_true",
                     help="Train 0/1/3-history MLPs and Transformers on common targets")
    study.add_argument("--cnn-baseline", action="store_true",
                       help="Train only the 3-history 1D CNN on the common ablation targets")
    cli.add_argument("--smoke", action="store_true", help="Run one epoch on up to 32 pairs per split")
    args = cli.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        cli.error("epochs and batch-size must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("output directory must be empty")
    torch.set_num_threads(4)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    angles, pulls, tip, axis, truth, split, ids, steps = load_pairs(
        args.data, args.history_ablation or args.cnn_baseline)
    if args.smoke:
        keep = np.concatenate([np.flatnonzero(split == s)[:32] for s in ("train", "validation", "test")])
        angles, pulls, tip, axis, truth, split, ids, steps = (
            a[keep] for a in (angles, pulls, tip, axis, truth, split, ids, steps)
        )
    angles, pulls, tip, axis, truth = [
        torch.as_tensor(a, dtype=torch.float32) for a in (angles, pulls, tip, axis, truth)
    ]
    prior = nominal_shape(load_nominal(args.nominal_checkpoint, device), pulls, angles)
    context, obs = make_features(angles, pulls, tip, axis, prior)
    subsets = {s: np.flatnonzero(split == s) for s in ("train", "validation", "test")}
    datasets = {s: TensorDataset(context[idx], obs[idx], prior[idx], truth[idx])
                for s, idx in subsets.items()}
    val = DataLoader(datasets["validation"], batch_size=args.batch_size)
    test = DataLoader(datasets["test"], batch_size=args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    test_idx = subsets["test"]
    arrays = {"scan_id": ids[test_idx], "step_index": steps[test_idx],
              "pull_mm": pulls[test_idx, -1].numpy(), "truth_mm": truth[test_idx].numpy(),
              "nominal_mm": prior[test_idx].numpy()}
    report = {"smoke": args.smoke, "seed": args.seed, "data": str(args.data),
              "nominal_checkpoint": str(args.nominal_checkpoint),
              "history_ablation": args.history_ablation, "batch_size": args.batch_size,
              "cnn_baseline": args.cnn_baseline,
              "transformer_size": args.transformer_size,
              "transformer_encoder_config": TRANSFORMER_CONFIGS[args.transformer_size],
              "epochs": 1 if args.smoke else args.epochs, "learning_rate": 1e-3,
              "scan_counts": {k: len(np.unique(ids[v])) for k, v in subsets.items()},
              "sample_counts": {k: len(v) for k, v in subsets.items()},
              "nominal_1003_test": metrics(arrays["nominal_mm"], arrays["truth_mm"]), "models": {}}
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    epochs = 1 if args.smoke else args.epochs
    modes = (CNN_MODE,) if args.cnn_baseline else ABLATION_MODES if args.history_ablation else MODES
    for mode in modes:
        torch.manual_seed(args.seed)
        model = ResidualEstimator(mode, args.transformer_size).to(device)
        parameters = sum(p.numel() for p in model.parameters())
        size_label = f", encoder={args.transformer_size}" if model.arch == "transformer" else ""
        print(f"Training {mode} for {epochs} epochs on {device} ({parameters:,} parameters{size_label})",
              flush=True)
        train = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                           generator=torch.Generator().manual_seed(args.seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        best_mean = float("inf")
        best_state = None
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            for c, o, p, y in train:
                correction = model(c.to(device), o.to(device)).reshape(-1, 9, 3)
                loss = loss_fn(correction, (y - p).to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scores = metrics(predict(model, val, device).numpy(), truth[subsets["validation"]].numpy())
            history.append({"epoch": epoch, **scores})
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(f"{mode} epoch {epoch}/{epochs}: validation mean {scores['mean_mm']:.3f} mm",
                      flush=True)
            if scores["mean_mm"] < best_mean:
                best_mean, best_epoch = scores["mean_mm"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is None:
            raise RuntimeError(f"No finite validation result for {mode}")
        model.load_state_dict(best_state)
        pred = predict(model, test, device).numpy()
        scores = metrics(pred, arrays["truth_mm"])
        arrays[f"{mode}_pred_mm"] = pred
        report["models"][mode] = {"best_epoch": best_epoch, "test": scores, "validation_history": history,
                                  "parameters": parameters}
        torch.save({"mode": mode, "model_state_dict": best_state,
                    "transformer_size": args.transformer_size,
                    "nominal_checkpoint": str(args.nominal_checkpoint)}, args.output / f"{mode}.pt")
        print(f"{mode}: best epoch {best_epoch}, test {scores}", flush=True)
    if args.history_ablation:
        report["paired_comparisons"] = paired_comparisons(arrays, args.seed)
    np.savez_compressed(args.output / "test_predictions.npz", **arrays)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
