"""Train a command-only disk shape regressor on a matched simulation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from command_shape import (
    ADAPTER, CONTRACT, HISTORY_CONTRACT, NETWORKS, PHYSICS, POSITION_SCALE, REVISIONS, SPLITS,
    CommandShape, load_targets, simulation_data, xyz_scores,
)
from train_next_shape import predict


def main(with_history=False):
    parser = argparse.ArgumentParser(description="Train Method3 with previous XYZ." if with_history else __doc__)
    parser.add_argument("--model", choices=NETWORKS, required=True)
    parser.add_argument("--source", choices=PHYSICS, required=True)
    parser.add_argument("--data", type=Path, help="Override the matched simulation scans for this source")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke", action="store_true", help="One epoch on up to 32 samples per split")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Expected positive epochs and batch size")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected a finite positive learning rate")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Use a new or empty output directory")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    path = args.data.resolve() if args.data else simulation_data(args.source)
    commands, truth, split, ids, target = load_targets(path, with_history=with_history)
    subsets = {s: np.flatnonzero(split == s) for s in SPLITS}
    if args.smoke:
        subsets = {s: i[:32] for s, i in subsets.items()}
    epochs = 1 if args.smoke else args.epochs
    loaders = {
        s: DataLoader(TensorDataset(torch.from_numpy(commands[i]), torch.from_numpy(truth[i] / POSITION_SCALE)),
                      batch_size=args.batch_size, shuffle=s == "train",
                      generator=torch.Generator().manual_seed(args.seed))
        for s, i in subsets.items()
    }
    model = CommandShape(args.model, with_history=with_history).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = (None if model.is_mlp else
                 torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=min(5e-5, args.lr)))
    best, best_epoch, state = float("inf"), None, None
    validation = []
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(x.to(device)), y.to(device), beta=.01)
            loss.backward()
            if scheduler is not None:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        pred = predict(model, loaders["validation"], device)
        mean = float(np.linalg.norm(pred - truth[subsets["validation"]], axis=-1).mean())
        if not np.isfinite(mean):
            raise RuntimeError(f"Non-finite validation error at epoch {epoch}")
        validation.append(mean)
        if mean < best:
            best, best_epoch = mean, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"{args.model} {epoch}/{epochs}: validation {mean:.3f} mm", flush=True)

    model.load_state_dict(state)
    pred = predict(model, loaders["test"], device)
    test = subsets["test"]
    result = xyz_scores(pred, truth[test])
    provenance = {
        "contract": HISTORY_CONTRACT if with_history else CONTRACT, "model": args.model, "source": args.source,
        "adapter": None if model.is_mlp else ADAPTER,
        "upstream_revision": None if model.is_mlp else REVISIONS[model.network.source],
        "smoke": args.smoke,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({**provenance, "state_dict": state}, args.output / "model.pt")
    extra = {"previous_xyz_mm": commands[test, 11:].reshape(-1, 10, 3)} if with_history else {}
    np.savez_compressed(args.output / "test_predictions.npz", scan_id=ids[test],
                        target_step=target[test], target_pull_mm=commands[test, 0],
                        angles_deg=commands[test, 1:11], truth_mm=truth[test], prediction_mm=pred, **extra)
    report = {
        **provenance, "data": str(path), "device": device, "seed": args.seed,
        "epochs": epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "sample_counts": {s: len(i) for s, i in subsets.items()},
        "best_epoch": best_epoch, "best_validation_mm": best,
        "validation_mm": validation, "test": result,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
