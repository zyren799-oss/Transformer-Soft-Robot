"""Command-only disk shape models and shared target sampling."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Method1/internal"))
from current_layout import NETWORKS, PHYSICS, ROOT, simulation_data
from pcs_backbones import REVISIONS, SpatialBackbone
from train_next_shape import POSITION_SCALE, SPLITS, scores

CONTRACT = "method2_target_pull_and_angles_to_xyz_v1"
ADAPTER = dict(width=32, layers=2, dropout=.05, heads=4, ff_mult=2)


def load_targets(path):
    with np.load(path, allow_pickle=False) as data:
        scan, target = (data[k] for k in ("h1_scan_idx", "h1_target_idx"))
        positions = data["positions_mm"]
        if np.any(scan < 0) or np.any(target < 0):
            raise ValueError("Expected valid Method1 target indices")
        pulls = np.broadcast_to(data["pull_mm"], positions.shape[:2])
        inputs = np.column_stack((pulls[scan, target], data["angles_deg"][scan])).astype(np.float32)
        xyz = positions[scan, target, 1:].astype(np.float32)
        split, ids = data["split"][scan], data["scan_ids"][scan]
    if inputs.shape != (len(xyz), 11) or xyz.shape != (len(inputs), 10, 3):
        raise ValueError("Expected eleven commands and ten moving disk centers")
    if not np.isfinite(inputs).all() or not np.isfinite(xyz).all():
        raise ValueError("Non-finite simulation input or label")
    if set(split) != set(SPLITS) or sum(len(np.unique(ids[split == s])) for s in SPLITS) != len(np.unique(ids)):
        raise ValueError("Expected nonempty splits with disjoint scan IDs")
    return inputs, xyz, split, ids, target


class CommandShape(nn.Module):
    def __init__(self, name, adapter=None):
        super().__init__()
        model, widths = NETWORKS[name]
        self.is_mlp = model == "mlp"
        if self.is_mlp:
            layers = []
            size = 21
            for width in widths:
                layers.extend((nn.Linear(size, width), nn.GELU()))
                size = width
            self.network = nn.Sequential(*layers, nn.Linear(size, 30))
        else:
            self.network = SpatialBackbone(model, command_only=True, **(adapter or ADAPTER))

    def forward(self, commands):
        radians = torch.deg2rad(commands[:, 1:])
        encoded = torch.cat((radians.sin(), radians.cos(), commands[:, :1] / 40), dim=-1)
        return self.network(encoded).reshape(-1, 10, 3)


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("contract") != CONTRACT:
        raise ValueError(f"Not a Method2 checkpoint: {path}")
    model = CommandShape(saved["model"], saved["adapter"])
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def xyz_scores(prediction, truth):
    result = scores(prediction, truth)
    error = prediction - truth
    for key, values in (("all_ten", error), ("middle_nine", error[:, :-1]), ("tip", error[:, -1])):
        result[key]["coordinate_rmse_mm"] = float(np.sqrt(np.mean(values ** 2)))
    return result
