"""Spatial PCS adapters for upstream attention blocks; no temporal claims."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

MODELS = ("itransformer", "timexer", "patchtst", "crossformer", "timer")
ROOT = Path(__file__).resolve().parents[2]
REVISIONS = {
    "upstream_tsl": "4e938a1767106324dd753b2a44832bf870a0252e",
    "upstream_timer": "1ff8d1afc073182e6d46022069ff32470ab47945",
}


class SpatialBackbone(nn.Module):
    def __init__(self, kind, width=32, layers=2, dropout=.05, heads=4, ff_mult=2, global_dim=0,
                 previous_pose_only=False, routing_angles=True, command_only=False,
                 command_history=False):
        super().__init__()
        if previous_pose_only and kind not in ("timer", "itransformer"):
            raise ValueError("Previous-pose layout supports Timer and iTransformer")
        self.kind = kind
        self.previous_pose_only = previous_pose_only
        self.routing_angles = routing_angles
        self.command_only = command_only
        self.command_history = command_history
        if command_history and not command_only:
            raise ValueError("Command history requires the command input layout")
        if command_only and (previous_pose_only or not routing_angles or kind not in ("timer", "itransformer")):
            raise ValueError("Command-only layout supports Timer and iTransformer with routing angles")
        if not routing_angles and (previous_pose_only or kind not in ("timer", "itransformer")):
            raise ValueError("Angle-free layout supports Timer and iTransformer next-shape models")
        self.channels = (6 if command_history else 3) if command_only else 9 if previous_pose_only else 7 if routing_angles else 5
        self.source = "upstream_timer" if kind == "timer" else "upstream_tsl"
        upstream = ROOT / "output" / self.source
        if not (upstream / "models").is_dir():
            raise FileNotFoundError(f"Missing upstream checkout: {upstream}")
        sys.path.insert(0, str(upstream))
        self.register_buffer("depth", torch.arange(1, 11).reshape(1, 10, 1) / 10)
        self.register_buffer("disk_id", torch.eye(10).unsqueeze(0))
        cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=10, pred_len=10,
                              enc_in=self.channels, d_model=width, n_heads=heads, e_layers=layers,
                              d_ff=width * ff_mult,
                              factor=3, activation="gelu", dropout=dropout, embed="fixed",
                              freq="h", features="M", use_norm=False, patch_len=2)
        if kind == "itransformer":
            model = importlib.import_module("models.iTransformer").Model(cfg)
            self.embedding, self.encoder = model.enc_embedding, model.encoder
            output_dim = self.channels * width
        elif kind == "timexer":
            cfg.enc_in = 3
            model = importlib.import_module("models.TimeXer").Model(cfg)
            self.embedding, self.encoder, self.exogenous = model.en_embedding, model.encoder, model.ex_embedding
            output_dim = 3 * width
        elif kind == "patchtst":
            model = importlib.import_module("models.PatchTST").Model(cfg, patch_len=2, stride=2)
            self.embedding, self.encoder = model.patch_embedding, model.encoder
            output_dim = 7 * width
        elif kind == "crossformer":
            embed = importlib.import_module("layers.Embed")
            attention = importlib.import_module("layers.SelfAttention_Family")
            self.embedding = embed.PatchEmbedding(width, 2, 2, 0, dropout)
            self.channel_embedding = nn.Parameter(torch.randn(1, 7, 1, width) * .02)
            self.encoder = nn.Sequential(*(attention.TwoStageAttentionLayer(
                cfg, 5, cfg.factor, width, cfg.n_heads, cfg.d_ff, dropout) for _ in range(layers)))
            output_dim = 7 * width
        else:
            model = importlib.import_module("models.TimerBackbone").Model(cfg)
            self.embedding, self.encoder = model.patch_embedding, model.decoder
            output_dim = self.channels * width
        self.head = nn.Sequential(nn.Linear(output_dim + self.channels + 10 + global_dim, 96), nn.GELU(),
                                  nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, x, global_features=None):
        if self.command_only:
            spatial = torch.stack((x[:, :10], x[:, 10:20], x[:, 20:21].expand(-1, 10)), dim=-1)
            if self.command_history:
                spatial = torch.cat((spatial, x[:, 21:].reshape(-1, 10, 3)), dim=-1)
            return self.decode_spatial(spatial, global_features)
        batch = len(x)
        pull_end = (21 if self.previous_pose_only else 22) if self.routing_angles else 2
        xyz = x[:, pull_end:pull_end + 30].reshape(batch, 10, 3)
        if self.routing_angles:
            controls = torch.cat((torch.stack((x[:, :10], x[:, 10:20]), dim=-1),
                                  x[:, None, 20:pull_end].expand(-1, 10, -1)), dim=-1)
        else:
            controls = x[:, None, :2].expand(-1, 10, -1)
        spatial = torch.cat((xyz, controls), dim=-1)
        if self.previous_pose_only:
            spatial = torch.cat((spatial, x[:, 51:].reshape(batch, 10, 3)), dim=-1)
        return self.decode_spatial(spatial, global_features)

    def decode_spatial(self, spatial, global_features):
        batch = len(spatial)
        if self.kind == "itransformer":
            latent, _ = self.encoder(self.embedding(spatial, None))
            latent = latent.flatten(1)[:, None].expand(-1, 10, -1)
        elif self.kind == "timexer":
            embedded, _ = self.embedding(spatial[:, :, :3].transpose(1, 2))
            latent = self.encoder(embedded, self.exogenous(spatial[:, :, 3:], None)).reshape(batch, 3, 6, -1)
            # The last token carries the cross-attended commands.
            latent = latent[:, :, :-1] + latent[:, :, -1:]
            latent = latent.transpose(1, 2).flatten(2).repeat_interleave(2, dim=1)
        else:
            embedded, _ = self.embedding(spatial.transpose(1, 2))
            if self.kind == "crossformer":
                latent = self.encoder(embedded.reshape(batch, 7, 5, -1) + self.channel_embedding)
            else:
                latent, _ = self.encoder(embedded)
                latent = latent.reshape(batch, self.channels, embedded.shape[1], -1)
                latent = latent[:, :, :5]
            latent = latent.transpose(1, 2).flatten(2).repeat_interleave(2, dim=1)
        features = (latent, spatial, self.disk_id.expand(batch, -1, -1))
        if global_features is not None:
            features += (global_features[:, None].expand(-1, 10, -1),)
        return self.head(torch.cat(features, dim=-1))
