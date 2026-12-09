#!/usr/bin/env python3
"""Length-direction Transformer with an explicit state-estimation layer.

The encoder first produces one 128-D state token for the base and every disk.
Three independent Transformer branches then decode segment lengths, segment
directions, and terminal orientation.  Disk positions are reconstructed from
the predicted lengths and unit directions, so the output is always one
continuous kinematic chain.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _encoder(
    d_model: int,
    nhead: int,
    ff_dim: int,
    dropout: float,
    layers: int,
) -> nn.Module:
    if layers == 0:
        return nn.Identity()
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=ff_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer,
        num_layers=layers,
        norm=nn.LayerNorm(d_model),
        enable_nested_tensor=False,
    )


class StateLayerLengthDirectionTransformer(nn.Module):
    """Decode a robot shape from an explicit ``[B, 11, D]`` state layer."""

    def __init__(
        self,
        *,
        in_dim: int = 9,
        seq_len: int = 11,
        d_model: int = 128,
        nhead: int = 8,
        shared_layers: int = 2,
        length_layers: int = 2,
        direction_layers: int = 2,
        orientation_layers: int = 1,
        ff_dim: int = 512,
        dropout: float = 0.03,
        max_segment_length_cm: float = 2.7,
        initial_segment_length_cm: float = 2.68,
    ) -> None:
        super().__init__()
        if seq_len != 11:
            raise ValueError("this robot model expects 11 state tokens")
        if not 0.0 < initial_segment_length_cm < max_segment_length_cm:
            raise ValueError("initial segment length must lie inside the hard bound")

        self.in_dim = in_dim
        self.seq_len = seq_len
        self.d_model = d_model
        self.max_segment_length_cm = float(max_segment_length_cm)

        self.input_projection = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.position_embedding = nn.Parameter(torch.empty(1, seq_len, d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        self.shared_transformer = _encoder(
            d_model, nhead, ff_dim, dropout, shared_layers
        )
        # This residual adapter is the named, dedicated state layer.  Its
        # complete output is detached and optimized during online inversion.
        self.state_adapter = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.state_norm = nn.LayerNorm(d_model)

        self.length_transformer = _encoder(
            d_model, nhead, ff_dim, dropout, length_layers
        )
        self.direction_transformer = _encoder(
            d_model, nhead, ff_dim, dropout, direction_layers
        )
        self.orientation_transformer = _encoder(
            d_model, nhead, ff_dim, dropout, orientation_layers
        )

        self.length_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.direction_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        self.orientation_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )

        length_probability = initial_segment_length_cm / max_segment_length_cm
        length_bias = math.log(length_probability / (1.0 - length_probability))
        nn.init.normal_(self.length_head[-1].weight, std=1e-3)
        nn.init.constant_(self.length_head[-1].bias, length_bias)
        nn.init.normal_(self.direction_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.direction_head[-1].bias)
        with torch.no_grad():
            self.direction_head[-1].bias[2] = 1.0
        nn.init.normal_(self.orientation_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.orientation_head[-1].bias)
        with torch.no_grad():
            self.orientation_head[-1].bias[2] = 1.0

    def encode_state(self, input_tokens: torch.Tensor) -> torch.Tensor:
        """Map physical controls to the dedicated ``11 x d_model`` state."""
        hidden = self.input_projection(input_tokens) + self.position_embedding
        hidden = self.shared_transformer(hidden)
        return self.state_norm(hidden + self.state_adapter(hidden))

    def decode_state(
        self, state: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Decode state to positions, lengths, directions, pose, and segments."""
        if state.ndim != 3 or state.shape[1:] != (self.seq_len, self.d_model):
            raise ValueError(
                f"state must have shape [B,{self.seq_len},{self.d_model}], "
                f"got {tuple(state.shape)}"
            )

        length_hidden = self.length_transformer(state)
        direction_hidden = self.direction_transformer(state)
        orientation_hidden = self.orientation_transformer(state)

        length_logits = self.length_head(length_hidden[:, 1:, :]).squeeze(-1)
        lengths_cm = self.max_segment_length_cm * torch.sigmoid(length_logits)
        directions = F.normalize(
            self.direction_head(direction_hidden[:, 1:, :]), dim=-1, eps=1e-6
        )
        segments_cm = lengths_cm.unsqueeze(-1) * directions
        positions_cm = torch.cumsum(segments_cm, dim=1)
        orientation = F.normalize(
            self.orientation_head(orientation_hidden[:, -1, :]), dim=-1, eps=1e-6
        )
        return positions_cm, lengths_cm, directions, orientation, segments_cm

    def forward(
        self, input_tokens: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return self.decode_state(self.encode_state(input_tokens))

