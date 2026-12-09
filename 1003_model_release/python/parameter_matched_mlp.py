#!/usr/bin/env python3
"""Parameter-matched MLP baseline for the 0930 Transformer.

The model deliberately keeps the same token projection and 11x320 exposed
state size as 0930, then removes all attention and sequence mixing.  A plain
flattened residual MLP predicts the ten disk positions and terminal direction.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn


class MLPOutput(NamedTuple):
    disks: torch.Tensor
    orientation: torch.Tensor
    state: torch.Tensor


class ParameterMatchedMLP(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int = 7,
        seq_len: int = 11,
        token_dim: int = 320,
        trunk_dim: int = 1024,
        bottleneck_dim: int = 1344,
        output_tokens: int = 10,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.token_dim = int(token_dim)
        self.output_tokens = int(output_tokens)

        # This exposed state has exactly the same shape as 0930 H0.
        self.token_projection = nn.Sequential(
            nn.Linear(in_dim, token_dim),
            nn.LayerNorm(token_dim),
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(1, seq_len, token_dim)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        self.input_projection = nn.Linear(seq_len * token_dim, trunk_dim)
        self.input_norm = nn.LayerNorm(trunk_dim)
        self.input_dropout = nn.Dropout(dropout)

        self.residual_norm = nn.LayerNorm(trunk_dim)
        self.residual_expand = nn.Linear(trunk_dim, bottleneck_dim)
        self.residual_contract = nn.Linear(bottleneck_dim, trunk_dim)
        self.residual_dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(trunk_dim)
        self.activation = nn.GELU()

        self.position_head = nn.Linear(trunk_dim, output_tokens * 3)
        self.orientation_head = nn.Linear(trunk_dim, 3)

    def encode_state(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.token_projection(tokens) + self.position_embedding

    def decode_state(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = state.flatten(start_dim=1)
        hidden = self.input_dropout(
            self.input_norm(self.activation(self.input_projection(hidden)))
        )
        residual = self.residual_norm(hidden)
        residual = self.residual_expand(residual)
        residual = self.residual_dropout(self.activation(residual))
        residual = self.residual_contract(residual)
        hidden = self.output_norm(hidden + self.residual_dropout(residual))
        disks = self.position_head(hidden).view(
            -1, self.output_tokens, 3
        )
        orientation = self.orientation_head(hidden)
        return disks, orientation

    def forward(self, tokens: torch.Tensor) -> MLPOutput:
        state = self.encode_state(tokens)
        disks, orientation = self.decode_state(state)
        return MLPOutput(disks=disks, orientation=orientation, state=state)


class ResidualMLPBlock(nn.Module):
    def __init__(
        self, width: int, bottleneck_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, bottleneck_dim)
        self.contract = nn.Linear(bottleneck_dim, width)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = self.norm(hidden)
        residual = self.dropout(self.activation(self.expand(residual)))
        residual = self.dropout(self.contract(residual))
        return hidden + residual


class DeepParameterMatchedMLP(nn.Module):
    """Stronger four-block ResMLP baseline with ~the same parameters as 0930."""

    def __init__(
        self,
        *,
        in_dim: int = 7,
        seq_len: int = 11,
        token_dim: int = 320,
        trunk_dim: int = 768,
        bottleneck_dim: int = 592,
        num_blocks: int = 4,
        output_tokens: int = 10,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.token_dim = int(token_dim)
        self.output_tokens = int(output_tokens)
        self.token_projection = nn.Sequential(
            nn.Linear(in_dim, token_dim),
            nn.LayerNorm(token_dim),
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(1, seq_len, token_dim)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        self.input_projection = nn.Linear(seq_len * token_dim, trunk_dim)
        self.input_norm = nn.LayerNorm(trunk_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.blocks = nn.ModuleList(
            [
                ResidualMLPBlock(trunk_dim, bottleneck_dim, dropout)
                for _ in range(num_blocks)
            ]
        )
        self.output_norm = nn.LayerNorm(trunk_dim)
        self.position_head = nn.Linear(trunk_dim, output_tokens * 3)
        self.orientation_head = nn.Linear(trunk_dim, 3)

    def encode_state(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.token_projection(tokens) + self.position_embedding

    def decode_state(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = state.flatten(start_dim=1)
        hidden = self.input_dropout(
            self.input_norm(self.activation(self.input_projection(hidden)))
        )
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.output_norm(hidden)
        disks = self.position_head(hidden).view(
            -1, self.output_tokens, 3
        )
        orientation = self.orientation_head(hidden)
        return disks, orientation

    def forward(self, tokens: torch.Tensor) -> MLPOutput:
        state = self.encode_state(tokens)
        disks, orientation = self.decode_state(state)
        return MLPOutput(disks=disks, orientation=orientation, state=state)
