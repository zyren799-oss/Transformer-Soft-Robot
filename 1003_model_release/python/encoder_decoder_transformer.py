#!/usr/bin/env python3
"""Encoder-decoder Transformer used by the 0930-D forward model.

The encoder is deliberately compatible with the historical 0930 model.  Ten
actuation-conditioned query tokens are then decoded jointly, without a causal
mask.  The query tensor before the decoder is an explicit state-estimation
interface: it can be corrected while the physical commands, encoder memory,
and network weights stay frozen.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn


class EncoderDecoderOutput(NamedTuple):
    disks: torch.Tensor
    orientation: torch.Tensor
    memory: torch.Tensor
    initial_queries: torch.Tensor
    decoded_queries: torch.Tensor


class EncoderDecoderDiskTransformer(nn.Module):
    """Predict ten disk positions and the terminal direction."""

    def __init__(
        self,
        *,
        in_dim: int = 7,
        seq_len: int = 11,
        output_tokens: int = 10,
        d_model: int = 320,
        nhead: int = 8,
        encoder_layers: int = 6,
        decoder_layers: int = 2,
        ff_dim: int = 960,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.output_tokens = int(output_tokens)
        self.d_model = int(d_model)

        # Names match the historical 0930 model where possible.  This makes
        # optional transfer initialization explicit and easy to audit.
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=encoder_layers,
        )

        # Each output query starts from the corresponding actuation encoder
        # token.  It therefore contains command context before cross-attention.
        self.query_projection = nn.Linear(d_model, d_model)
        self.query_position = nn.Parameter(
            torch.zeros(1, output_tokens, d_model)
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=decoder_layers,
        )

        self.position_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )
        self.orientation_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.query_position, mean=0.0, std=0.02)
        if self.query_projection.weight.shape[0] == self.query_projection.weight.shape[1]:
            nn.init.eye_(self.query_projection.weight)
            nn.init.zeros_(self.query_projection.bias)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.in_proj(tokens)
        hidden = hidden + self.pos_embed[:, : tokens.shape[1]]
        return self.encoder(hidden)

    def make_initial_queries(self, memory: torch.Tensor) -> torch.Tensor:
        if memory.shape[1] < self.output_tokens + 1:
            raise ValueError(
                "encoder memory must contain one base token plus all output tokens"
            )
        source = memory[:, 1 : self.output_tokens + 1]
        return self.query_projection(source) + self.query_position

    def decode_queries(
        self,
        initial_queries: torch.Tensor,
        memory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Intentionally no tgt_mask: all disk queries attend bidirectionally.
        decoded = self.decoder(tgt=initial_queries, memory=memory)
        disks = self.position_head(decoded)
        orientation = self.orientation_head(decoded[:, -1])
        return disks, orientation, decoded

    def forward(self, tokens: torch.Tensor) -> EncoderDecoderOutput:
        memory = self.encode(tokens)
        initial_queries = self.make_initial_queries(memory)
        disks, orientation, decoded = self.decode_queries(initial_queries, memory)
        return EncoderDecoderOutput(
            disks=disks,
            orientation=orientation,
            memory=memory,
            initial_queries=initial_queries,
            decoded_queries=decoded,
        )

