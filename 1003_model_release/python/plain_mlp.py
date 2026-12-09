#!/usr/bin/env python3
"""Plain fully connected MLP baseline for forward shape prediction.

The model consumes the same normalized [batch, 11, 7] tensor as the 1003
Transformer, flattens it to 77 features, and applies four independent dense
hidden layers.  It intentionally contains no token-wise projection,
normalization layer, learned position embedding, attention, convolution, or
residual connection.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn


class PlainMLPOutput(NamedTuple):
    disks: torch.Tensor
    orientation: torch.Tensor


class PlainMLP(nn.Module):
    def __init__(
        self,
        *,
        input_tokens: int = 11,
        input_features: int = 7,
        hidden_width: int = 858,
        hidden_layers: int = 4,
        output_tokens: int = 10,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if hidden_layers != 4:
            raise ValueError("plain_mlp baseline is defined with four hidden layers")
        self.input_tokens = int(input_tokens)
        self.input_features = int(input_features)
        self.hidden_width = int(hidden_width)
        self.hidden_layers = int(hidden_layers)
        self.output_tokens = int(output_tokens)

        input_dim = self.input_tokens * self.input_features
        layers: list[nn.Module] = []
        for layer_index in range(self.hidden_layers):
            layer_input = input_dim if layer_index == 0 else self.hidden_width
            layers.extend(
                [
                    nn.Linear(layer_input, self.hidden_width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
        self.hidden = nn.Sequential(*layers)
        self.position_head = nn.Linear(self.hidden_width, self.output_tokens * 3)
        self.orientation_head = nn.Linear(self.hidden_width, 3)

    def forward(self, tokens: torch.Tensor) -> PlainMLPOutput:
        if tokens.ndim != 3 or tokens.shape[1:] != (
            self.input_tokens,
            self.input_features,
        ):
            raise ValueError(
                "plain_mlp expected input shape "
                f"[batch,{self.input_tokens},{self.input_features}], "
                f"got {tuple(tokens.shape)}"
            )
        hidden = self.hidden(tokens.flatten(start_dim=1))
        disks = self.position_head(hidden).view(-1, self.output_tokens, 3)
        orientation = self.orientation_head(hidden)
        return PlainMLPOutput(disks=disks, orientation=orientation)


def parameter_count_for_width(width: int) -> int:
    """Exact trainable parameter count for the fixed four-layer baseline."""
    model = PlainMLP(hidden_width=int(width))
    return sum(parameter.numel() for parameter in model.parameters())


def closest_width(target_parameters: int) -> tuple[int, int]:
    if target_parameters <= 0:
        raise ValueError("target_parameters must be positive")
    # The count is monotonic in width.  Binary search first, then compare the
    # neighbouring integer widths using actual instantiated PyTorch modules.
    low, high = 1, 1
    while parameter_count_for_width(high) < target_parameters:
        high *= 2
    while low < high:
        middle = (low + high) // 2
        if parameter_count_for_width(middle) < target_parameters:
            low = middle + 1
        else:
            high = middle
    candidates = {max(1, low - 1), low, low + 1}
    width = min(
        candidates,
        key=lambda candidate: abs(
            parameter_count_for_width(candidate) - target_parameters
        ),
    )
    return width, parameter_count_for_width(width)
