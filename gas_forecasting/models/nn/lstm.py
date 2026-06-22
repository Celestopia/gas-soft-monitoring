"""An LSTM regressor for multivariate sequence forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseNNRegressor


class LSTMRegressor(BaseNNRegressor):
    """Long short-term memory model wrapper."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            model_name="lstm"
        )
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
            bidirectional=bidirectional,
        )
        direction_scale = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * direction_scale, self.output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Expect input tensors shaped as [batch_size, sequence_length, feature_dim],
        and output tensors shaped as [batch_size, output_dim]."""
        self.validate_inputs(inputs)
        encoded, _ = self.encoder(inputs)
        last_state = encoded[:, -1, :]
        return self.head(last_state)
