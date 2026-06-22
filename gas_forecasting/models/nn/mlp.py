"""An MLP regressor for multivariate sequence forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseNNRegressor


class MLPRegressor(BaseNNRegressor):
    """Multi-layer perceptron model wrapper."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        seq_length: int,
        hidden_dims: list[int] | tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            seq_length=seq_length,
            model_name="mlp"
        )
        flattened_dim = self.input_dim * self.seq_length
        layers: list[nn.Module] = [nn.Flatten()]
        in_dim = flattened_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, self.output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Expect input tensors shaped as [batch_size, sequence_length, feature_dim],
        and output tensors shaped as [batch_size, output_dim]."""
        self.validate_inputs(inputs)
        return self.network(inputs)
