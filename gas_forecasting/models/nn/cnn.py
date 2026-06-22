"""An 1-dimensional CNN regressor for multivariate sequence forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseNNRegressor


class CNNRegressor(BaseNNRegressor):
    """Convolutional neural network model wrapper."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        channels: list[int] | tuple[int, ...] = (64, 128),
        kernel_size: int = 3,
        groups: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            model_name="cnn"
        )
        layers: list[nn.Module] = []
        in_channels = self.input_dim

        for channel in channels:
            if in_channels % groups != 0 or channel % groups != 0:
                raise ValueError(
                    "`groups` must divide both input and output channels for every CNN layer, "
                    "but got in_channels={}, out_channels={}, groups={}.".format(
                        in_channels,
                        channel,
                        groups,
                    )
                )
            layers.extend(
                [
                    nn.Conv1d(
                        in_channels,
                        channel,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                        groups=groups,
                    ),
                    nn.BatchNorm1d(channel),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_channels = channel

        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_channels, self.output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Expect input tensors shaped as [batch_size, sequence_length, feature_dim],
        and output tensors shaped as [batch_size, output_dim]."""
        self.validate_inputs(inputs)
        features = inputs.transpose(1, 2)
        encoded = self.encoder(features)
        return self.head(encoded)
