"""A hybrid CNN+LSTM regressor for multivariate sequence forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseNNRegressor


class CNNLSTMRegressor(BaseNNRegressor):
    """CNN+LSTM model wrapper."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        conv_channels: list[int] | tuple[int, ...] = (64, 128),
        kernel_size: int = 3,
        groups: int = 1,
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 1,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            model_name="cnn_lstm"
        )
        conv_layers: list[nn.Module] = []
        in_channels = self.input_dim

        channel_values = list(conv_channels)
        for channel in channel_values:
            if in_channels % groups != 0 or channel % groups != 0:
                raise ValueError(
                    "`groups` must divide both input and output channels for every CNN-LSTM convolution layer, "
                    "but got in_channels={}, out_channels={}, groups={}.".format(
                        in_channels,
                        channel,
                        groups,
                    )
                )
            conv_layers.extend(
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

        self.conv_encoder = nn.Sequential(*conv_layers)
        effective_dropout = dropout if lstm_num_layers > 1 else 0.0
        self.sequence_encoder = nn.LSTM(
            input_size=in_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=effective_dropout,
            bidirectional=bidirectional,
        )
        direction_scale = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_size * direction_scale, self.output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Expect input tensors shaped as [batch_size, sequence_length, feature_dim],
        and output tensors shaped as [batch_size, output_dim]."""
        self.validate_inputs(inputs)
        features = inputs.transpose(1, 2)
        encoded = self.conv_encoder(features).transpose(1, 2)
        sequence_output, _ = self.sequence_encoder(encoded)
        last_state = sequence_output[:, -1, :]
        return self.head(last_state)
