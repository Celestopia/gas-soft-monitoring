"""An 1-dimensional temporal CNN regressor for multivariate sequence forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseNNRegressor


class Chomp1d(nn.Module):
    """Helper module to remove the trailing padding to preserve causality."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Trim the trailing padded positions."""
        if self.chomp_size == 0:
            return inputs
        return inputs[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """A residual causal convolution block used inside the TCN."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if not isinstance(groups, int) or groups <= 0:
            raise ValueError("`groups` must be a positive integer.")
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError(
                "`groups` must divide both input and output channels for every TCN block, "
                "but got in_channels={}, out_channels={}, groups={}.".format(
                    in_channels,
                    out_channels,
                    groups,
                )
            )
        padding = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, groups=groups)
            if in_channels != out_channels
            else None
        )
        self.activation = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the residual temporal block."""
        residual = inputs if self.residual is None else self.residual(inputs)
        return self.activation(self.net(inputs) + residual)


class TCNRegressor(BaseNNRegressor):
    """Temporal convolutional network model wrapper with residual dilated convolution blocks."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        channels: list[int] | tuple[int, ...] = (64, 64, 128),
        kernel_size: int = 3,
        groups: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            model_name="tcn"
        )
        blocks: list[nn.Module] = []
        in_channels = self.input_dim
        for level, out_channels in enumerate(channels):
            blocks.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=2**level,
                    dropout=dropout,
                    groups=groups,
                )
            )
            in_channels = out_channels

        self.network = nn.Sequential(*blocks)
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
        encoded = self.network(features)
        return self.head(encoded)
