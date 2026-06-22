"""Abstract base classes and shared utilities for neural network forecasting models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseNNRegressor(nn.Module, ABC):
    """Base class for neural-network regressors used in gas forecasting.

    Subclasses only need to implement :meth:`forward`. The base class stores
    common input/output dimensions and handles validation for the shared
    ``[batch, sequence_length, feature_dim]`` input layout.

    Args:
        input_dim: Number of input features at each time step.
        output_dim: Number of target values predicted for each sample.
        seq_length: Optional required input sequence length. When provided,
            inputs are validated against this exact length.
        model_name: Human-readable identifier for the neural-network model.
            This is stored for debugging and error reporting only.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        seq_length: int | None = None,
        *,
        model_name: str | None = None,
    ) -> None:
        super().__init__()
        self._validate_positive_int(input_dim, "input_dim")
        self.input_dim = input_dim

        self._validate_positive_int(output_dim, "output_dim")
        self.output_dim = output_dim

        if seq_length is None:
            self.seq_length = seq_length
        else:
            self._validate_positive_int(seq_length, "seq_length")
            self.seq_length = seq_length
    
        self.model_name = model_name or self.__class__.__name__

    @staticmethod
    def _validate_positive_int(value: Any, field_name: str) -> None:
        """Return one validated positive integer hyperparameter."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field_name} must be an integer, but got {type(value).__name__}.")
        if value <= 0:
            raise ValueError(f"{field_name} must be a positive integer, but got {value}.")

    def validate_inputs(self, inputs: Any) -> None:
        """Validate the common `[batch, sequence_length, feature_dim]` input layout."""
        if not isinstance(inputs, torch.Tensor):
            raise TypeError(
                f"{self.model_name} expects inputs to be a torch.Tensor, "
                f"but received {type(inputs).__name__}."
            )
        if inputs.ndim != 3:
            raise ValueError(
                f"{self.model_name} expects a 3D tensor shaped as "
                f"[batch, sequence_length, feature_dim], but received shape {tuple(inputs.shape)}."
            )
        if inputs.shape[-1] != self.input_dim:
            raise ValueError(
                f"{self.model_name} expects feature_dim={self.input_dim}, "
                f"but received {inputs.shape[-1]}."
            )
        if self.seq_length is not None and inputs.shape[1] != self.seq_length:
            raise ValueError(
                f"{self.model_name} expects sequence_length={self.seq_length}, "
                f"but received {inputs.shape[1]}."
            )

    @abstractmethod
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
