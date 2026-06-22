"""Model wrappers for special model architectures."""

from __future__ import annotations

import torch
import torch.nn as nn


def _enable_dropout_only(module: nn.Module) -> None:
    """Switch dropout layers to training mode while leaving other layers untouched."""
    if isinstance(module, nn.Dropout):
        module.train()


class MCDropoutRegressor(nn.Module):
    """Approximate Bayesian inference model through MC-Dropout sampling."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the point prediction produced by the wrapped model."""
        return self.base_model(inputs)

    def predictive_mean_and_std(
        self,
        inputs: torch.Tensor,
        n_samples: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run repeated stochastic forward passes to estimate predictive uncertainty."""
        original_training_state = self.base_model.training
        self.base_model.eval()
        self.base_model.apply(_enable_dropout_only)

        samples = []
        with torch.no_grad():
            for _ in range(n_samples):
                samples.append(self.base_model(inputs).unsqueeze(0))

        stacked_samples = torch.cat(samples, dim=0)
        mean = stacked_samples.mean(dim=0)
        std = stacked_samples.std(dim=0)

        if original_training_state:
            self.base_model.train()
        else:
            self.base_model.eval()
        return mean, std


class QuantileRegressor(nn.Module):
    """Quantile regression model wrapper."""

    def __init__(self, base_model: nn.Module, output_dim: int, quantiles: list[float]) -> None:
        super().__init__()
        self.base_model = base_model
        self.output_dim = int(output_dim)
        self.quantiles = list(quantiles)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return predictions shaped as [batch, targets, quantiles]."""
        outputs = self.base_model(inputs)
        return outputs.view(outputs.shape[0], self.output_dim, len(self.quantiles))
