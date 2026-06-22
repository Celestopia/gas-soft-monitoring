"""Loss functions for point prediction, quantile regression, and weighted training."""

from typing import Any

import torch
import torch.nn as nn


class L1Loss(nn.Module):
    """Compute the mean absolute error."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "none"}:
            raise ValueError("`reduction` must be either 'mean' or 'none', but got {!r}.".format(reduction))
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the L1 loss between predictions and targets."""
        loss = torch.abs(predictions - targets)
        if self.reduction == "none":
            return loss
        return loss.mean()


class L2Loss(nn.Module):
    """Compute the mean squared error."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "none"}:
            raise ValueError("`reduction` must be either 'mean' or 'none', but got {!r}.".format(reduction))
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the L2 loss between predictions and targets."""
        loss = (predictions - targets) ** 2
        if self.reduction == "none":
            return loss
        return loss.mean()


def build_loss(loss_name: str, reduction: str = "mean") -> nn.Module:
    """Build one minimal point-prediction loss from its canonical name."""
    if not isinstance(loss_name, str):
        raise TypeError("`loss_name` must be a string, but got {!r}.".format(type(loss_name)))
    if loss_name in {"l1", "mae"}:
        return L1Loss(reduction=reduction)
    if loss_name in {"l2", "mse"}:
        return L2Loss(reduction=reduction)
    raise ValueError(
        "Unsupported loss function: {}. Supported losses are ['l1', 'l2', 'mae', 'mse'].".format(loss_name)
    )


class QuantilePinballLoss(nn.Module):
    """Elementwise quantile loss for multi-target quantile regression."""

    def __init__(self, quantiles: list[float]) -> None:
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the unreduced pinball loss with shape [batch, targets, quantiles]."""
        if predictions.ndim != 3:
            raise ValueError("Quantile predictions must have shape [batch, targets, quantiles].")

        target_view = targets.unsqueeze(-1)
        errors = target_view - predictions
        quantiles = self.quantiles.to(device=predictions.device, dtype=predictions.dtype).view(1, 1, -1)
        return torch.maximum(quantiles * errors, (quantiles - 1.0) * errors)


class IntervalWeightedLoss(nn.Module):
    """Apply configured target-interval weights to an elementwise loss.

    Thresholds in ``target_specs`` are defined on the original target scale and
    are converted to the standardized training scale with ``target_means`` and
    ``target_stds``. During ``forward``, each target value selects the matching
    interval weight for its target column, multiplies the unreduced base loss by
    that weight, and returns the mean weighted loss.

    Args:
        base_loss: Loss module that returns an unreduced tensor, typically with
            shape ``[batch, targets]``.
        target_columns: Ordered target names aligned with the model output
            columns.
        target_specs: Interval definitions with ``target``, ``intervals``,
            optional ``lower``/``upper`` bounds, and required ``weight`` values.
        target_means: Original-scale target means used during standardization.
        target_stds: Original-scale target standard deviations used during
            standardization.
    """

    def __init__(
        self,
        base_loss: nn.Module,
        target_columns: list[str],
        target_specs: list[dict[str, Any]],
        target_means: dict[str, float],
        target_stds: dict[str, float],
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.target_columns = list(target_columns)
        self.target_means = dict(target_means)
        self.target_stds = dict(target_stds)
        self.interval_specs = self._build_interval_specs(target_specs)

    def _scale_threshold(self, target_name: str, value: float | None) -> float | None:
        """Map thresholds from the original target scale to the scaled training space."""
        if value is None:
            return None
        return (float(value) - float(self.target_means[target_name])) / float(self.target_stds[target_name])

    def _build_interval_specs(self, target_specs: list[dict[str, Any]]) -> dict[int, list[dict[str, float | None]]]:
        """Resolve configured target interval definitions to output indexes."""
        by_target_index: dict[int, list[dict[str, float | None]]] = {}
        for target_spec in target_specs:
            target_name = str(target_spec["target"])
            if target_name not in self.target_columns:
                raise ValueError(
                    "Interval-weighted target {!r} is not in outputs: {}.".format(target_name, self.target_columns)
                )

            target_index = self.target_columns.index(target_name)
            intervals = []
            for interval in target_spec.get("intervals", []):
                intervals.append(
                    {
                        "lower": self._scale_threshold(target_name, interval.get("lower")),
                        "upper": self._scale_threshold(target_name, interval.get("upper")),
                        "weight": float(interval["weight"]),
                    }
                )
            by_target_index[target_index] = intervals

        return by_target_index

    def build_weights(self, targets: torch.Tensor) -> torch.Tensor:
        """Build a [batch, targets] weight matrix from the scaled targets."""
        weights = torch.ones_like(targets)
        for target_index, intervals in self.interval_specs.items():
            target_values = targets[:, target_index]
            column_weights = torch.ones_like(target_values)
            for interval in intervals:
                lower = interval["lower"]
                upper = interval["upper"]
                mask = torch.ones_like(target_values, dtype=torch.bool)
                if lower is not None:
                    mask = mask & (target_values >= lower)
                if upper is not None:
                    mask = mask & (target_values < upper)
                column_weights = torch.where(mask, torch.full_like(column_weights, interval["weight"]), column_weights)

            weights[:, target_index] = column_weights
        return weights

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Apply interval-based weights before reducing the objective."""
        elementwise_loss = self.base_loss(predictions, targets)
        weights = self.build_weights(targets)
        while weights.ndim < elementwise_loss.ndim:
            weights = weights.unsqueeze(-1)
        return (elementwise_loss * weights).mean()


class GaussianWeightedLoss(nn.Module):
    """Apply Gaussian-kernel target weights to an elementwise loss.

    Thresholds and bandwidths in ``target_specs`` are defined on the original
    target scale and are converted to the standardized training scale with
    ``target_means`` and ``target_stds``. During ``forward``, each configured
    target column receives weights computed as
    ``exp(-((target - threshold) / bandwidth) ** 2)``, then the weighted
    unreduced base loss is averaged.

    Args:
        base_loss: Loss module that returns an unreduced tensor, typically with
            shape ``[batch, targets]``.
        target_columns: Ordered target names aligned with the model output
            columns.
        target_specs: Gaussian weighting definitions with ``target``,
            ``threshold``, and ``bandwidth`` values.
        target_means: Original-scale target means used during standardization.
        target_stds: Original-scale target standard deviations used during
            standardization.
    """

    def __init__(
        self,
        base_loss: nn.Module,
        target_columns: list[str],
        target_specs: list[dict[str, Any]],
        target_means: dict[str, float],
        target_stds: dict[str, float],
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.target_columns = list(target_columns)
        self.target_means = dict(target_means)
        self.target_stds = dict(target_stds)
        self.gaussian_specs = self._build_gaussian_specs(target_specs)

    def _scale_threshold(self, target_name: str, value: float) -> float:
        """Map a threshold from the original target scale to the scaled training space."""
        return (float(value) - float(self.target_means[target_name])) / float(self.target_stds[target_name])

    def _scale_bandwidth(self, target_name: str, value: float) -> float:
        """Map a bandwidth from the original target scale to the scaled training space."""
        scaled_bandwidth = float(value) / float(self.target_stds[target_name])
        if scaled_bandwidth <= 0.0:
            raise ValueError("Gaussian-weighted loss requires a positive bandwidth after scaling.")
        return scaled_bandwidth

    def _build_gaussian_specs(self, target_specs: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
        """Resolve configured Gaussian-weighted target definitions to output indexes."""
        by_target_index: dict[int, dict[str, float]] = {}
        for target_spec in target_specs:
            target_name = str(target_spec["target"])
            if target_name not in self.target_columns:
                raise ValueError(
                    "Gaussian-weighted target {!r} is not in outputs: {}.".format(target_name, self.target_columns)
                )

            target_index = self.target_columns.index(target_name)
            by_target_index[target_index] = {
                "threshold": self._scale_threshold(target_name, float(target_spec["threshold"])),
                "bandwidth": self._scale_bandwidth(target_name, float(target_spec["bandwidth"])),
            }
        return by_target_index

    def build_weights(self, targets: torch.Tensor) -> torch.Tensor:
        """Build a [batch, targets] weight matrix from the scaled targets."""
        weights = torch.ones_like(targets)
        for target_index, spec in self.gaussian_specs.items():
            target_values = targets[:, target_index]
            normalized_distance = (target_values - spec["threshold"]) / spec["bandwidth"]
            log_weights = -(normalized_distance**2)
            log_weights = torch.clamp(log_weights, min=-50.0, max=0.0)
            weights[:, target_index] = torch.exp(log_weights)
        return weights

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Apply squared-Gaussian-kernel target weights before reducing the objective."""
        elementwise_loss = self.base_loss(predictions, targets)
        weights = self.build_weights(targets)
        while weights.ndim < elementwise_loss.ndim:
            weights = weights.unsqueeze(-1)
        return (elementwise_loss * weights).mean()
