"""Abstract base classes and shared utilities for classical sklearn-based forecasting models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class BaseClassicRegressor(BaseEstimator, RegressorMixin, ABC):
    """Base class for sklearn-compatible regressors used.

    Subclasses only need to implement :meth:`_build_estimator`. The base class
    handles common input validation, fitting, and prediction while exposing a
    standard sklearn estimator interface.

    Args:
        model_name: Human-readable identifier for the wrapped classical model.
            This is stored for debugging and error reporting only.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or self.__class__.__name__

    @staticmethod
    def _validate_features(X: Any) -> np.ndarray:
        """Validate one tabular feature matrix shaped as ``[n_samples, n_features]``."""
        features = np.asarray(X)
        if features.ndim != 2:
            raise ValueError(
                "Classical regressors expect a 2D feature matrix shaped as "
                f"[n_samples, n_features], but received shape {features.shape}."
            )
        return features

    @staticmethod
    def _validate_targets(y: Any) -> np.ndarray:
        """Validate one target array shaped as ``[n_samples]`` or ``[n_samples, n_targets]``."""
        targets = np.asarray(y)
        if targets.ndim not in (1, 2):
            raise ValueError(
                "Classical regressors expect targets shaped as [n_samples] or "
                f"[n_samples, n_targets], but received shape {targets.shape}."
            )
        return targets

    def fit(self, X: Any, y: Any) -> BaseClassicRegressor:
        """Fit the wrapped sklearn regressor on one tabular dataset.

        Args:
            X: Feature matrix shaped as ``[n_samples, n_features]``.
            y: Target array shaped as ``[n_samples]`` for single-output
                regression or ``[n_samples, n_targets]`` for multi-output
                regression.

        Returns:
            The fitted regressor instance itself.
        """
        features = self._validate_features(X)
        targets = self._validate_targets(y)
        self.estimator_ = self._build_estimator(targets)
        self.estimator_.fit(features, targets)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict one or more regression targets for a feature matrix.

        Args:
            X: Feature matrix shaped as ``[n_samples, n_features]``.

        Returns:
            A NumPy array containing one prediction per sample.
        """
        check_is_fitted(self, "estimator_")
        features = self._validate_features(X)
        return self.estimator_.predict(features)

    @abstractmethod
    def _build_estimator(self, y: np.ndarray) -> Any:
        """Construct the wrapped estimator for one validated target array."""
        raise NotImplementedError
