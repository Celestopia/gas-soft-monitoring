"""Linear-family regression models for multivariate sequence forecasting."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor

from .base import BaseClassicRegressor


class LinearRegressor(BaseClassicRegressor):
    """Ordinary least-squares linear regression model wrapper.

    Args:
        fit_intercept: Whether to learn an intercept term in addition to the
            feature coefficients.
        copy_X: Whether sklearn may copy the feature matrix before fitting.
        positive: Whether to constrain learned coefficients to be non-negative.
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        copy_X: bool = True,
        positive: bool = False,
    ) -> None:
        super().__init__(model_name="linear")
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.positive = positive

    def _build_estimator(self, y: np.ndarray):
        return LinearRegression(
            fit_intercept=self.fit_intercept,
            copy_X=self.copy_X,
            positive=self.positive,
        )


class RidgeRegressor(BaseClassicRegressor):
    """Ridge regression model wrapper with L2 regularization.

    Args:
        alpha: L2 regularization strength. Larger values shrink coefficients
            more aggressively.
        fit_intercept: Whether to learn an intercept term in addition to the
            feature coefficients.
        copy_X: Whether sklearn may copy the feature matrix before fitting.
        tol: Numerical stopping tolerance used by the solver.
        positive: Whether to constrain learned coefficients to be non-negative.
        random_state: Optional random seed used by sklearn solver paths that
            support randomness.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        copy_X: bool = True,
        tol: float = 1e-4,
        positive: bool = False,
        random_state: int | None = None,
    ) -> None:
        super().__init__(model_name="ridge")
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.tol = tol
        self.positive = positive
        self.random_state = random_state

    def _build_estimator(self, y: np.ndarray):
        return Ridge(
            alpha=self.alpha,
            fit_intercept=self.fit_intercept,
            copy_X=self.copy_X,
            tol=self.tol,
            positive=self.positive,
            random_state=self.random_state,
        )


class LassoRegressor(BaseClassicRegressor):
    """Lasso regression model wrapper with L1 regularization.

    Args:
        alpha: L1 regularization strength. Larger values shrink coefficients
            more aggressively and can drive them to zero.
        fit_intercept: Whether to learn an intercept term in addition to the
            feature coefficients.
        copy_X: Whether sklearn may copy the feature matrix before fitting.
        max_iter: Maximum number of coordinate-descent iterations.
        tol: Numerical stopping tolerance used by the solver.
        positive: Whether to constrain learned coefficients to be non-negative.
        random_state: Optional random seed used when randomized coordinate
            selection is enabled.
        selection: Coordinate-descent update order. ``"cyclic"`` updates
            coefficients in a fixed order, while ``"random"`` samples updates.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        copy_X: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-4,
        positive: bool = False,
        random_state: int | None = None,
        selection: str = "cyclic",
    ) -> None:
        super().__init__(model_name="lasso")
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.positive = positive
        self.random_state = random_state
        self.selection = selection

    def _build_estimator(self, y: np.ndarray):
        estimator = Lasso(
            alpha=self.alpha,
            fit_intercept=self.fit_intercept,
            copy_X=self.copy_X,
            max_iter=self.max_iter,
            tol=self.tol,
            positive=self.positive,
            random_state=self.random_state,
            selection=self.selection,
        )
        if y.ndim == 2 and y.shape[1] > 1:
            return MultiOutputRegressor(estimator)
        return estimator


class ElasticNetRegressor(BaseClassicRegressor):
    """Elastic-net regression wrapper with mixed L1/L2 regularization.

    Args:
        alpha: Overall regularization strength. Larger values shrink
            coefficients more aggressively.
        l1_ratio: Mix between L1 and L2 penalties. ``1.0`` behaves like lasso
            and ``0.0`` behaves like ridge.
        fit_intercept: Whether to learn an intercept term in addition to the
            feature coefficients.
        copy_X: Whether sklearn may copy the feature matrix before fitting.
        max_iter: Maximum number of coordinate-descent iterations.
        tol: Numerical stopping tolerance used by the solver.
        positive: Whether to constrain learned coefficients to be non-negative.
        random_state: Optional random seed used when randomized coordinate
            selection is enabled.
        selection: Coordinate-descent update order. ``"cyclic"`` updates
            coefficients in a fixed order, while ``"random"`` samples updates.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        fit_intercept: bool = True,
        copy_X: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-4,
        positive: bool = False,
        random_state: int | None = None,
        selection: str = "cyclic",
    ) -> None:
        super().__init__(model_name="elasticnet")
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.positive = positive
        self.random_state = random_state
        self.selection = selection

    def _build_estimator(self, y: np.ndarray):
        estimator = ElasticNet(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            fit_intercept=self.fit_intercept,
            copy_X=self.copy_X,
            max_iter=self.max_iter,
            tol=self.tol,
            positive=self.positive,
            random_state=self.random_state,
            selection=self.selection,
        )
        if y.ndim == 2 and y.shape[1] > 1:
            return MultiOutputRegressor(estimator)
        return estimator
