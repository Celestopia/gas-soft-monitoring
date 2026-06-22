"""Support vector regression models for multivariate sequence forecasting."""

from __future__ import annotations

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR

from .base import BaseClassicRegressor


class SVRRegressor(BaseClassicRegressor):
    """Support vector regression model wrapper.

    Args:
        kernel: Kernel function used to map the input space into a possibly
            higher-dimensional feature space. Common choices are ``"rbf"``,
            ``"linear"``, ``"poly"``, and ``"sigmoid"``.
        degree: Polynomial degree used only when ``kernel="poly"``.
        gamma: Kernel coefficient for ``"rbf"``, ``"poly"``, and ``"sigmoid"``.
            ``"scale"`` and ``"auto"`` delegate the value choice to sklearn.
        coef0: Independent term used by the polynomial and sigmoid kernels.
        tol: Numerical stopping tolerance for the optimization solver.
        C: Penalty strength for training errors. Larger values fit the training
            data more aggressively but can overfit noisy data.
        epsilon: Width of the epsilon-insensitive tube. Errors smaller than
            this margin are not penalized during training.
        shrinking: Whether to use the shrinking heuristic, which often speeds
            up optimization for large support vector problems.
        cache_size: Kernel cache size in megabytes.
        verbose: Whether libsvm should emit solver progress to stdout.
        max_iter: Hard limit on optimizer iterations. ``-1`` means no fixed
            iteration cap.
    """

    def __init__(
        self,
        kernel: str = "linear",
        degree: int = 3,
        gamma: str | float = "scale",
        coef0: float = 0.0,
        tol: float = 1e-3,
        C: float = 1.0,
        epsilon: float = 0.1,
        shrinking: bool = True,
        cache_size: float = 200.0,
        verbose: bool = False,
        max_iter: int = -1,
    ) -> None:
        super().__init__(model_name="svr")
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.tol = tol
        self.C = C
        self.epsilon = epsilon
        self.shrinking = shrinking
        self.cache_size = cache_size
        self.verbose = verbose
        self.max_iter = max_iter

    def _build_estimator(self, y: np.ndarray):
        estimator = SVR(
            kernel=self.kernel,
            degree=self.degree,
            gamma=self.gamma,
            coef0=self.coef0,
            tol=self.tol,
            C=self.C,
            epsilon=self.epsilon,
            shrinking=self.shrinking,
            cache_size=self.cache_size,
            verbose=self.verbose,
            max_iter=self.max_iter,
        )
        if y.ndim == 2 and y.shape[1] > 1:
            return MultiOutputRegressor(estimator)
        return estimator
