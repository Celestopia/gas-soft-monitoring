"""XGBoost-compatible regression models for multivariate sequence forecasting."""

from __future__ import annotations

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from .base import BaseClassicRegressor


class XGBoostRegressor(BaseClassicRegressor):
    """XGBoost regression model wrapper.

    Args:
        n_estimators: Number of boosting rounds, which is the number of trees
            added sequentially to the ensemble.
        max_depth: Maximum depth of each individual regression tree.
        learning_rate: Shrinkage factor applied after each boosting step.
            Smaller values usually require more trees but can improve
            generalization.
        subsample: Fraction of training rows sampled for each boosting round.
        colsample_bytree: Fraction of features sampled for each tree.
        min_child_weight: Minimum sum of Hessian weights required in one child
            node before a split is allowed.
        gamma: Minimum loss reduction required before a split is accepted.
        reg_alpha: L1 penalty strength applied to leaf weights.
        reg_lambda: L2 penalty strength applied to leaf weights.
        objective: XGBoost regression objective. ``"reg:squarederror"`` is the
            standard squared-loss choice for continuous targets.
        n_jobs: Number of worker threads used by XGBoost. ``None`` uses the
            library default, while ``-1`` requests all available cores.
        random_state: Optional random seed for reproducible boosting.
        tree_method: Optional tree-construction backend such as ``"hist"`` or
            ``"approx"``. ``None`` lets XGBoost choose automatically.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        min_child_weight: float = 1.0,
        gamma: float = 0.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        objective: str = "reg:squarederror",
        n_jobs: int | None = None,
        random_state: int | None = None,
        tree_method: str | None = None,
    ) -> None:
        super().__init__(model_name="xgboost")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.tree_method = tree_method

    def _build_estimator(self, y: np.ndarray):
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "xgboost is required to use the 'xgboost' model. "
                "Install it with `pip install xgboost` first."
            ) from exc

        estimator = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            gamma=self.gamma,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            objective=self.objective,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            tree_method=self.tree_method,
        )
        if y.ndim == 2 and y.shape[1] > 1:
            return MultiOutputRegressor(estimator)
        return estimator
