"""Random-forest regression models for multivariate sequence forecasting."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .base import BaseClassicRegressor


class RandomForestRegressorModel(BaseClassicRegressor):
    """Random forest regression model wrapper.

    Args:
        n_estimators: Number of decision trees in the ensemble.
        criterion: Split-quality metric used by each tree, such as
            ``"squared_error"`` or ``"absolute_error"``.
        max_depth: Maximum depth of each decision tree. ``None`` allows fully
            expanded trees until other stopping criteria apply.
        min_samples_split: Minimum number of samples required to split an
            internal node.
        min_samples_leaf: Minimum number of samples required in one leaf node.
        min_weight_fraction_leaf: Minimum weighted fraction of the training set
            required in one leaf node.
        max_features: Number of features considered when searching for the best
            split. It may be an integer count, a float fraction, or one of
            sklearn's string shortcuts such as ``"sqrt"``.
        max_leaf_nodes: Optional cap on the total number of leaf nodes per
            tree. ``None`` means unrestricted.
        min_impurity_decrease: Minimum impurity reduction required before a
            split is accepted.
        bootstrap: Whether each tree should be trained on a bootstrap sample of
            the original dataset.
        oob_score: Whether to compute out-of-bag estimates when bootstrapping
            is enabled.
        n_jobs: Number of worker processes used by sklearn. ``None`` uses the
            library default, while ``-1`` uses all available cores.
        random_state: Optional seed for deterministic tree sampling and split
            selection.
        verbose: Verbosity level passed through to sklearn.
        warm_start: Whether repeated calls to ``fit`` should extend the
            existing forest instead of rebuilding it from scratch.
        ccp_alpha: Complexity-pruning parameter applied to each tree.
        max_samples: Number or fraction of samples drawn for each bootstrap
            replicate. It is ignored when ``bootstrap=False``.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | str | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        n_jobs: int | None = None,
        random_state: int | None = None,
        verbose: int = 0,
        warm_start: bool = False,
        ccp_alpha: float = 0.0,
        max_samples: int | float | None = None,
    ) -> None:
        super().__init__(model_name="random_forest")
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.warm_start = warm_start
        self.ccp_alpha = ccp_alpha
        self.max_samples = max_samples

    def _build_estimator(self, y: np.ndarray):
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_weight_fraction_leaf=self.min_weight_fraction_leaf,
            max_features=self.max_features,
            max_leaf_nodes=self.max_leaf_nodes,
            min_impurity_decrease=self.min_impurity_decrease,
            bootstrap=self.bootstrap,
            oob_score=self.oob_score,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbose=self.verbose,
            warm_start=self.warm_start,
            ccp_alpha=self.ccp_alpha,
            max_samples=self.max_samples,
        )
