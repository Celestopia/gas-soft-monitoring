"""Model factory for sequence regressors."""

from __future__ import annotations

from typing import Any

from .nn.mlp import MLPRegressor
from .nn.cnn import CNNRegressor
from .nn.lstm import LSTMRegressor
from .nn.tcn import TCNRegressor
from .nn.cnn_lstm import CNNLSTMRegressor
from .classical.linear import ElasticNetRegressor, LassoRegressor, LinearRegressor, RidgeRegressor
from .classical.svr import SVRRegressor
from .classical.random_forest import RandomForestRegressorModel
from .classical.xgboost_model import XGBoostRegressor

TORCH_MODEL_NAMES = {"cnn", "lstm", "tcn", "cnn_lstm", "mlp"}
CLASSICAL_MODEL_NAMES = {"linear", "ridge", "lasso", "elasticnet", "svr", "random_forest", "xgboost"}
SUPPORTED_MODEL_NAMES = TORCH_MODEL_NAMES | CLASSICAL_MODEL_NAMES


def get_model_backend(name: str) -> str:
    """Return the backend family used by one exact model identifier.

    Args:
        name: The configured model name. The value must exactly match one of
            the canonical names declared in ``SUPPORTED_MODEL_NAMES``.

    Returns:
        ``"torch"`` for neural-network models and ``"sklearn"`` for
        classical estimators.

    Raises:
        ValueError: If ``name`` is not one of the supported canonical model
            identifiers.
    """
    model_name = str(name)
    if model_name in TORCH_MODEL_NAMES:
        return "torch"
    if model_name in CLASSICAL_MODEL_NAMES:
        return "sklearn"
    raise ValueError(
        "Unsupported model name: "
        "{!r}. Expected one of: [{}].".format(name, ", ".join(sorted(SUPPORTED_MODEL_NAMES)))
    )


def build_model(name: str, input_dim: int, output_dim: int, params: dict[str, Any], seq_length: int | None = None):
    """Build one supported model from the configured model name.

    Args:
        name: The canonical model identifier from the configuration, such as
            ``mlp``, ``cnn``, or ``ridge``.
        input_dim: Number of input features per time step.
        output_dim: Number of target variables predicted by the model.
        params: Model-specific hyperparameters.
        seq_length: Sequence length of each input sample. This is required by models
            that flatten the full time window, such as ``mlp``.

    Returns:
        An instantiated neural-network module or scikit-learn model that
        matches the requested model name.
    """
    model_name = str(name)
    model_params = dict(params)

    if model_name == "cnn":
        return CNNRegressor(input_dim=input_dim, output_dim=output_dim, **model_params)
    if model_name == "lstm":
        return LSTMRegressor(input_dim=input_dim, output_dim=output_dim, **model_params)
    if model_name == "tcn":
        return TCNRegressor(input_dim=input_dim, output_dim=output_dim, **model_params)
    if model_name == "cnn_lstm":
        return CNNLSTMRegressor(input_dim=input_dim, output_dim=output_dim, **model_params)
    if model_name == "mlp":
        effective_seq_length = seq_length if seq_length is not None else model_params.pop("seq_length", None)
        if effective_seq_length is None:
            raise ValueError("MLPRegressor requires `seq_length` so the sequence can be flattened.")
        return MLPRegressor(input_dim=input_dim, output_dim=output_dim, seq_length=int(effective_seq_length), **model_params)
    if model_name == "linear":
        return LinearRegressor(**model_params)
    if model_name == "ridge":
        return RidgeRegressor(**model_params)
    if model_name == "lasso":
        return LassoRegressor(**model_params)
    if model_name == "elasticnet":
        return ElasticNetRegressor(**model_params)
    if model_name == "svr":
        return SVRRegressor(**model_params)
    if model_name == "random_forest":
        return RandomForestRegressorModel(**model_params)
    if model_name == "xgboost":
        return XGBoostRegressor(**model_params)
    raise ValueError("Unsupported model name: {!r}. Expected one of: [{}].".format(name, ", ".join(sorted(SUPPORTED_MODEL_NAMES))))
