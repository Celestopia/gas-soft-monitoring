"""Regression evaluation data containers and evaluators.

This module owns the regression-side evaluation contract: segment-level
prediction result containers, prediction collection for torch and sklearn
models, and split-level metric summarization.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..core.dataset import SlicedSequenceDataset, inverse_standardize_values


def _select_quantile_index(quantiles: list[float], target_quantile: float) -> int:
    """Locate one configured quantile index with a small tolerance.

    Args:
        quantiles: Configured quantile levels in model-output order.
        target_quantile: Quantile value to locate.

    Returns:
        The index of ``target_quantile`` in ``quantiles``.

    Raises:
        ValueError: If the requested quantile is not configured.
    """
    for index, quantile in enumerate(quantiles):
        if abs(float(quantile) - float(target_quantile)) < 1e-8:
            return index
    raise ValueError(
        "Quantile {} was not found in configured quantiles {}.".format(target_quantile, quantiles)
    )


def _reshape_to_2d(values: np.ndarray, target_dim: int) -> np.ndarray:
    """Reshape one target-valued array to ``[n_observations, n_targets]``."""
    array = np.asarray(values, dtype=np.float32)
    if array.shape[-1] != target_dim:
        raise ValueError(
            "The last axis must match the number of target variables. "
            "Expected {}, but got shape {}.".format(target_dim, array.shape)
        )
    return array.reshape(-1, target_dim)


def _format_quantile_key(value: float) -> str:
    """Render one compact quantile label for metric or column names.

    The returned value avoids periods so it can be safely embedded in CSV
    column names and metric keys.
    """
    return "{:.3f}".format(float(value)).rstrip("0").rstrip(".").replace(".", "_")


def _format_interval_key(lower_value: float, upper_value: float) -> str:
    """Render one compact interval label for metric keys, such as ``"interval_0_05_0_95"``."""
    return "interval_{}_{}".format(_format_quantile_key(lower_value), _format_quantile_key(upper_value))


def _flatten_window_inputs(inputs: torch.Tensor, pool_size: int) -> np.ndarray:
    """Pool and flatten one batch of sequence windows for sklearn regressors.

    Args:
        inputs: Tensor shaped ``[n_samples, input_len, n_input_vars]``.
        pool_size: Number of consecutive time steps averaged before
            flattening. ``1`` disables pooling.

    Returns:
        A NumPy feature matrix shaped
        ``[n_samples, pooled_input_len * n_input_vars]``.
    """
    input_array = inputs.detach().cpu().numpy().astype(np.float32, copy=False)
    if pool_size != 1:
        sample_count, input_len, input_count = input_array.shape
        pooled_len = input_len // pool_size
        input_array = input_array.reshape(sample_count, pooled_len, pool_size, input_count).mean(axis=2)
    return input_array.reshape(input_array.shape[0], -1)


@dataclass
class RegressorPredictionResult:
    """Container for original-scale regressor prediction outputs and metadata.

    Each instance corresponds to one continuous-time segment. The arrays are
    already inverse-standardized to the original physical scale, and prediction
    rows that cannot be evaluated because of insufficient input history are
    represented with ``NaN`` values.

    Args:
        target_var_names: Ordered target-variable names aligned with the
            target variable axis.
        time: Full timestamp array of one continuous segment, shaped
            ``(n_timestamps,)``.
        true: Ground-truth values on the original physical scale, shaped
            ``(n_timestamps, n_targets)``.
        pred: Point predictions on the original physical scale, shaped
            ``(n_timestamps, n_targets)``.
        std: Predictive standard deviation on the original physical scale,
            shaped ``(n_timestamps, n_targets)``. Provided only for
            uncertainty-style predictions.
        quantiles: Configured quantile levels aligned with the last axis of
            ``quantile_predictions``. Provided only for quantile predictions.
        quantile_predictions: Quantile predictions on the original scale,
            shaped ``(n_timestamps, n_targets, n_quantiles)``.
    """

    target_var_names: list[str]
    time: np.ndarray
    true: np.ndarray
    pred: np.ndarray
    std: np.ndarray | None = None
    quantiles: list[float] | None = None
    quantile_predictions: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate container fields immediately after dataclass construction."""
        self._validate()

    def _validate(self) -> None:
        """Validate array ranks, shapes, target names, and quantile metadata."""
        if not isinstance(self.target_var_names, list) or not self.target_var_names:
            raise ValueError("`target_var_names` must be a non-empty list of strings.")
        for target_var_name in self.target_var_names:
            if not isinstance(target_var_name, str) or not target_var_name.strip():
                raise ValueError("Every value in `target_var_names` must be a non-empty string.")

        if not isinstance(self.time, np.ndarray):
            raise ValueError("`time` must be a NumPy array.")
        if self.time.ndim != 1:
            raise ValueError("`time` must be a 1D NumPy array, but got ndim={}.".format(self.time.ndim))

        if not isinstance(self.true, np.ndarray):
            raise ValueError("`true` must be a NumPy array.")
        if self.true.ndim != 2:
            raise ValueError("`true` must be a 2D NumPy array, but got ndim={}.".format(self.true.ndim))

        if not isinstance(self.pred, np.ndarray):
            raise ValueError("`pred` must be a NumPy array.")
        if self.pred.ndim != 2:
            raise ValueError("`pred` must be a 2D NumPy array, but got ndim={}.".format(self.pred.ndim))
        if self.pred.shape != self.true.shape:
            raise ValueError(
                "The shape of `pred` ({}) does not match the shape of `true` ({}).".format(
                    self.pred.shape,
                    self.true.shape,
                )
            )

        if self.time.shape[0] != self.true.shape[0]:
            raise ValueError(
                "The shape of `time` ({}) does not match the shape of `true` ({}).".format(
                    self.time.shape,
                    (self.true.shape[0],),
                )
            )
        if len(self.target_var_names) != self.true.shape[1]:
            raise ValueError(
                "The shape of `target_var_names` ({}) does not match the shape of `true` ({}).".format(
                    (len(self.target_var_names),),
                    (self.true.shape[1],),
                )
            )

        if self.std is not None:
            if not isinstance(self.std, np.ndarray):
                raise ValueError("`std` must be a NumPy array when provided.")
            if self.std.ndim != 2:
                raise ValueError("`std` must be a 2D NumPy array, but got ndim={}.".format(self.std.ndim))
            if self.std.shape != self.true.shape:
                raise ValueError(
                    "The shape of `std` ({}) does not match the shape of `true` ({}).".format(
                        self.std.shape,
                        self.true.shape,
                    )
                )

        has_quantiles = self.quantiles is not None
        has_quantile_predictions = self.quantile_predictions is not None
        if has_quantiles != has_quantile_predictions:
            raise ValueError("`quantiles` and `quantile_predictions` must either both be provided or both be omitted.")
        if has_quantiles:
            if not isinstance(self.quantiles, list) or not self.quantiles:
                raise ValueError("`quantiles` must be a non-empty list when `quantile_predictions` is provided.")
            for quantile in self.quantiles:
                if not isinstance(quantile, (int, float)):
                    raise ValueError("Every value in `quantiles` must be numeric.")
            if not isinstance(self.quantile_predictions, np.ndarray):
                raise ValueError("`quantile_predictions` must be a NumPy array when provided.")
            if self.quantile_predictions.ndim != 3:
                raise ValueError(
                    "`quantile_predictions` must be a 3D NumPy array, but got ndim={}.".format(
                        self.quantile_predictions.ndim,
                    )
                )
            if self.quantile_predictions.shape[:2] != self.true.shape:
                raise ValueError(
                    "The shape of `quantile_predictions` ({}) does not match the shape of `true` ({}).".format(
                        self.quantile_predictions.shape[:2],
                        self.true.shape,
                    )
                )
            if self.quantile_predictions.shape[2] != len(self.quantiles):
                raise ValueError(
                    "The shape of `quantile_predictions` ({}) does not match the shape of `quantiles` ({}).".format(
                        (self.quantile_predictions.shape[2],),
                        (len(self.quantiles),),
                    )
                )

            sorted_q = sorted(float(quantile) for quantile in self.quantiles)
            if len(sorted_q) % 2 == 0:
                raise ValueError(
                    "`quantiles` must contain an odd number of values "
                    "so that q=0.5 can be placed at the center for symmetric band visualization. "
                    "Got {} quantiles: {}.".format(len(sorted_q), sorted_q)
                )
            if abs(sorted_q[len(sorted_q) // 2] - 0.5) > 1e-8:
                raise ValueError(
                    "`quantiles` must contain q=0.5 (the median) "
                    "for symmetric band visualization. Got sorted quantiles: {}.".format(sorted_q)
                )
            half_count = len(sorted_q) // 2
            for index in range(half_count):
                left = sorted_q[index]
                right = sorted_q[-1 - index]
                if abs(left + right - 1.0) > 1e-8:
                    raise ValueError(
                        "Quantiles must be symmetric around 0.5 for band visualization. "
                        "Expected q={:.4f} and q={:.4f} to be complementary (sum to 1.0), "
                        "but their sum is {:.4f}. Got quantiles: {}.".format(
                            left, right, left + right, sorted_q,
                        )
                    )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert this prediction result into a prediction table.

        Returns:
            A dataframe with ``sample_index`` and ``time`` columns, followed by
            one true/prediction column pair per target. Uncertainty results add
            ``*_std`` columns, and quantile results add one ``*_q...`` column
            per target and quantile.
        """
        true_flat = _reshape_to_2d(self.true, len(self.target_var_names))
        pred_flat = _reshape_to_2d(self.pred, len(self.target_var_names))
        frame = pd.DataFrame()
        frame["sample_index"] = np.arange(true_flat.shape[0], dtype=int)
        time_array = np.asarray(self.time)
        if time_array.shape[0] != true_flat.shape[0]:
            raise ValueError(
                "The shape of `time` ({}) does not match the shape of `true` ({}).".format(
                    time_array.shape,
                    (true_flat.shape[0],),
                )
            )
        frame["time"] = time_array

        for column_index, target_name in enumerate(self.target_var_names):
            frame["{}_true".format(target_name)] = true_flat[:, column_index]
            frame["{}_pred".format(target_name)] = pred_flat[:, column_index]

        if self.std is not None:
            std_flat = _reshape_to_2d(self.std, len(self.target_var_names))
            for column_index, target_name in enumerate(self.target_var_names):
                frame["{}_std".format(target_name)] = std_flat[:, column_index]

        if self.quantile_predictions is not None and self.quantiles is not None:
            for quantile_index, quantile in enumerate(self.quantiles):
                quantile_flat = _reshape_to_2d(
                    self.quantile_predictions[..., quantile_index],
                    len(self.target_var_names),
                )
                quantile_label = _format_quantile_key(float(quantile))
                for column_index, target_name in enumerate(self.target_var_names):
                    frame["{}_q{}".format(target_name, quantile_label)] = quantile_flat[:, column_index]

        return frame


@dataclass
class RegressionEvaluator:
    """Collect and summarize regression predictions for one fitted model.

    The evaluator owns the fitted model, normalization statistics, and
    inference settings. It supports torch point prediction, torch quantile
    prediction, torch uncertainty prediction, and sklearn point prediction.

    Args:
        model: Fitted model object with an interface matching
            ``model_backend`` and ``prediction_mode``.
        prediction_mode: Regression prediction mode. Must be ``"point"``,
            ``"quantile"``, or ``"uncertainty"``.
        model_backend: Model backend. Must be ``"torch"`` or ``"sklearn"``.
        means: Per-variable means used to inverse-standardize targets
            and predictions.
        stds: Per-variable standard deviations used to inverse-standardize
            targets, predictions, and predictive standard deviations.
        batch_size: Torch mini-batch size. Required for torch backends.
        device: Torch device used for inference. Required for torch backends.
        quantiles: Quantile levels emitted by the quantile model. Required
            for quantile prediction.
        mc_samples: Number of Monte Carlo samples used for uncertainty
            prediction. Required for uncertainty prediction.
        pool_size: Average-pooling size used to flatten sequence windows for
            sklearn regressors.
    """

    model: object
    prediction_mode: str
    model_backend: str
    means: pd.Series
    stds: pd.Series
    batch_size: int | None = None
    device: torch.device | None = None
    quantiles: list[float] | None = None
    mc_samples: int | None = None
    pool_size: int = 1

    def collect_predictions(self, dataset: SlicedSequenceDataset) -> list[RegressorPredictionResult]:
        """Collect segment-level regression prediction results.

        Args:
            dataset: Standardized sliced sequence dataset with built target
                arrays and segment windows.

        Returns:
            One ``RegressorPredictionResult`` per non-empty dataset segment.
            Returned arrays cover the full segment length; the initial
            ``dataset.input_len`` rows are left as ``NaN`` because no complete
            input window exists for those timestamps.

        Raises:
            ValueError: If the dataset is not prepared, the backend/mode
            combination is unsupported, required inference settings are
            missing, model outputs have incompatible shapes, or no segment has
            evaluable windows.
        """
        if dataset.target_arrays is None:
            raise ValueError("Dataset target arrays are not built.")
        if self.prediction_mode not in {"point", "quantile", "uncertainty"}:
            raise ValueError(
                "`prediction_mode` must be one of 'point', 'quantile', or 'uncertainty', but got {!r}.".format(
                    self.prediction_mode,
                )
            )
        if self.model_backend not in {"torch", "sklearn"}:
            raise ValueError(
                "`model_backend` must be either 'torch' or 'sklearn', but got {!r}.".format(
                    self.model_backend,
                )
            )
        if self.model_backend == "sklearn" and self.prediction_mode != "point":
            raise ValueError("Sklearn regression prediction collection only supports point prediction.")
        if self.model_backend == "torch" and (self.batch_size is None or self.device is None):
            raise ValueError("Torch regression prediction collection requires `batch_size` and `device`.")
        if self.prediction_mode == "quantile":
            if self.quantiles is None or not self.quantiles:
                raise ValueError("Quantile regression prediction collection requires a non-empty `quantiles` list.")
            median_index = _select_quantile_index(self.quantiles, 0.5)
        else:
            median_index = None
        if self.prediction_mode == "uncertainty" and (self.mc_samples is None or self.mc_samples <= 0):
            raise ValueError("Uncertainty regression prediction collection requires a positive `mc_samples` value.")

        if self.model_backend == "torch":
            self.model.eval()

        results: list[RegressorPredictionResult] = []
        target_var_names = list(dataset.target_var_names)
        target_dim = len(target_var_names)

        context = torch.no_grad() if self.model_backend == "torch" else nullcontext()
        with context:
            for segment_index in range(dataset.get_num_segments()):
                inputs, _ = dataset.get_segment_windows(segment_index)
                if inputs.shape[0] == 0:
                    continue

                time_values = dataset.get_segment_time(segment_index)
                true_array = np.asarray(
                    inverse_standardize_values(
                        dataset.target_arrays[segment_index],
                        target_var_names,
                        self.means,
                        self.stds,
                    ),
                    dtype=np.float32,
                )
                pred_array = np.full((true_array.shape[0], target_dim), np.nan, dtype=np.float32)
                std_array = None
                quantile_array = None

                if self.model_backend == "sklearn":
                    features = _flatten_window_inputs(inputs, self.pool_size)
                    prediction_array = np.asarray(self.model.predict(features), dtype=np.float32)
                    if prediction_array.ndim == 1:
                        prediction_array = prediction_array.reshape(-1, 1)
                    if prediction_array.ndim != 2 or prediction_array.shape[1] != target_dim:
                        raise ValueError(
                            "Model predictions must have shape [n_samples, {}], but got {}.".format(
                                target_dim,
                                prediction_array.shape,
                            )
                    )
                    prediction_array = np.asarray(
                        inverse_standardize_values(
                            prediction_array,
                            target_var_names,
                            self.means,
                            self.stds,
                        ),
                        dtype=np.float32,
                    )
                    pred_array[dataset.input_len:] = prediction_array
                elif self.prediction_mode == "point":
                    prediction_batches: list[np.ndarray] = []
                    for batch_start in range(0, inputs.shape[0], self.batch_size):
                        batch_inputs = inputs[batch_start:batch_start + self.batch_size].to(self.device)
                        predictions = self.model(batch_inputs)
                        prediction_batches.append(predictions.detach().cpu().numpy().astype(np.float32, copy=False))

                    prediction_array = np.asarray(
                        inverse_standardize_values(
                            np.concatenate(prediction_batches, axis=0),
                            target_var_names,
                            self.means,
                            self.stds,
                        ),
                        dtype=np.float32,
                    )
                    pred_array[dataset.input_len:] = prediction_array
                elif self.prediction_mode == "quantile":
                    quantile_array = np.full(
                        (true_array.shape[0], target_dim, len(self.quantiles)),
                        np.nan,
                        dtype=np.float32,
                    )
                    prediction_batches = []
                    for batch_start in range(0, inputs.shape[0], self.batch_size):
                        batch_inputs = inputs[batch_start:batch_start + self.batch_size].to(self.device)
                        predictions = self.model(batch_inputs)
                        prediction_batches.append(predictions.detach().cpu().numpy().astype(np.float32, copy=False))

                    prediction_array = np.concatenate(prediction_batches, axis=0)
                    prediction_array = np.moveaxis(prediction_array, -2, -1)
                    prediction_array = np.asarray(
                        inverse_standardize_values(
                            prediction_array,
                            target_var_names,
                            self.means,
                            self.stds,
                        ),
                        dtype=np.float32,
                    )
                    prediction_array = np.moveaxis(prediction_array, -1, -2)
                    pred_array[dataset.input_len:] = prediction_array[..., median_index]
                    quantile_array[dataset.input_len:] = prediction_array
                else:
                    if not hasattr(self.model, "predictive_mean_and_std"):
                        raise ValueError("Uncertainty prediction collection requires `predictive_mean_and_std`.")
                    std_array = np.full((true_array.shape[0], target_dim), np.nan, dtype=np.float32)
                    mean_batches: list[np.ndarray] = []
                    std_batches: list[np.ndarray] = []
                    for batch_start in range(0, inputs.shape[0], self.batch_size):
                        batch_inputs = inputs[batch_start:batch_start + self.batch_size].to(self.device)
                        prediction_mean, prediction_std = self.model.predictive_mean_and_std(
                            batch_inputs,
                            n_samples=self.mc_samples,
                        )
                        mean_batches.append(prediction_mean.detach().cpu().numpy().astype(np.float32, copy=False))
                        std_batches.append(prediction_std.detach().cpu().numpy().astype(np.float32, copy=False))

                    prediction_array = np.asarray(
                        inverse_standardize_values(
                            np.concatenate(mean_batches, axis=0),
                            target_var_names,
                            self.means,
                            self.stds,
                        ),
                        dtype=np.float32,
                    )
                    segment_std_array = np.concatenate(std_batches, axis=0)
                    segment_std_array = segment_std_array * self.stds.loc[target_var_names].to_numpy(dtype=np.float32)
                    pred_array[dataset.input_len:] = prediction_array
                    std_array[dataset.input_len:] = np.asarray(segment_std_array, dtype=np.float32)

                results.append(
                    RegressorPredictionResult(
                        target_var_names=target_var_names,
                        time=time_values,
                        true=true_array,
                        pred=pred_array,
                        std=std_array,
                        quantiles=None if self.quantiles is None or self.prediction_mode != "quantile" else list(self.quantiles),
                        quantile_predictions=quantile_array,
                    )
                )

        if not results:
            raise ValueError("The regression prediction dataset is empty.")

        return results

    @classmethod
    def summarize_regressor_prediction_metrics(
        cls,
        results: list[RegressorPredictionResult],
    ) -> dict[str, float]:
        """Compute regression metrics from segment-level results.

        Point metrics are calculated per target and include RMSE, MAE, MAPE,
        and bias. When uncertainty standard deviations are present, the method
        also reports one-, two-, and three-sigma interval coverage and average
        interval width. When quantile predictions are present, it reports
        symmetric quantile-interval coverage and width.

        Args:
            results: Segment-level regression prediction results.

        Returns:
            A flat metric dictionary keyed by target name and metric name.
        """
        if not results:
            raise ValueError("At least one prediction result is required.")

        reference_result = results[0]
        target_var_names = list(reference_result.target_var_names)
        target_dim = len(target_var_names)
        quantiles = None if reference_result.quantiles is None else list(reference_result.quantiles)
        has_quantile_predictions = reference_result.quantile_predictions is not None and quantiles is not None
        has_std_predictions = reference_result.std is not None

        true_flat = np.concatenate([_reshape_to_2d(result.true, target_dim) for result in results], axis=0)
        pred_flat = np.concatenate([_reshape_to_2d(result.pred, target_dim) for result in results], axis=0)
        metrics: dict[str, float] = {}

        for column_index, target_name in enumerate(target_var_names):
            true_column = true_flat[:, column_index]
            pred_column = pred_flat[:, column_index]
            valid_mask = np.isfinite(true_column) & np.isfinite(pred_column)
            true_column = true_column[valid_mask]
            pred_column = pred_column[valid_mask]
            if true_column.size == 0:
                continue
            residual = pred_column - true_column

            rmse = float(np.sqrt(np.mean(residual**2)))
            mae = float(np.mean(np.abs(residual)))
            denominator = np.where(np.abs(true_column) < 1e-8, np.nan, np.abs(true_column))
            mape = float(np.nanmean(np.abs(residual) / denominator) * 100.0)
            if np.isnan(mape):
                mape = float("inf")
            bias = float(np.mean(residual))

            metrics["{}_rmse".format(target_name)] = rmse
            metrics["{}_mae".format(target_name)] = mae
            metrics["{}_mape".format(target_name)] = mape
            metrics["{}_bias".format(target_name)] = bias

        interval_bounds = []
        if has_std_predictions:
            std_flat = np.concatenate(
                [_reshape_to_2d(result.std, target_dim) for result in results],
                axis=0,
            )
            for sigma_scale in [1.0, 2.0, 3.0]:
                lower = pred_flat - sigma_scale * std_flat
                upper = pred_flat + sigma_scale * std_flat
                interval_key = "sigma_{}".format(int(sigma_scale))
                interval_bounds.append((interval_key, lower, upper))
        elif has_quantile_predictions:
            quantile_prediction_array = np.concatenate(
                [np.asarray(result.quantile_predictions, dtype=np.float32) for result in results],
                axis=0,
            )
            sorted_quantiles = sorted(float(quantile) for quantile in quantiles)
            half_count = len(sorted_quantiles) // 2
            for quantile_index in range(half_count):
                lower_quantile = sorted_quantiles[quantile_index]
                upper_quantile = sorted_quantiles[-1 - quantile_index]
                lower_index = _select_quantile_index(quantiles, lower_quantile)
                upper_index = _select_quantile_index(quantiles, upper_quantile)
                lower = _reshape_to_2d(
                    quantile_prediction_array[..., lower_index],
                    target_dim,
                )
                upper = _reshape_to_2d(
                    quantile_prediction_array[..., upper_index],
                    target_dim,
                )
                interval_key = _format_interval_key(lower_quantile, upper_quantile)
                interval_bounds.append((interval_key, np.minimum(lower, upper), np.maximum(lower, upper)))

        for interval_key, lower, upper in interval_bounds:
            for column_index, target_name in enumerate(target_var_names):
                valid_mask = (
                    np.isfinite(true_flat[:, column_index])
                    & np.isfinite(lower[:, column_index])
                    & np.isfinite(upper[:, column_index])
                )
                column_true = true_flat[:, column_index][valid_mask]
                column_lower = lower[:, column_index][valid_mask]
                column_upper = upper[:, column_index][valid_mask]
                if column_true.size == 0:
                    continue
                inside = (column_true >= column_lower) & (column_true <= column_upper)
                coverage = float(np.mean(inside))
                width = float(np.mean(column_upper - column_lower))

                metrics["{}_{}_coverage".format(target_name, interval_key)] = coverage
                metrics["{}_{}_interval_width".format(target_name, interval_key)] = width

        return metrics
