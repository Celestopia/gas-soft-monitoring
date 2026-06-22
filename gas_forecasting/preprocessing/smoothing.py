import logging
from typing import Literal

import numpy as np
import pandas as pd

from . import CanonicalDataFrame, check_df


def smooth_dataframe(
    df: CanonicalDataFrame,
    target_var_names: list[str],
    method: Literal["moving_average", "exponential", "gaussian"] = "gaussian",
    window_size: int = 31,
    alpha: float = 0.3,
    sigma: float = 8.0,
) -> CanonicalDataFrame:
    """Apply smoothing to selected data columns of a dataframe.

    The timestamp column is preserved unchanged. Target columns are specified by
    variable names and must be provided explicitly.

    Input dataframes must already be validated by ``check_df`` and therefore
    must not contain missing values in data columns.

    Args:
        df (CanonicalDataFrame): Input canonical dataframe to be smoothed.
        target_var_names (list[str]): List of variable names to smooth.
        method ("moving_average" | "exponential" | "gaussian"): Smoothing method.
        window_size (int): Window size for moving average smoothing.
        alpha (float): Smoothing factor for exponential smoothing.
        sigma (float): Standard deviation for Gaussian smoothing.

    Returns:
        CanonicalDataFrame: A new dataframe with smoothed target columns.

    Raises:
        ValueError: If any parameter is invalid or if a target variable name is
            not found in the dataframe.
    """
    if method not in {"moving_average", "exponential", "gaussian"}:
        raise ValueError(
            "`method` must be 'moving_average', 'exponential', or 'gaussian', "
            "but got {!r}.".format(method)
        )
    if not isinstance(window_size, int) or window_size <= 0:
        raise ValueError("`window_size` must be a positive integer, but got {!r}.".format(window_size))
    if not isinstance(alpha, (int, float)) or not (0 < alpha <= 1):
        raise ValueError("`alpha` must be in the interval (0, 1], but got {!r}.".format(alpha))
    if not isinstance(sigma, (int, float)) or sigma <= 0:
        raise ValueError("`sigma` must be a positive number, but got {!r}.".format(sigma))
    if not isinstance(target_var_names, list) or not all(
        isinstance(var_name, str) for var_name in target_var_names
    ):
        raise ValueError("`target_var_names` must be a list of strings.")
    check_df(df)

    output_df: CanonicalDataFrame = df.copy()
    time_col = output_df.columns[0]

    for var_name in target_var_names:
        if var_name == time_col:
            raise ValueError("The timestamp variable {!r} must not be included in `target_var_names`.".format(var_name))
        if var_name not in output_df.columns:
            raise ValueError("Variable name {!r} is not found in the dataframe.".format(var_name))

        working_series = output_df[var_name].astype(float)
        if method == "moving_average":
            smoothed_series = _moving_average_smooth(
                series=working_series,
                window_size=window_size,
            )
        elif method == "exponential":
            smoothed_series = _exponential_smooth(
                series=working_series,
                alpha=alpha,
            )
        else:
            smoothed_series = _gaussian_smooth(
                series=working_series,
                sigma=sigma,
            )

        output_df.loc[:, var_name] = smoothed_series.astype(float)

    check_df(output_df)
    logging.info("Smoothed columns {!r} using method={!r}.".format(target_var_names, method))

    return output_df


def _moving_average_smooth(series: pd.Series, window_size: int) -> pd.Series:
    """Smooth a one-dimensional series using a moving average.

    This implementation preserves the original series length. It uses a
    trailing moving average with ``min_periods=1``, so the first few points
    are averaged over the available prefix rather than being dropped.

    Args:
        series (pd.Series): Input one-dimensional numeric series.
        window_size (int): Size of the moving window. Must be a positive integer.

    Returns:
        pd.Series: Smoothed series with the same index as the input series.
    """
    if not isinstance(window_size, int) or window_size <= 0:
        raise ValueError("`window_size` must be a positive integer, but got {!r}.".format(window_size))

    return series.rolling(window=window_size, min_periods=1).mean()


def _exponential_smooth(series: pd.Series, alpha: float) -> pd.Series:
    """Smooth a one-dimensional series using exponential smoothing.

    This implementation preserves the original series length and uses the
    standard exponentially weighted moving average formulation.

    Args:
        series (pd.Series): Input one-dimensional numeric series.
        alpha (float): Smoothing factor in the interval (0, 1].

    Returns:
        pd.Series: Smoothed series with the same index as the input series.

    Raises:
        ValueError: If ``alpha`` is not in the interval (0, 1].
    """
    if not isinstance(alpha, (int, float)) or not (0 < alpha <= 1):
        raise ValueError("`alpha` must be in the interval (0, 1], but got {!r}.".format(alpha))

    return series.ewm(alpha=alpha, adjust=False).mean()


def _gaussian_smooth(series: pd.Series, sigma: float) -> pd.Series:
    """Smooth a one-dimensional series using Gaussian convolution.

    The function builds a symmetric Gaussian kernel from ``sigma`` and applies
    one-dimensional convolution with edge padding, so the output keeps the same
    length as the input series.

    Args:
        series (pd.Series): Input one-dimensional numeric series.
        sigma (float): Standard deviation of the Gaussian kernel. Must be positive.

    Returns:
        pd.Series: Smoothed series with the same index as the input series.
    """
    if not isinstance(sigma, (int, float)) or sigma <= 0:
        raise ValueError("`sigma` must be a positive number, but got {!r}.".format(sigma))

    if len(series) < 2:
        return series.copy()

    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= kernel.sum()

    values = series.to_numpy(dtype=float)
    padded_values = np.pad(values, pad_width=radius, mode="edge")
    smoothed_values = np.convolve(padded_values, kernel, mode="valid")

    return pd.Series(smoothed_values, index=series.index, dtype=float)
