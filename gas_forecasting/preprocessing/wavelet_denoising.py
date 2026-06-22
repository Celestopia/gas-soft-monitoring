import logging
from typing import Literal

import numpy as np
import pandas as pd
import pywt

from . import CanonicalDataFrame, check_df


def denoise_dataframe_by_wavelet(
    df: CanonicalDataFrame,
    target_var_names: list[str],
    wavelet: str = "db4",
    level: int = 3,
    threshold_mode: Literal["soft", "hard"] = "soft",
    threshold_method: Literal["visu", "bayes"] = "visu",
    wavelet_mode: str = "periodization",
) -> CanonicalDataFrame:
    """Apply wavelet denoising to selected data columns in a dataframe.

    The timestamp column is preserved unchanged. Target columns are specified by
    variable names and must be provided explicitly.

    Input dataframes must already be validated by ``check_df`` and therefore
    must not contain missing values in data columns.

    Args:
        df (CanonicalDataFrame): Input canonical dataframe to be denoised.
        target_var_names (list[str]): List of variable names to denoise.
        wavelet (str): Wavelet family name, e.g. ``"db4"``, ``"sym4"``, ``"coif1"``.
        level (int): Requested wavelet decomposition level.
        threshold_mode ("soft" | "hard"): Coefficient thresholding mode.
        threshold_method ("visu" | "bayes"): Threshold estimation strategy.
        wavelet_mode (str): Signal extension mode used by PyWavelets.

    Returns:
        CanonicalDataFrame: A new dataframe with denoised target columns.
    """
    if not isinstance(level, int) or level <= 0:
        raise ValueError("`level` must be a positive integer, but got {!r}.".format(level))
    if threshold_mode not in {"soft", "hard"}:
        raise ValueError(
            "`threshold_mode` must be 'soft' or 'hard', but got {!r}.".format(threshold_mode)
        )
    if threshold_method not in {"visu", "bayes"}:
        raise ValueError(
            "`threshold_method` must be 'visu' or 'bayes', but got {!r}.".format(threshold_method)
        )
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

        values = output_df[var_name].astype(float).to_numpy(dtype=float)

        try:
            denoised_values = _wavelet_denoise_1d(
                values=values,
                wavelet=wavelet,
                level=level,
                threshold_mode=threshold_mode,
                threshold_method=threshold_method,
                wavelet_mode=wavelet_mode,
            )
        except Exception as exc:
            logging.warning(
                "Wavelet denoising failed for column {!r}: {}. "
                "The original column will be kept.".format(var_name, exc)
            )
            continue

        denoised_series = pd.Series(denoised_values, index=output_df.index, dtype=float)
        output_df.loc[:, var_name] = denoised_series

    check_df(output_df)
    logging.info(
            "Denoised columns {!r} using wavelet={!r}, "
            "level={}, threshold_mode={!r}, "
            "threshold_method={!r}.".format(
                target_var_names,
                wavelet,
                level,
                threshold_mode,
                threshold_method,
            )
        )

    return output_df


def _compute_wavelet_threshold(
    detail_coeffs: np.ndarray,
    signal_length: int,
    threshold_method: Literal["visu", "bayes"],
) -> float:
    """Compute the wavelet threshold from the finest-scale detail coefficients.

    Args:
        detail_coeffs (np.ndarray): Finest-scale detail coefficients.
        signal_length (int): Length of the original signal.
        threshold_method ("visu" | "bayes"): Threshold estimation method.

    Returns:
        float: Threshold value to use for coefficient shrinkage.
    """
    sigma = np.median(np.abs(detail_coeffs)) / 0.6745

    if sigma == 0:
        return 0.0

    if threshold_method == "visu":
        return sigma * np.sqrt(2.0 * np.log(signal_length))

    if threshold_method == "bayes":
        detail_var = np.var(detail_coeffs)
        signal_var = max(detail_var - sigma**2, 1e-12)
        return sigma**2 / np.sqrt(signal_var)

    raise ValueError(
        "`threshold_method` must be 'visu' or 'bayes', but got {!r}.".format(threshold_method)
    )


def _wavelet_denoise_1d(
    values: np.ndarray,
    wavelet: str,
    level: int,
    threshold_mode: Literal["soft", "hard"],
    threshold_method: Literal["visu", "bayes"],
    wavelet_mode: str,
) -> np.ndarray:
    """Denoise a one-dimensional numeric signal using wavelet thresholding.

    Args:
        values (np.ndarray): One-dimensional numeric signal.
        wavelet (str): Wavelet family name, e.g. ``"db4"``.
        level (int): Requested decomposition level.
        threshold_mode ("soft" | "hard"): Thresholding mode.
        threshold_method ("visu" | "bayes"): Threshold estimation method.
        wavelet_mode (str): Boundary extension mode passed to PyWavelets.

    Returns:
        np.ndarray: Denoised signal with the same length as the input.
    """
    if values.ndim != 1:
        raise ValueError("`values` must be one-dimensional, but got ndim={}.".format(values.ndim))

    if len(values) < 2:
        return values.copy()

    max_level = pywt.dwt_max_level(len(values), pywt.Wavelet(wavelet).dec_len)
    effective_level = min(level, max_level)

    if effective_level <= 0:
        return values.copy()

    coeffs = pywt.wavedec(values, wavelet=wavelet, level=effective_level, mode=wavelet_mode)
    detail_coeffs = coeffs[-1]

    threshold = _compute_wavelet_threshold(
        detail_coeffs=detail_coeffs,
        signal_length=len(values),
        threshold_method=threshold_method,
    )

    coeffs_denoised = [coeffs[0]]
    for detail in coeffs[1:]:
        coeffs_denoised.append(pywt.threshold(detail, value=threshold, mode=threshold_mode))

    denoised = pywt.waverec(coeffs_denoised, wavelet=wavelet, mode=wavelet_mode)
    return denoised[: len(values)]
