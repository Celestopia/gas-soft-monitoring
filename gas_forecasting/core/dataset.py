"""Sequence dataset utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..preprocessing import check_df


@dataclass(frozen=True)
class WindowIndex:
    """The index of a fixed-size training sample inside the source dataframes."""

    dataframe_index: int
    input_start: int
    input_end: int
    target_start: int
    target_end: int


class SlicedSequenceDataset(Dataset):
    """Dataset for fixed-length forecasting windows sliced from prepared dataframes.

    Each dataframe is treated as one complete continuous segment. Samples are
    created by sliding a window over every segment:

    - input window shape: ``(input_len, n_input_vars)``
    - target window shape: ``(pred_len, n_target_vars)``
    """

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        input_var_names: list[str],
        target_var_names: list[str],
    ) -> None:
        self.input_len = input_len
        self.pred_len = pred_len
        self.input_var_names = list(input_var_names)
        self.target_var_names = list(target_var_names)
        self.data_dir: str | None = None

        self.dataframes: list[pd.DataFrame] | None = None
        self.var_names: list[str] | None = None
        self.var_units: list[str] | None = None
        self.index_map: list[WindowIndex] | None = None
        self.input_arrays: list[np.ndarray] | None = None
        self.target_arrays: list[np.ndarray] | None = None

    def load_data_from_dataframes(self, dataframes: list[pd.DataFrame]) -> SlicedSequenceDataset:
        """Load already prepared dataframes directly.

        Args:
            dataframes: Preprocessed continuous segments.

        Returns:
            The dataset instance itself.
        """
        if not isinstance(dataframes, list) or not dataframes:
            raise ValueError("`dataframes` must be a non-empty list of pandas DataFrames.")
        if not all(isinstance(df, pd.DataFrame) for df in dataframes):
            raise ValueError("`dataframes` must contain only pandas DataFrames.")

        self.data_dir = None
        self.dataframes = [df.copy() for df in dataframes]
        self.var_names = self.dataframes[0].columns.tolist()
        self.var_units = None
        self._check_validity()
        self._build_array_cache()
        self._build_data_index()
        return self

    def set_var_units(self, var_units: list[str]) -> SlicedSequenceDataset:
        """Set variable units after dataframe loading and return ``self``."""
        if self.var_names is None:
            raise ValueError("`var_names` must be initialized before setting `var_units`.")
        self._validate_var_units(var_units, expected_length=len(self.var_names))
        self.var_units = [str(var_unit).strip() for var_unit in var_units]
        return self

    def get_window_index(self, index: int) -> WindowIndex:
        """Return the source-location metadata for one dataset sample."""
        if self.index_map is None:
            raise ValueError(
                "Dataset windows are not built. Call `load_data_from_dataframes()` first."
            )
        return self.index_map[index]

    def get_num_segments(self) -> int:
        """Return the number of loaded continuous dataframe segments."""
        if self.dataframes is None:
            raise ValueError(
                "No dataframes are loaded. Call `load_data_from_dataframes()` first."
            )
        return len(self.dataframes)

    def get_segment_windows(self, segment_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all sliding-window samples for one segment as float32 tensors."""
        if self.dataframes is None or self.input_arrays is None or self.target_arrays is None:
            raise ValueError(
                "Dataset arrays are not built. Call `load_data_from_dataframes()` first."
            )
        if not isinstance(segment_index, int) or not (0 <= segment_index < len(self.dataframes)):
            raise IndexError("`segment_index` is out of range: {}.".format(segment_index))

        input_array = self.input_arrays[segment_index]
        target_array = self.target_arrays[segment_index]
        required_rows = self.input_len + self.pred_len
        if input_array.shape[0] < required_rows:
            empty_inputs = torch.empty(
                (0, self.input_len, len(self.input_var_names)),
                dtype=torch.float32,
            )
            empty_targets = torch.empty(
                (0, self.pred_len, len(self.target_var_names)),
                dtype=torch.float32,
            )
            return empty_inputs, empty_targets

        max_start = input_array.shape[0] - required_rows
        input_windows = []
        target_windows = []
        for start_index in range(max_start + 1):
            input_windows.append(input_array[start_index:start_index + self.input_len])
            target_windows.append(
                target_array[
                    start_index + self.input_len:start_index + self.input_len + self.pred_len
                ]
            )

        return (
            torch.from_numpy(np.stack(input_windows).astype(np.float32, copy=False)),
            torch.from_numpy(np.stack(target_windows).astype(np.float32, copy=False)),
        )

    def get_segment_time(self, segment_index: int) -> np.ndarray:
        """Return the full timestamp array of one segment."""
        if self.dataframes is None:
            raise ValueError(
                "No dataframes are loaded. Call `load_data_from_dataframes()` first."
            )
        if not isinstance(segment_index, int) or not (0 <= segment_index < len(self.dataframes)):
            raise IndexError("`segment_index` is out of range: {}.".format(segment_index))
        return np.asarray(
            [pd.Timestamp(value) for value in self.dataframes[segment_index].iloc[:, 0].tolist()],
            dtype=object,
        )

    def _check_validity(self) -> SlicedSequenceDataset:
        """Validate dataset configuration and all loaded dataframes."""
        if not (isinstance(self.input_len, int) and self.input_len > 0):
            raise ValueError("`input_len` must be a positive integer, but got {!r}.".format(self.input_len))
        if not (isinstance(self.pred_len, int) and self.pred_len > 0):
            raise ValueError("`pred_len` must be a positive integer, but got {!r}.".format(self.pred_len))
        if not self.input_var_names:
            raise ValueError("`input_var_names` must not be empty.")
        if not self.target_var_names:
            raise ValueError("`target_var_names` must not be empty.")
        if self.dataframes is None or len(self.dataframes) == 0:
            raise ValueError("No dataframes are loaded. Call `load_data_from_dataframes()` first.")
        if self.var_names is None:
            raise ValueError("Dataset variable names are not loaded.")
        self._validate_var_names(self.var_names)
        if self.var_units is not None:
            self._validate_var_units(self.var_units, expected_length=len(self.var_names))

        reference_columns = self.dataframes[0].columns
        time_var_name = reference_columns[0]
        if list(reference_columns) != self.var_names:
            raise ValueError(
                "Loaded dataframe columns do not match dataset metadata. "
                "Expected {!r}, but got {!r}.".format(
                    self.var_names,
                    reference_columns.tolist(),
                )
            )

        for df in self.dataframes:
            check_df(df)
            if not df.columns.equals(reference_columns):
                raise ValueError("All loaded dataframes must share identical column metadata.")

        for var_name in (self.input_var_names + self.target_var_names):
            if not isinstance(var_name, str):
                raise ValueError("All variable names must be strings, but got {!r}.".format(type(var_name)))
            if var_name == time_var_name:
                raise ValueError("The timestamp variable must not be used as an input or target variable.")
            if var_name not in reference_columns:
                raise ValueError("Variable name {!r} is not found in the dataframe columns.".format(var_name))

        valid_segment_count = sum(1 for df in self.dataframes if len(df) >= self.input_len + self.pred_len)
        if valid_segment_count == 0:
            raise ValueError(
                "No dataframe is long enough to create one sample. Required minimum rows: {}.".format(
                    self.input_len + self.pred_len
                )
            )
        return self

    def _build_data_index(self) -> SlicedSequenceDataset:
        """Build the mapping from dataset index to sliding-window location."""
        if self.dataframes is None:
            raise ValueError("No dataframes are loaded. Call `load_data_from_dataframes()` first.")

        index_map: list[WindowIndex] = []
        required_rows = self.input_len + self.pred_len

        for dataframe_index, df in enumerate(self.dataframes):
            if len(df) < required_rows:
                logging.info(
                    "Skipping dataframe {:d} when building samples because len(df)={:d} < required_rows={:d}.".format(
                        dataframe_index,
                        len(df),
                        required_rows,
                    )
                )
                continue

            max_start = len(df) - required_rows
            for start_index in range(max_start + 1):
                index_map.append(
                    WindowIndex(
                        dataframe_index=dataframe_index,
                        input_start=start_index,
                        input_end=start_index + self.input_len,
                        target_start=start_index + self.input_len,
                        target_end=start_index + self.input_len + self.pred_len,
                    )
                )

        if not index_map:
            raise ValueError("No valid sliding windows could be constructed from the loaded dataframes.")

        self.index_map = index_map
        return self

    def _build_array_cache(self) -> SlicedSequenceDataset:
        """Precompute float32 input and target arrays for all loaded segments."""
        if self.dataframes is None:
            raise ValueError("No dataframes are loaded. Call `load_data_from_dataframes()` first.")

        input_arrays: list[np.ndarray] = []
        target_arrays: list[np.ndarray] = []

        for df in self.dataframes:
            input_arrays.append(df.loc[:, self.input_var_names].to_numpy(dtype=np.float32, copy=True))
            target_arrays.append(df.loc[:, self.target_var_names].to_numpy(dtype=np.float32, copy=True))

        self.input_arrays = input_arrays
        self.target_arrays = target_arrays
        return self

    def __len__(self) -> int:
        """Return the number of window samples in the dataset."""
        return 0 if self.index_map is None else len(self.index_map)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one input-target pair as float32 tensors."""
        if self.index_map is None or self.input_arrays is None or self.target_arrays is None:
            raise ValueError(
                "Dataset arrays and windows are not built. Call `load_data_from_dataframes()` first."
            )

        window = self.index_map[index]
        x = self.input_arrays[window.dataframe_index][window.input_start:window.input_end]
        y = self.target_arrays[window.dataframe_index][window.target_start:window.target_end]

        return torch.from_numpy(x), torch.from_numpy(y)

    @staticmethod
    def _validate_var_names(var_names: list[str]) -> None:
        """Validate one variable-name list."""
        if not isinstance(var_names, list) or not var_names:
            raise ValueError("`var_names` must be a non-empty list of strings.")
        for var_name in var_names:
            if not isinstance(var_name, str) or not var_name.strip():
                raise ValueError("Every value in `var_names` must be a non-empty string.")

    @staticmethod
    def _validate_var_units(var_units: list[str], expected_length: int) -> None:
        """Validate one variable-unit list."""
        if not isinstance(var_units, list):
            raise ValueError("`var_units` must be a list of strings.")
        if len(var_units) != expected_length:
            raise ValueError(
                "`var_units` must have length {}, but got {}.".format(
                    expected_length,
                    len(var_units),
                )
            )
        for var_unit in var_units:
            if not isinstance(var_unit, str):
                raise ValueError("Every value in `var_units` must be a string.")


def load_dataframes(data_dir: str | Path) -> list[pd.DataFrame]:
    """Load prepared segment dataframes from one directory of CSV files."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError("Data directory does not exist: {!r}.".format(data_dir))
    if not data_dir.is_dir():
        raise NotADirectoryError("Data path is not a directory: {!r}.".format(data_dir))

    segment_paths = sorted(
        data_dir.glob("segment_*.csv"),
        key=lambda segment_path: int(segment_path.stem.split("_", 1)[1]),
    )
    if not segment_paths:
        raise FileNotFoundError("No segment CSV files were found under {!r}.".format(data_dir))

    dataframes: list[pd.DataFrame] = []
    for segment_path in segment_paths:
        df = pd.read_csv(segment_path)
        df.columns = [str(column).strip() for column in df.columns]
        df[df.columns[0]] = pd.to_datetime(df.iloc[:, 0], errors="raise")
        check_df(df)
        dataframes.append(df.reset_index(drop=True))
        logging.info("Loaded segment from {!r} with shape={!r}.".format(segment_path, tuple(df.shape)))

    return dataframes


def fit_standardization_stats(dataframes: list[pd.DataFrame]) -> tuple[pd.Series, pd.Series]:
    """Fit per-column standardization statistics on a list of prepared dataframes.

    Args:
        dataframes: Prepared dataframes sharing the same column metadata. The
            first column is assumed to be the timestamp column and is excluded
            from standardization.

    Returns:
        One pair ``(means, stds)`` indexed by non-time column names.
    """
    if not isinstance(dataframes, list) or not dataframes:
        raise ValueError("`dataframes` must be a non-empty list of pandas DataFrames.")
    if not all(isinstance(df, pd.DataFrame) for df in dataframes):
        raise ValueError("`dataframes` must contain only pandas DataFrames.")

    numeric_columns = list(dataframes[0].columns[1:])
    combined = pd.concat(dataframes, ignore_index=True)
    means = combined.loc[:, numeric_columns].mean(axis=0)
    stds = combined.loc[:, numeric_columns].std(axis=0)
    stds = stds.replace(0, 1.0).fillna(1.0)
    return means, stds


def standardize_dataframes(
    dataframes: list[pd.DataFrame],
    means: pd.Series | None = None,
    stds: pd.Series | None = None,
) -> tuple[list[pd.DataFrame], pd.Series, pd.Series]:
    """Return standardized copies of prepared dataframes.

    Args:
        dataframes: Prepared dataframes sharing identical column metadata.
        means: Optional precomputed means indexed by non-time column names.
        stds: Optional precomputed standard deviations indexed by non-time
            column names.

    Returns:
        A tuple ``(standardized_dataframes, means, stds)``.
    """
    if means is None or stds is None:
        means, stds = fit_standardization_stats(dataframes)
    else:
        means = means.copy()
        stds = stds.copy().replace(0, 1.0).fillna(1.0)

    numeric_columns = list(dataframes[0].columns[1:])
    standardized_frames: list[pd.DataFrame] = []
    for df in dataframes:
        standardized_df = df.copy()
        standardized_df.loc[:, numeric_columns] = (standardized_df.loc[:, numeric_columns] - means) / stds
        standardized_frames.append(standardized_df)

    return standardized_frames, means, stds


def inverse_standardize_values(
    values: np.ndarray | torch.Tensor,
    var_names: list[str],
    means: pd.Series,
    stds: pd.Series,
) -> np.ndarray | torch.Tensor:
    """Restore standardized values back to their original scale.

    Args:
        values: Array or tensor whose last dimension matches ``var_names``.
        var_names: Variable names aligned with the last axis of ``values``.
        means: Per-variable means indexed by variable name.
        stds: Per-variable standard deviations indexed by variable name.

    Returns:
        Restored values with the same outer shape and same container type as the
        input.
    """
    is_tensor = isinstance(values, torch.Tensor)
    if is_tensor:
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)

    aligned_means = means.loc[var_names].to_numpy(dtype=np.float32)
    aligned_stds = stds.loc[var_names].to_numpy(dtype=np.float32)
    restored = array * aligned_stds + aligned_means

    if is_tensor:
        return torch.as_tensor(restored, dtype=values.dtype, device=values.device)
    return restored
