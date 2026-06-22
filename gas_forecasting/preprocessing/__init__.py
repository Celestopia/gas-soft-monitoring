"""Basic utility functions for data handling."""
import json
import os
from typing import Any, TypeAlias

import pandas as pd

CanonicalDataFrame: TypeAlias = pd.DataFrame # Type alias for dataframes that follow the canonical format defined in `check_df`.


def check_df(df: pd.DataFrame) -> None:
    """Check the validity of a pandas DataFrame.
    
    The expected format of the DataFrame is:
    - columns: a one-level index of variable names;
    - First column: timestamps with integer seconds and in ascending order (duplicate timestamps are allowed);
    - Rest of the cells: numeric data values with no missing values.
    """
    # Check general validity
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input is not a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # Check the header
    if df.columns.isnull().any():
        raise ValueError("The dataframe columns contain empty values.")
    if df.columns.duplicated().any():
        raise ValueError("The dataframe columns contain duplicate variable names.")
    if any(str(column).strip() == "" for column in df.columns):
        raise ValueError("The dataframe columns contain blank variable names.")
    
    # Check the time column
    if df.iloc[:, 0].isnull().any():
        raise ValueError("The first column (timestamp) contains empty values in data rows.")
    if not pd.api.types.is_datetime64_any_dtype(df.iloc[:, 0]):
        raise ValueError("The first column (timestamp) must already be in datetime format.")
    if any(df.iloc[:, 0].dt.microsecond != 0):
        raise ValueError("The first column (timestamp) must be all in integer seconds.")
    if not df.iloc[:, 0].is_monotonic_increasing:
        raise ValueError("The first column (timestamp) is not sorted in ascending order.")

    # Check the data values
    non_numeric_cols = [col for col in df.columns[1:] if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric_cols:
        raise ValueError(
            "All data columns (excluding the timestamp column) must be numeric. "
            "Non-numeric columns: {!r}.".format(non_numeric_cols)
        )

    missing_value_cols = df.columns[1:][df.iloc[:, 1:].isnull().any(axis=0)].tolist()
    if missing_value_cols:
        raise ValueError(
            "All data columns (excluding the timestamp column) must not contain missing values. "
            "Columns with missing values: {!r}.".format(missing_value_cols)
        )


def load_dataset_metadata(data_dir: str) -> dict[str, Any]:
    """Load and validate ``metadata.json`` under one dataset directory."""
    metadata_path = os.path.join(data_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError("Dataset metadata file does not exist: {!r}.".format(metadata_path))

    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    if not isinstance(metadata, dict):
        raise ValueError("Dataset metadata must be a JSON object.")

    variable_names = metadata.get("variable_names")
    variable_units = metadata.get("variable_units")
    variable_unit_map = metadata.get("variable_unit_map")

    if not isinstance(variable_names, list) or not variable_names:
        raise ValueError("Dataset metadata must contain a non-empty 'variable_names' list.")
    if not isinstance(variable_units, list):
        raise ValueError("Dataset metadata must contain a 'variable_units' list.")
    if len(variable_names) != len(variable_units):
        raise ValueError(
            "Dataset metadata 'variable_names' and 'variable_units' must have the same length, but got {} and {}.".format(
                len(variable_names),
                len(variable_units),
            )
        )
    if not isinstance(variable_unit_map, dict):
        raise ValueError("Dataset metadata must contain a 'variable_unit_map' key with a dictionary value.")
    if not variable_unit_map:
        raise ValueError("Dataset metadata 'variable_unit_map' cannot be empty.")

    normalized_names: list[str] = []
    normalized_units: list[str] = []
    for variable_name in variable_names:
        if not isinstance(variable_name, str) or not variable_name.strip():
            raise ValueError("Dataset metadata 'variable_names' contains invalid variable names.")
        normalized_names.append(variable_name.strip())
    for variable_unit in variable_units:
        if not isinstance(variable_unit, str):
            raise ValueError("Dataset metadata 'variable_units' contains invalid variable units.")
        normalized_units.append(variable_unit.strip())

    normalized_unit_map: dict[str, str] = {}
    for variable_name, variable_unit in variable_unit_map.items():
        if not isinstance(variable_name, str) or not variable_name.strip():
            raise ValueError("Dataset metadata 'variable_unit_map' contains invalid variable names.")
        if not isinstance(variable_unit, str):
            raise ValueError("Dataset metadata 'variable_unit_map' contains invalid variable units.")
        normalized_unit_map[variable_name.strip()] = variable_unit.strip()

    expected_unit_map = {}
    for variable_name, variable_unit in zip(normalized_names, normalized_units):
        expected_unit_map[variable_name] = variable_unit
    if normalized_unit_map != expected_unit_map:
        raise ValueError(
            "Dataset metadata 'variable_unit_map' must exactly match 'variable_names' and 'variable_units'."
        )

    return {
        "variable_names": normalized_names,
        "variable_units": normalized_units,
        "variable_unit_map": normalized_unit_map,
    }
