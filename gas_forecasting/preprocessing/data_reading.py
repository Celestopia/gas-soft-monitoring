import os
import glob
import logging
from typing import Any

import pandas as pd

from . import CanonicalDataFrame, check_df


def read_csv_files(
    input_folder_path: str,
) -> tuple[CanonicalDataFrame, dict[str, Any]]:
    """Read all source CSV files under one input directory.

    The expected source workbook layout is:

    - row 1: variable names
    - row 2: variable units
    - row 3 onward: actual data

    The second row is skipped during loading, so the returned dataframe keeps
    only the variable names as a clean one-level column index.
    
    Args:
        input_folder_path (str): Path to the folder containing CSV files.
    
    Returns:
        tuple:
            - combined_df (CanonicalDataFrame): Combined data from all CSV files,
              with timestamps in the first column and numeric data in 
              subsequent columns.
            - metadata (dict): Dataset metadata containing ``variable_names``,
              ``variable_units``, and ``variable_unit_map``.
    """
    if not os.path.exists(input_folder_path):
        raise FileNotFoundError("Input folder does not exist: {!r}.".format(input_folder_path))
    file_paths = sorted(glob.glob(os.path.join(input_folder_path, "*.csv")))
    if not file_paths:
        raise FileNotFoundError("Did not find any CSV files in the input folder.")
    logging.info("Found {} CSV files.".format(len(file_paths)))

    # Load and check the data from each file
    all_dataframes: list[CanonicalDataFrame] = []
    metadata: dict[str, Any] | None = None

    for file_path in file_paths:
        # Load and check dataframe metadata
        header_frame = pd.read_csv(file_path, header=None, nrows=2)
        if header_frame.shape[0] < 2:
            raise ValueError("Source CSV {!r} must contain both a variable-name row and a variable-unit row.".format(file_path))

        variable_names = [str(value).strip() for value in header_frame.iloc[0].tolist()]
        variable_units = [
            "" if pd.isna(value) else str(value).strip()
            for value in header_frame.iloc[1].tolist()
        ]
        if not variable_names:
            raise ValueError("Source CSV {!r} does not contain any variable names.".format(file_path))
        if len(variable_names) != len(variable_units):
            raise ValueError(
                "Source CSV {!r} has inconsistent metadata lengths: {} names, {} units.".format(
                    file_path,
                    len(variable_names),
                    len(variable_units),
                )
            )
        if any(not variable_name for variable_name in variable_names):
            raise ValueError("Source CSV {!r} contains blank variable names.".format(file_path))

        var_unit_map = {}
        for variable_name, variable_unit in zip(variable_names, variable_units):
            var_unit_map[str(variable_name).strip()] = str(variable_unit).strip()

        current_metadata = {
            "variable_names": variable_names,
            "variable_units": variable_units,
            "variable_unit_map": var_unit_map,
        }
        if metadata is None:
            metadata = current_metadata
        if metadata is not None and metadata != current_metadata:
            raise ValueError("Metadata in file {!r} does not match that in the first file.".format(file_path))

        # Load core data
        df = pd.read_csv(file_path, header=0, skiprows=[1])
        df.columns = [str(column).strip() for column in df.columns]
        df[df.columns[0]] = pd.to_datetime(df[df.columns[0]], errors="raise")
        check_df(df)
        
        all_dataframes.append(df)
        logging.info(
            "Loaded data from {!r}; valid columns: {}; valid rows: {}.".format(
                file_path,
                df.shape[1],
                df.shape[0],
            )
        )
    
    # Combine all dataframes into a single one and sort by the first column (timestamp) in ascending order.
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    timestamp_column = combined_df.columns[0]
    time_values = pd.to_datetime(combined_df[timestamp_column], errors="raise")
    sorted_combined_df: CanonicalDataFrame = combined_df.loc[
        time_values.sort_values().index
    ].reset_index(drop=True)
    check_df(sorted_combined_df)

    return sorted_combined_df, metadata
