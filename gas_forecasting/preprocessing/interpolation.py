import logging
from datetime import timedelta
from typing import Literal

import pandas as pd

from . import CanonicalDataFrame, check_df


def interpolate_missing_values(
    df: CanonicalDataFrame,
    method: Literal["linear", "quadratic"],
    precision_seconds: int,
    max_gap_seconds: int,
) -> CanonicalDataFrame:
    """Interpolate short missing time gaps in a time-series dataframe.

    The dataframe is expected to use the following format:
    - one-level columns containing variable names
    - first column: timestamp column in ascending order
    - remaining columns: numeric data values

    For each adjacent pair of rows, if the time gap is greater than
    ``precision_seconds`` and less than or equal to ``max_gap_seconds``,
    new rows are inserted between them at a fixed temporal spacing of
    ``precision_seconds``.

    Supported interpolation methods:
    - ``linear``: linear interpolation using the two bounding rows
    - ``quadratic``: quadratic interpolation using three neighboring rows;
      if three valid support points are not available for a column, the
      function falls back to linear interpolation for that column

    Args:
        df (CanonicalDataFrame): Input canonical dataframe to be interpolated.
        method (str): Interpolation method. Options are "linear" or "quadratic".
        precision_seconds (int): Time step, in seconds, used when inserting
            interpolated rows.
        max_gap_seconds (int): Maximum time gap, in seconds, eligible for
            interpolation.

    Returns:
        output_df (CanonicalDataFrame): A new dataframe containing both the original rows and
        the interpolated rows.
    """
    if method not in {"linear", "quadratic"}:
        raise ValueError("`method` must be either 'linear' or 'quadratic', but got {!r}.".format(method))
    if not (isinstance(precision_seconds, int) and precision_seconds > 0):
        raise ValueError("`precision_seconds` must be a positive integer, but got {!r}.".format(precision_seconds))
    if not (isinstance(max_gap_seconds, int) and max_gap_seconds > 0):
        raise ValueError("`max_gap_seconds` must be a positive integer, but got {!r}.".format(max_gap_seconds))
    if precision_seconds >= max_gap_seconds:
        raise ValueError(
            "`precision_seconds` must be less than `max_gap_seconds`, but got {!r} >= {!r}.".format(
                precision_seconds,
                max_gap_seconds,
            )
        )
    check_df(df)
    
    working_df: CanonicalDataFrame = df.copy()
    time_col = working_df.columns[0]
    value_columns = list(working_df.columns[1:])
    interpolated_rows: list[dict] = []

    for i in range(len(working_df) - 1):
        current_time = working_df.iloc[i, 0]
        next_time = working_df.iloc[i + 1, 0]
        gap_seconds = (next_time - current_time).total_seconds()

        if not (precision_seconds < gap_seconds <= max_gap_seconds):
            continue

        inserted_seconds = precision_seconds
        while inserted_seconds < gap_seconds:
            insert_time = current_time + timedelta(seconds=inserted_seconds)
            new_row = {time_col: insert_time}

            for column_name in value_columns:
                start_val = working_df.iloc[i][column_name]
                end_val = working_df.iloc[i + 1][column_name]

                if method == "linear":
                    interpolated_val = _linear_interpolate(
                        insert_time=insert_time,
                        t0=current_time,
                        y0=start_val,
                        t1=next_time,
                        y1=end_val,
                    )
                
                if method == "quadratic":
                    interpolated_val = pd.NA

                    if i > 0:
                        prev_time = working_df.iloc[i - 1, 0]
                        prev_val = working_df.iloc[i - 1][column_name]
                        interpolated_val = _quadratic_interpolate(
                            insert_time=insert_time,
                            t0=prev_time,
                            y0=prev_val,
                            t1=current_time,
                            y1=start_val,
                            t2=next_time,
                            y2=end_val,
                        )

                    if pd.isna(interpolated_val) and i + 2 < len(working_df):
                        next2_time = working_df.iloc[i + 2, 0]
                        next2_val = working_df.iloc[i + 2][column_name]
                        interpolated_val = _quadratic_interpolate(
                            insert_time=insert_time,
                            t0=current_time,
                            y0=start_val,
                            t1=next_time,
                            y1=end_val,
                            t2=next2_time,
                            y2=next2_val,
                        )

                    if pd.isna(interpolated_val):
                        interpolated_val = _linear_interpolate(
                            insert_time=insert_time,
                            t0=current_time,
                            y0=start_val,
                            t1=next_time,
                            y1=end_val,
                        )

                new_row[column_name] = interpolated_val

            interpolated_rows.append(new_row)
            inserted_seconds += precision_seconds

    if interpolated_rows:
        interpolated_df: CanonicalDataFrame = pd.DataFrame(interpolated_rows, columns=working_df.columns)
        combined_df = pd.concat([working_df, interpolated_df], ignore_index=True)
        output_df: CanonicalDataFrame = combined_df.sort_values(by=time_col).reset_index(drop=True)
    else:
        logging.warning("No rows were interpolated.")
        output_df: CanonicalDataFrame = working_df.reset_index(drop=True)

    check_df(output_df)

    logging.info(
        "Interpolation completed using method {!r}. Inserted {} rows.".format(
            method,
            len(interpolated_rows),
        )
    )

    return output_df


def _linear_interpolate(
    insert_time: pd.Timestamp,
    t0: pd.Timestamp,
    y0: float,
    t1: pd.Timestamp,
    y1: float,
) -> float:
    if pd.isna(y0) or pd.isna(y1):
        return pd.NA

    total_seconds = (t1 - t0).total_seconds()
    if total_seconds == 0:
        return pd.NA

    alpha = (insert_time - t0).total_seconds() / total_seconds
    return y0 + (y1 - y0) * alpha


def _quadratic_interpolate(
    insert_time: pd.Timestamp,
    t0: pd.Timestamp,
    y0: float,
    t1: pd.Timestamp,
    y1: float,
    t2: pd.Timestamp,
    y2: float,
) -> float:
    if pd.isna(y0) or pd.isna(y1) or pd.isna(y2):
        return pd.NA

    x0 = 0.0
    x1 = (t1 - t0).total_seconds()
    x2 = (t2 - t0).total_seconds()
    x = (insert_time - t0).total_seconds()

    if x0 == x1 or x0 == x2 or x1 == x2:
        return pd.NA

    return (
        y0 * (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2))
        + y1 * (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2))
        + y2 * (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1))
    )
