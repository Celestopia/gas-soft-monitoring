import logging

import pandas as pd

from . import CanonicalDataFrame, check_df


def split_dataframe_by_continuous_time(
    df: CanonicalDataFrame,
    time_interval_threshold: int,
) -> list[CanonicalDataFrame]:
    """Split a dataframe with time-series data into multiple continuous time segments.

    The function scans the dataframe row by row. Whenever the time gap between
    two adjacent rows exceeds ``time_interval_threshold`` seconds, the current
    segment ends and a new segment is started.

    Args:
        df (CanonicalDataFrame): The canonical dataframe to split.
        time_interval_threshold (int): Maximum allowed gap, in seconds, between two
            adjacent rows for them to remain in the same segment. Any larger gap
            starts a new segment.
    
    Returns:
        out (list): A list of CanonicalDataFrame objects, each representing one continuous time segment.
    """
    if not isinstance(time_interval_threshold, int) or time_interval_threshold <= 0:
        raise ValueError("`time_interval_threshold` must be a positive integer, but got {!r}.".format(time_interval_threshold))
    check_df(df)

    # Scan the data rows and group them into segments based on time gap.
    segments: list[list[int]] = [] # List of lists of row indices in each segment.
    current_segment_indices: list[int] = [] # List of row indices in current segment.
    previous_time: pd.Timestamp | None = None

    for row_index in range(len(df)):
        current_time: pd.Timestamp = df.iloc[row_index, 0]

        # Handle the first row case by initializing previous_time and starting the first segment.
        if previous_time is None:
            current_segment_indices.append(row_index)
            previous_time = current_time
            continue

        time_diff: float = (current_time - previous_time).total_seconds()

        if time_diff > time_interval_threshold:
            segments.append(current_segment_indices) # Append the current segment to the list of segments.
            current_segment_indices = [row_index] # End the current segment and create a new segment starting with the current row.
        else:
            current_segment_indices.append(row_index)

        previous_time = current_time

    # Append the last segment to the list of segments, if any.
    if current_segment_indices:
        segments.append(current_segment_indices)

    # Build the output dataframes for each segment.
    output_dataframes: list[CanonicalDataFrame] = []

    for segment_indices in segments:
        segment_df: CanonicalDataFrame = df.iloc[segment_indices, :].copy().reset_index(drop=True)
        check_df(segment_df)
        output_dataframes.append(segment_df)

    logging.info("Time splitting completed. Generated {} segments.".format(len(output_dataframes)))
    
    return output_dataframes


def split_dataframe_by_max_length(
    df: pd.DataFrame,
    max_segment_length: int,
) -> list[pd.DataFrame]:
    """Split one dataframe into sub-segments whose row counts do not exceed a maximum.

    If the dataframe has no more rows than ``max_segment_length``, it is returned
    unchanged. Otherwise, the dataframe is evenly split into multiple
    sub-segments such that each segment has at most ``max_segment_length`` rows.

    Args:
        df (pd.DataFrame): The dataframe to split.
        max_segment_length (int): Maximum allowed row count for one output segment.

    Returns:
        out (list): A list of pandas DataFrames whose lengths are no greater than
            ``max_segment_length``.
    """
    if not isinstance(max_segment_length, int) or max_segment_length <= 0:
        raise ValueError("`max_segment_length` must be a positive integer, but got {!r}.".format(max_segment_length))

    current_segment_length = len(df)
    if current_segment_length <= max_segment_length:
        return [df]

    output_dataframes: list[pd.DataFrame] = []
    split_count = (current_segment_length + max_segment_length - 1) // max_segment_length
    split_segment_length = (current_segment_length + split_count - 1) // split_count
    start_index = 0

    while start_index < current_segment_length:
        end_index = min(start_index + split_segment_length, current_segment_length)
        split_segment_df: pd.DataFrame = df.iloc[start_index:end_index, :].copy().reset_index(drop=True)
        output_dataframes.append(split_segment_df)
        start_index = end_index

    logging.info(
        "Split one processed segment of length {} into {} sub-segments.".format(
            current_segment_length,
            len(output_dataframes),
        )
    )

    return output_dataframes
