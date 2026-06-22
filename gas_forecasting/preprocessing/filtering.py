import logging

from . import CanonicalDataFrame, check_df


def filter_startup_rows(
    df: CanonicalDataFrame,
    min_rows: int,
    startup_rows_to_remove: int,
) -> CanonicalDataFrame | None:
    """Filter a single time segment dataframe.

    This function applies two sequential checks:
    1. Verify that the total data row count is greater than ``min_rows``.
        If not, return None (discard the dataframe).
    2. If the row count meets the threshold, remove the first
        ``startup_rows_to_remove`` rows. This is to mitigate startup
        instability in the time segment.

    Args:
        df (CanonicalDataFrame): The canonical dataframe to be filtered.
        min_rows (int): The minimum number of rows required.
        startup_rows_to_remove (int): The number of rows to remove from the start of the dataframe.

    Returns:
        filtered_df (CanonicalDataFrame): The filtered dataframe, or None if the dataframe does not meet
            the minimum row count requirement.
    """
    if not (min_rows > 0 and isinstance(min_rows, int)):
        raise ValueError("`min_rows` must be a positive integer, but got {!r}.".format(min_rows))
    if not (startup_rows_to_remove > 0 and isinstance(startup_rows_to_remove, int)):
        raise ValueError(
            "`startup_rows_to_remove` must be a positive integer, but got {!r}.".format(
                startup_rows_to_remove
            )
        )
    if startup_rows_to_remove >= min_rows:
        raise ValueError(
            "The `startup_rows_to_remove` should be less than the `min_rows`, "
            "but got {!r} >= {!r}.".format(startup_rows_to_remove, min_rows)
        )
    check_df(df)
    
    data_row_count = len(df)
    
    # If the data row count is less than the minimum threshold, skip processing and return.
    if data_row_count < min_rows:
        logging.info(
            "Skipping the current DataFrame. Data row count ({}) is less than the minimum threshold ({}).".format(
                data_row_count,
                min_rows,
            )
        )
        return None

    # Remove the first `startup_rows_to_remove` rows.
    filtered_df: CanonicalDataFrame = df.iloc[startup_rows_to_remove:].copy().reset_index(drop=True)

    return filtered_df


def filter_repetitive_time(df: CanonicalDataFrame) -> CanonicalDataFrame:
    """Drop rows with duplicate timestamps in the input dataframe.

    Args:
        df (CanonicalDataFrame): Input canonical dataframe.

    Returns:
        df (CanonicalDataFrame): A new dataframe with deduplicated timestamps.
    """
    check_df(df)

    # The duplicate timestamps (excluding the first occurrence) are labeled as False,
    # and the first occurrence is labeled as True.
    keep_mask = ~df.iloc[:, 0].duplicated(keep="first")
    if not keep_mask.all():
        logging.warning("Dropping {} duplicate timestamps.".format(sum(~keep_mask)))

    output_df: CanonicalDataFrame = df.loc[keep_mask, :].reset_index(drop=True)
    return output_df


def filter_segment_with_extreme_values(
    df: CanonicalDataFrame,
    targets: dict[str, float],
) -> CanonicalDataFrame | None:
    """Filter one segment by per-variable value upper bounds.

    This function checks whether each configured variable contains any value
    above its configured upper bound. If any variable exceeds its threshold, the
    segment is rejected. Otherwise, the segment is returned unchanged.

    Args:
        df (CanonicalDataFrame): Input canonical dataframe.
        targets (dict[str, float]): Dictionary mapping variable names to their
            maximum allowed values. Keys must be valid column names in ``df``.
            Values must be positive numbers.

    Returns:
        df (CanonicalDataFrame | None): The original input dataframe if all
            configured variables stay within their upper bounds, or None if any
            configured variable exceeds its threshold.
    """
    if not isinstance(targets, dict) or not targets:
        raise ValueError("`targets` must be a non-empty dictionary.")
    check_df(df)

    for var_name, upper_bound in targets.items():
        if not isinstance(var_name, str) or not var_name:
            raise ValueError("Every key in `targets` must be a non-empty string.")
        if var_name not in df.columns:
            raise ValueError("Variable name {!r} is not found in the dataframe.".format(var_name))
        if not isinstance(upper_bound, (int, float)) or upper_bound <= 0:
            raise ValueError(
                "Every value in `targets` must be a positive number, but got {!r}.".format(
                    upper_bound
                )
            )

        max_value = float(df[var_name].max())
        if max_value > float(upper_bound):
            logging.info(
                "Skipping the current DataFrame. Variable {!r} has maximum value {:.6f}, "
                "which is greater than the maximum allowed value {:.6f}.".format(
                    var_name,
                    max_value,
                    float(upper_bound),
                )
            )
            return None

    return df


def filter_unstable_segment(
    df: CanonicalDataFrame,
    targets: dict[str, float],
) -> CanonicalDataFrame | None:
    """Filter one segment by per-variable mean absolute adjacent differences.

    This function checks whether each variable in ``targets`` exhibits excessive
    volatility. For each variable, the mean absolute adjacent difference (MAAD)
    is computed as the average of absolute differences between consecutive values.
    If any variable's MAAD exceeds its threshold, the segment is rejected (return
    None). Otherwise, the segment is returned with reset indices.

    Args:
        df (CanonicalDataFrame): Input canonical dataframe.
        targets (dict[str, float]): Dictionary mapping variable names to their
            maximum allowed mean absolute adjacent differences. Keys must be valid
            column names in ``df``. Values must be positive numbers.

    Returns:
        df (CanonicalDataFrame | None): The original input dataframe if all
            variables meet stability criteria, or None if any variable exceeds its
            volatility threshold.
    """
    if not isinstance(targets, dict) or not targets:
        raise ValueError("`targets` must be a non-empty dictionary.")
    check_df(df)

    for var_name, max_mean_absolute_difference in targets.items():
        if not isinstance(var_name, str) or not var_name:
            raise ValueError("Every key in `targets` must be a non-empty string.")
        if var_name not in df.columns:
            raise ValueError("Variable name {!r} is not found in the dataframe.".format(var_name))
        if not isinstance(max_mean_absolute_difference, (int, float)) or max_mean_absolute_difference <= 0:
            raise ValueError(
                "Every value in `targets` must be a positive number, but got {!r}.".format(
                    max_mean_absolute_difference
                )
            )

        mean_absolute_difference = float(df[var_name].diff().abs().mean())
        if mean_absolute_difference > max_mean_absolute_difference:
            logging.info(
                "Skipping the current DataFrame. Variable {!r} has mean absolute difference {:.6f}, "
                "which is greater than the maximum allowed value {:.6f}.".format(
                    var_name,
                    mean_absolute_difference,
                    float(max_mean_absolute_difference),
                )
            )
            return None

    return df
