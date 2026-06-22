import pandas as pd


def clip_outlier(
    df: pd.DataFrame,
    target_ranges: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Clip configured columns to explicit lower and upper bounds.
    
    Args:
        df (pd.DataFrame): The dataframe to be processed.
        target_ranges (dict[str, dict[str, float]]): Mapping from column names
            to clipping bounds. Each value must provide ``upper`` and may
            provide ``lower``. When ``lower`` is omitted, ``0.0`` is used.

    Returns:
        out (pd.DataFrame): Processed dataframe.
    """
    output_df: pd.DataFrame = df.copy()
    
    for var_name, range_spec in target_ranges.items():
        lower_bound = range_spec.get("lower", 0.0)
        upper_bound = range_spec["upper"]

        output_df[var_name] = output_df[var_name].clip(
            lower=float(lower_bound),
            upper=float(upper_bound),
        )
    
    return output_df


def clip_negative_to_zero(
    df: pd.DataFrame,
    target_var_names: list[str]
) -> pd.DataFrame:
    """Set the negative values in the specified columns of the input dataframe to zero.

    Args:
        df (pd.DataFrame): Dataframe to be processed.
        target_var_names (list[str]): List of variable names to be processed.
    
    Returns:
        df (pd.DataFrame): Processed dataframe.
    """
    if not isinstance(target_var_names, list) or not all(
        isinstance(var_name, str) for var_name in target_var_names
    ):
        raise ValueError("`target_var_names` must be a list of strings.")

    output_df: pd.DataFrame = df.copy()

    for var_name in target_var_names:
        if var_name not in output_df.columns:
            raise ValueError("Variable name {!r} is not found in the dataframe.".format(var_name))
        negative_mask = output_df[var_name] < 0
        output_df.loc[negative_mask, var_name] = 0

    return output_df
