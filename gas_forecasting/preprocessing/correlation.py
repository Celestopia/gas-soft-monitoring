"""Correlation and dependence calculations for preprocessing outputs."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_selection import mutual_info_regression


def calculate_pairwise_correlation_matrix(
    relationship_frame: pd.DataFrame,
    input_var_names: list[str],
    output_var_names: list[str],
    method: str,
) -> pd.DataFrame:
    """Calculate one pairwise correlation matrix for selected inputs and outputs."""
    matrix = pd.DataFrame(index=input_var_names, columns=output_var_names, dtype=float)
    for input_var_name in input_var_names:
        for output_var_name in output_var_names:
            matrix.loc[input_var_name, output_var_name] = relationship_frame[input_var_name].corr(
                relationship_frame[output_var_name],
                method=method,
            )
    return matrix


def calculate_mutual_information_matrix(
    relationship_frame: pd.DataFrame,
    input_var_names: list[str],
    output_var_names: list[str],
    random_state: int,
) -> pd.DataFrame:
    """Calculate mutual information scores from selected inputs to each output."""
    feature_values = relationship_frame.loc[:, input_var_names].to_numpy(dtype=float)
    matrix = pd.DataFrame(index=input_var_names, columns=output_var_names, dtype=float)
    for output_var_name in output_var_names:
        target_values = relationship_frame.loc[:, output_var_name].to_numpy(dtype=float)
        scores = mutual_info_regression(
            feature_values,
            target_values,
            discrete_features=False,
            random_state=random_state,
        )
        matrix.loc[:, output_var_name] = scores
    return matrix
