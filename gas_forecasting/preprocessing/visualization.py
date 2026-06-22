"""Visualization helpers for preprocessing pipeline outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_preprocessing_visualizations(
    raw_combined_df: pd.DataFrame,
    processed_segments: list[pd.DataFrame],
    output_dir: str | Path,
) -> None:
    """Save raw-vs-processed time-series figures for all processed segments."""
    if not isinstance(raw_combined_df, pd.DataFrame) or raw_combined_df.empty:
        raise ValueError("`raw_combined_df` must be a non-empty pandas DataFrame.")
    if not isinstance(processed_segments, list) or not processed_segments:
        raise ValueError("`processed_segments` must be a non-empty list of pandas DataFrames.")

    output_dir = Path(output_dir)
    raw_time_column = raw_combined_df.columns[0]
    variable_names = [
        variable_name
        for variable_name in processed_segments[0].columns[1:]
        if variable_name in raw_combined_df.columns
    ]

    for segment_index, processed_segment in enumerate(processed_segments, start=1):
        if not isinstance(processed_segment, pd.DataFrame) or processed_segment.empty:
            raise ValueError("Every processed segment must be a non-empty pandas DataFrame.")

        processed_time_column = processed_segment.columns[0]
        processed_start_time = processed_segment.iloc[0, 0]
        processed_end_time = processed_segment.iloc[-1, 0]
        raw_time_mask = (
            (raw_combined_df[raw_time_column] >= processed_start_time)
            & (raw_combined_df[raw_time_column] <= processed_end_time)
        )
        raw_segment_in_window = raw_combined_df.loc[raw_time_mask, :]

        for variable_name in variable_names:
            if variable_name not in processed_segment.columns:
                continue

            variable_dir = output_dir / _safe_name(variable_name)
            variable_dir.mkdir(parents=True, exist_ok=True)

            figure, axis = plt.subplots(figsize=(12, 5))
            if not raw_segment_in_window.empty:
                axis.plot(
                    raw_segment_in_window[raw_time_column],
                    raw_segment_in_window[variable_name],
                    color="blue",
                    linewidth=1.2,
                    alpha=0.5,
                    label="raw",
                )
            axis.plot(
                processed_segment[processed_time_column],
                processed_segment[variable_name],
                color="red",
                linewidth=1.5,
                alpha=0.8,
                label="processed",
            )

            locator = mdates.AutoDateLocator()
            formatter = mdates.ConciseDateFormatter(locator)
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(formatter)
            axis.set_xlabel("Time")
            axis.set_ylabel(str(variable_name))
            axis.set_title(
                "Preprocessing | {} | Segment {:03d} | Sample Count={}".format(
                    variable_name,
                    segment_index,
                    len(processed_segment),
                )
            )
            axis.grid(True, alpha=0.3)
            axis.legend(loc="best")
            figure.autofmt_xdate()
            figure.tight_layout()
            figure.savefig(variable_dir / "segment_{:03d}.png".format(segment_index), dpi=150)
            plt.close(figure)


def save_preprocessing_histograms(
    frame: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Save density histogram figures and source tables for one data frame."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("`frame` must be a non-empty pandas DataFrame.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for variable_name in frame.columns[1:]:
        series = pd.to_numeric(frame[variable_name], errors="coerce")
        values = series[np.isfinite(series)].to_numpy(dtype=float)
        if len(values) == 0:
            continue

        counts, bin_edges = np.histogram(values, bins=50, density=False)
        densities, _ = np.histogram(values, bins=bin_edges, density=True)
        output_stem = "{}_histogram".format(_safe_name(variable_name))
        histogram_frame = pd.DataFrame(
            {
                "bin_left": bin_edges[:-1],
                "bin_right": bin_edges[1:],
                "count": counts,
                "density": densities,
            }
        )
        histogram_frame.to_csv(output_dir / "{}.csv".format(output_stem), index=False)

        figure, axis = plt.subplots(figsize=(10, 5))
        axis.hist(
            values,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            color="blue",
        )
        axis.set_xlabel(str(variable_name))
        axis.set_ylabel("Density")
        axis.set_title(
            "{} | Samples={}".format(
                variable_name,
                len(values),
            )
        )
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(
            output_dir / "{}.png".format(output_stem),
            dpi=150,
        )
        plt.close(figure)


def save_preprocessing_heatmap(
    matrix: pd.DataFrame,
    output_path: str | Path,
    title: str,
    colorbar_label: str,
    vmin: float | None,
    vmax: float | None,
    cmap: str,
) -> None:
    """Save one preprocessing relationship matrix as a heatmap image and CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_index_label = matrix.index.name if matrix.index.name is not None else "input_variable"
    matrix.to_csv(output_path.with_suffix(".csv"), index_label=csv_index_label)

    figure_width = max(8.0, 1.1 * len(matrix.columns) + 4.0)
    figure_height = max(6.0, 0.35 * len(matrix.index) + 2.0)
    figure, axis = plt.subplots(figsize=(figure_width, figure_height))
    values = matrix.to_numpy(dtype=float)
    image = axis.imshow(
        np.ma.masked_invalid(values),
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    axis.set_xticks(np.arange(len(matrix.columns)))
    axis.set_xticklabels(matrix.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(matrix.index)))
    axis.set_yticklabels(matrix.index)
    axis.set_title(title)

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            label = "nan" if not np.isfinite(value) else "{:.3f}".format(value)
            axis.text(column_index, row_index, label, ha="center", va="center", fontsize=8)

    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label(colorbar_label)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _safe_name(value: str) -> str:
    """Convert one label to a lowercase filesystem-safe directory name."""
    safe_characters = []
    for character in str(value).lower():
        if character.isalnum() or character in {" ", "-", "_"}:
            safe_characters.append(character)
        else:
            safe_characters.append("_")
    return "".join(safe_characters).strip().replace(" ", "_")
