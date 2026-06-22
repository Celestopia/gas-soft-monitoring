"""Plot raw target-variable time series figures for continuous segments."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gas_forecasting.preprocessing.data_reading import read_csv_files
from gas_forecasting.preprocessing.filtering import filter_repetitive_time
from gas_forecasting.preprocessing.segmentation import split_dataframe_by_continuous_time


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read raw source CSV files, remove duplicate timestamps, split the "
            "data into continuous time segments, and plot one target variable "
            "separately for each segment."
        )
    )
    parser.add_argument(
        "--raw_data_dir",
        required=True,
        type=Path,
        help="Directory containing raw source CSV files.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=Path,
        help="Directory where the generated figure will be written.",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Target variable name to plot. It must exactly match one raw data column.",
    )
    parser.add_argument(
        "--time_interval_threshold",
        default=30,
        type=int,
        help="Maximum allowed adjacent timestamp gap in seconds before starting a new segment.",
    )
    parser.add_argument(
        "--dpi",
        default=200,
        type=int,
        help="Figure output DPI.",
    )
    return parser.parse_args()


def _configure_matplotlib() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    _configure_matplotlib()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()

    combined_df, metadata = read_csv_files(str(args.raw_data_dir))
    combined_df = filter_repetitive_time(combined_df)

    if args.target not in combined_df.columns:
        raise ValueError(
            "Target variable {!r} is not found in raw data columns: {!r}.".format(
                args.target,
                combined_df.columns.tolist(),
            )
        )

    segments = split_dataframe_by_continuous_time(
        combined_df,
        time_interval_threshold=args.time_interval_threshold,
    )
    if not segments:
        raise ValueError("No continuous time segments were generated from the raw data.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    safe_target = "".join(
        character.lower() if character.isalnum() else "_"
        for character in args.target
    ).strip("_")
    if not safe_target:
        raise ValueError("Target variable {!r} cannot be converted to a valid filename.".format(args.target))

    time_column = combined_df.columns[0]
    unit_map = metadata["variable_unit_map"]
    target_unit = unit_map.get(args.target, "")
    y_label = args.target if not target_unit else "{} ({})".format(args.target, target_unit)

    saved_count = 0
    for segment_index, segment in enumerate(segments, start=1):
        start_time = segment[time_column].iloc[0].strftime("%Y%m%d_%H%M%S")
        end_time = segment[time_column].iloc[-1].strftime("%Y%m%d_%H%M%S")
        output_path = args.output_dir / "{}_raw_timeseries_segment_{:03d}_{}_{}.png".format(
            safe_target,
            segment_index,
            start_time,
            end_time,
        )

        fig, ax = plt.subplots(figsize=(14, 5.5))
        ax.plot(
            segment[time_column],
            segment[args.target],
            linewidth=0.8,
            color="#1f77b4",
            alpha=0.85,
        )
        ax.set_title(
            "原始数据 | {} | 片段 {} | 样本数={}".format(
                args.target,
                segment_index,
                len(segment),
            )
        )
        ax.set_xlabel("Time")
        ax.set_ylabel(y_label)
        locator = mdates.AutoDateLocator()
        formatter = mdates.ConciseDateFormatter(locator)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        ax.grid(True, alpha=0.25)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_path, dpi=args.dpi)
        plt.close(fig)
        saved_count += 1

    logging.info(
        "Saved {} raw {} segment time-series figures under {!r}; rows: {}; segments: {}.".format(
            saved_count,
            args.target,
            str(args.output_dir),
            len(combined_df),
            len(segments),
        )
    )


if __name__ == "__main__":
    main()
