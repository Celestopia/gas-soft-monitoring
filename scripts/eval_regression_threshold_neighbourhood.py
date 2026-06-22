"""Analyze range-specific regression errors from prediction CSV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute range-specific RMSE and severe threshold-crossing error "
            "ratios from normal KFold test regression prediction CSV files."
        )
    )
    parser.add_argument(
        "--experiment_dir",
        required=True,
        type=Path,
        help="Experiment output directory containing fold_* prediction folders.",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Target variable name. The script expects <target>_true and <target>_pred columns.",
    )
    parser.add_argument(
        "--low",
        required=True,
        type=float,
        help="Lower bound used for range RMSE and severe error definitions.",
    )
    parser.add_argument(
        "--high",
        required=True,
        type=float,
        help="Upper bound used for range RMSE and severe error definitions.",
    )
    return parser.parse_args()


def _discover_fold_prediction_files(experiment_dir: Path) -> list[tuple[str, list[Path]]]:
    prediction_dir_name = "test_predictions"
    fold_groups: list[tuple[str, list[Path]]] = []

    for fold_dir in sorted(experiment_dir.glob("fold_*")):
        if not fold_dir.is_dir():
            continue
        prediction_dir = fold_dir / prediction_dir_name
        prediction_files = sorted(prediction_dir.glob("segment_*.csv"))
        if prediction_files:
            fold_groups.append((fold_dir.name, prediction_files))

    if not fold_groups:
        raise FileNotFoundError(
            "No prediction files were found under {} for layout fold_*/{}/segment_*.csv.".format(
                experiment_dir,
                prediction_dir_name,
            )
        )

    return fold_groups


def _load_valid_prediction_values(
    prediction_files: list[Path],
    target: str,
    group_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    true_column = "{}_true".format(target)
    pred_column = "{}_pred".format(target)
    true_arrays = []
    pred_arrays = []

    for prediction_file in prediction_files:
        frame = pd.read_csv(prediction_file)
        missing_columns = [column for column in [true_column, pred_column] if column not in frame.columns]
        if missing_columns:
            raise ValueError(
                "Prediction file {} is missing required columns: {}.".format(
                    prediction_file,
                    missing_columns,
                )
            )

        true_values = frame[true_column].to_numpy(dtype=float)
        pred_values = frame[pred_column].to_numpy(dtype=float)
        valid_mask = np.isfinite(true_values) & np.isfinite(pred_values)
        if bool(valid_mask.any()):
            true_arrays.append(true_values[valid_mask])
            pred_arrays.append(pred_values[valid_mask])

    if not true_arrays:
        raise ValueError(
            "No valid finite rows were found for group {} and target {}.".format(
                group_name,
                target,
            )
        )

    return np.concatenate(true_arrays, axis=0), np.concatenate(pred_arrays, axis=0)


def _calculate_range_error_statistics(
    true_values: np.ndarray,
    pred_values: np.ndarray,
    low: float,
    high: float,
    prediction_file_count: int,
) -> dict[str, Any]:
    sample_count = int(true_values.shape[0])
    if sample_count <= 0:
        raise ValueError("At least one valid sample is required to compute range error statistics.")

    in_range_mask = (true_values >= low) & (true_values <= high)
    in_range_count = int(np.sum(in_range_mask))
    if in_range_count > 0:
        residual = pred_values[in_range_mask] - true_values[in_range_mask]
        in_range_rmse = float(np.sqrt(np.mean(residual**2)))
        in_range_mae = float(np.mean(np.abs(residual)))
    else:
        in_range_rmse = None
        in_range_mae = None

    severe_overestimation_mask = (true_values < low) & (pred_values > high)
    severe_underestimation_mask = (true_values > high) & (pred_values < low)
    severe_overestimation_count = int(np.sum(severe_overestimation_mask))
    severe_underestimation_count = int(np.sum(severe_underestimation_mask))

    return {
        "range_rmse": in_range_rmse,
        "range_mae": in_range_mae,
        "range_sample_count": in_range_count,
        "range_sample_count_ratio": float(in_range_count / sample_count),
        "severe_overestimation_ratio": float(severe_overestimation_count / sample_count),
        "severe_underestimation_ratio": float(severe_underestimation_count / sample_count),
        "severe_overestimation_count": severe_overestimation_count,
        "severe_underestimation_count": severe_underestimation_count,
        "below_low_true_count": int(np.sum(true_values < low)),
        "above_high_true_count": int(np.sum(true_values > high)),
        "sample_count": sample_count,
        "prediction_file_count": int(prediction_file_count),
    }


def eval_regression_threshold_neighbourhood(
    experiment_dir: Path,
    target: str,
    low: float,
    high: float,
) -> dict[str, Any]:
    if low >= high:
        raise ValueError("`low` must be smaller than `high`, but got low={} and high={}.".format(low, high))

    fold_groups = _discover_fold_prediction_files(experiment_dir)
    group_summaries = []
    overall_true_arrays = []
    overall_pred_arrays = []
    overall_file_count = 0

    for group_name, prediction_files in fold_groups:
        true_values, pred_values = _load_valid_prediction_values(prediction_files, target, group_name)
        statistics = _calculate_range_error_statistics(
            true_values=true_values,
            pred_values=pred_values,
            low=low,
            high=high,
            prediction_file_count=len(prediction_files),
        )
        group_summaries.append(
            {
                "group": group_name,
                **statistics,
            }
        )
        overall_true_arrays.append(true_values)
        overall_pred_arrays.append(pred_values)
        overall_file_count += len(prediction_files)

    if not overall_true_arrays:
        raise ValueError("No valid finite rows were found for the requested experiment output.")

    overall_true = np.concatenate(overall_true_arrays, axis=0)
    overall_pred = np.concatenate(overall_pred_arrays, axis=0)
    overall_statistics = _calculate_range_error_statistics(
        true_values=overall_true,
        pred_values=overall_pred,
        low=low,
        high=high,
        prediction_file_count=overall_file_count,
    )

    return {
        "experiment_dir": str(experiment_dir),
        "target": target,
        "low": float(low),
        "high": float(high),
        "groups": group_summaries,
        "overall": overall_statistics,
    }


def _format_number_for_filename(value: float) -> str:
    return "{:.12g}".format(float(value)).replace("-", "neg").replace(".", "p")


def main() -> None:
    args = _parse_args()
    summary = eval_regression_threshold_neighbourhood(
        experiment_dir=args.experiment_dir,
        target=args.target,
        low=args.low,
        high=args.high,
    )

    output_dir = args.experiment_dir / "post_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "range_errors_{}_low_{}_high_{}.json".format(
        args.target,
        _format_number_for_filename(args.low),
        _format_number_for_filename(args.high),
    )
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    overall = summary["overall"]
    print("Saved range error statistics to {}".format(output_path))
    print(
        "overall: range_rmse={}, range_mae={}, severe_overestimation_ratio={:.6f}, "
        "severe_underestimation_ratio={:.6f}, sample_count={}".format(
            overall["range_rmse"],
            overall["range_mae"],
            overall["severe_overestimation_ratio"],
            overall["severe_underestimation_ratio"],
            overall["sample_count"],
        )
    )


if __name__ == "__main__":
    main()
