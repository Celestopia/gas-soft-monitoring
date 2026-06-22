"""Analyze confidence interval coverage from uncertainty prediction CSV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute empirical confidence interval coverage from regression "
            "uncertainty prediction CSV files."
        )
    )
    parser.add_argument(
        "--experiment_dir",
        required=True,
        type=Path,
        help="Experiment output directory containing fold_* or ensemble prediction folders.",
    )
    parser.add_argument(
        "--interval",
        required=True,
        action="append",
        nargs=2,
        type=float,
        metavar=("LOWER", "UPPER"),
        help="Prediction interval quantile bounds, e.g. --interval 0.005 0.995. Can be repeated.",
    )
    return parser.parse_args()


def _discover_prediction_files(experiment_dir: Path) -> list[tuple[str, list[Path]]]:
    prediction_dir_name = "test_predictions"
    groups: list[tuple[str, list[Path]]] = []

    for fold_dir in sorted(experiment_dir.glob("fold_*")):
        if not fold_dir.is_dir():
            continue
        prediction_files = sorted((fold_dir / prediction_dir_name).glob("segment_*.csv"))
        if prediction_files:
            groups.append((fold_dir.name, prediction_files))

    ensemble_prediction_files = sorted((experiment_dir / "ensemble" / prediction_dir_name).glob("segment_*.csv"))
    if ensemble_prediction_files:
        groups.append(("ensemble", ensemble_prediction_files))

    if not groups:
        raise FileNotFoundError(
            "No prediction files were found under {} for layouts "
            "fold_*/{}/segment_*.csv or ensemble/{}/segment_*.csv.".format(
                experiment_dir,
                prediction_dir_name,
                prediction_dir_name,
            )
        )

    return groups


def _validate_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    validated_intervals = []
    for lower, upper in intervals:
        if not 0.0 < lower < upper < 1.0:
            raise ValueError(
                "Interval bounds must satisfy 0.0 < lower < upper < 1.0, "
                "but got lower={} and upper={}.".format(lower, upper)
            )
        validated_intervals.append((float(lower), float(upper)))
    return validated_intervals


def _infer_uncertainty_targets(prediction_file: Path) -> list[str]:
    frame = pd.read_csv(prediction_file, nrows=0)
    targets = []
    for column_name in frame.columns:
        if not column_name.endswith("_std"):
            continue
        target_name = column_name[:-4]
        required_columns = [
            "{}_true".format(target_name),
            "{}_pred".format(target_name),
            "{}_std".format(target_name),
        ]
        if all(required_column in frame.columns for required_column in required_columns):
            targets.append(target_name)

    if not targets:
        raise ValueError(
            "No uncertainty targets were found in {}. Expected columns like "
            "<target>_true, <target>_pred, and <target>_std.".format(prediction_file)
        )

    return targets


def _load_valid_uncertainty_values(
    prediction_files: list[Path],
    target: str,
    group_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    true_column = "{}_true".format(target)
    pred_column = "{}_pred".format(target)
    std_column = "{}_std".format(target)
    true_arrays = []
    pred_arrays = []
    std_arrays = []

    for prediction_file in prediction_files:
        frame = pd.read_csv(prediction_file)
        missing_columns = [
            column_name
            for column_name in [true_column, pred_column, std_column]
            if column_name not in frame.columns
        ]
        if missing_columns:
            raise ValueError(
                "Prediction file {} is missing required columns for target {}: {}.".format(
                    prediction_file,
                    target,
                    missing_columns,
                )
            )

        true_values = frame[true_column].to_numpy(dtype=float)
        pred_values = frame[pred_column].to_numpy(dtype=float)
        std_values = frame[std_column].to_numpy(dtype=float)
        finite_std = std_values[np.isfinite(std_values)]
        if finite_std.size > 0 and bool(np.any(finite_std < 0.0)):
            raise ValueError(
                "Prediction file {} contains negative finite predictive std values for target {}.".format(
                    prediction_file,
                    target,
                )
            )

        valid_mask = np.isfinite(true_values) & np.isfinite(pred_values) & np.isfinite(std_values)
        if bool(valid_mask.any()):
            true_arrays.append(true_values[valid_mask])
            pred_arrays.append(pred_values[valid_mask])
            std_arrays.append(std_values[valid_mask])

    if not true_arrays:
        raise ValueError(
            "No valid finite uncertainty rows were found for group {} and target {}.".format(
                group_name,
                target,
            )
        )

    return (
        np.concatenate(true_arrays, axis=0),
        np.concatenate(pred_arrays, axis=0),
        np.concatenate(std_arrays, axis=0),
    )


def _format_interval_key(lower: float, upper: float) -> str:
    return "{:.12g}_{:.12g}".format(float(lower), float(upper)).replace("-", "neg").replace(".", "p")


def _calculate_interval_statistics(
    true_values: np.ndarray,
    pred_values: np.ndarray,
    std_values: np.ndarray,
    lower_quantile: float,
    upper_quantile: float,
    prediction_file_count: int,
) -> dict[str, Any]:
    sample_count = int(true_values.shape[0])
    if sample_count <= 0:
        raise ValueError("At least one valid sample is required to compute interval coverage.")

    normal_dist = NormalDist()
    z_lower = normal_dist.inv_cdf(lower_quantile)
    z_upper = normal_dist.inv_cdf(upper_quantile)
    lower_bound = pred_values + z_lower * std_values
    upper_bound = pred_values + z_upper * std_values
    covered = (true_values >= lower_bound) & (true_values <= upper_bound)
    interval_width = upper_bound - lower_bound
    covered_count = int(np.sum(covered))

    return {
        "coverage": float(covered_count / sample_count),
        "sample_count": sample_count,
        "covered_count": covered_count,
        "average_interval_width": float(np.mean(interval_width)),
        "prediction_file_count": int(prediction_file_count),
    }


def _calculate_target_interval_statistics(
    true_values: np.ndarray,
    pred_values: np.ndarray,
    std_values: np.ndarray,
    intervals: list[tuple[float, float]],
    prediction_file_count: int,
) -> dict[str, dict[str, Any]]:
    statistics = {}
    for lower_quantile, upper_quantile in intervals:
        statistics[_format_interval_key(lower_quantile, upper_quantile)] = _calculate_interval_statistics(
            true_values=true_values,
            pred_values=pred_values,
            std_values=std_values,
            lower_quantile=lower_quantile,
            upper_quantile=upper_quantile,
            prediction_file_count=prediction_file_count,
        )
    return statistics


def eval_interval_coverage(
    experiment_dir: Path,
    intervals: list[tuple[float, float]],
) -> dict[str, Any]:
    intervals = _validate_intervals(intervals)
    groups = _discover_prediction_files(experiment_dir)
    targets = _infer_uncertainty_targets(groups[0][1][0])

    group_summaries = []
    overall_values = {
        target: {
            "true": [],
            "pred": [],
            "std": [],
            "prediction_file_count": 0,
        }
        for target in targets
    }

    for group_name, prediction_files in groups:
        target_summaries = {}
        for target in targets:
            true_values, pred_values, std_values = _load_valid_uncertainty_values(
                prediction_files=prediction_files,
                target=target,
                group_name=group_name,
            )
            target_summaries[target] = _calculate_target_interval_statistics(
                true_values=true_values,
                pred_values=pred_values,
                std_values=std_values,
                intervals=intervals,
                prediction_file_count=len(prediction_files),
            )
            overall_values[target]["true"].append(true_values)
            overall_values[target]["pred"].append(pred_values)
            overall_values[target]["std"].append(std_values)
            overall_values[target]["prediction_file_count"] += len(prediction_files)

        group_summaries.append(
            {
                "group": group_name,
                "targets": target_summaries,
            }
        )

    overall_summary = {}
    for target in targets:
        true_values = np.concatenate(overall_values[target]["true"], axis=0)
        pred_values = np.concatenate(overall_values[target]["pred"], axis=0)
        std_values = np.concatenate(overall_values[target]["std"], axis=0)
        overall_summary[target] = _calculate_target_interval_statistics(
            true_values=true_values,
            pred_values=pred_values,
            std_values=std_values,
            intervals=intervals,
            prediction_file_count=overall_values[target]["prediction_file_count"],
        )

    return {
        "experiment_dir": str(experiment_dir),
        "intervals": [
            {
                "lower": lower,
                "upper": upper,
                "key": _format_interval_key(lower, upper),
            }
            for lower, upper in intervals
        ],
        "targets": targets,
        "groups": group_summaries,
        "overall": overall_summary,
    }


def main() -> None:
    args = _parse_args()
    summary = eval_interval_coverage(
        experiment_dir=args.experiment_dir,
        intervals=[tuple(interval) for interval in args.interval],
    )

    output_dir = args.experiment_dir / "post_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "confidence_interval_coverage.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved confidence interval coverage to {}".format(output_path))
    for target in summary["targets"]:
        interval_parts = []
        for interval in summary["intervals"]:
            stats = summary["overall"][target][interval["key"]]
            interval_parts.append("{}={:.6f}".format(interval["key"], stats["coverage"]))
        print("overall: target={}, {}".format(target, ", ".join(interval_parts)))


if __name__ == "__main__":
    main()
