"""Analyze threshold-based classification behavior from regression predictions."""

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
            "Compute classification statistics by thresholding normal KFold "
            "test regression prediction CSV files."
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
        "--threshold",
        required=True,
        type=float,
        help="Threshold used to convert regression values to binary labels.",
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


def _calculate_classification_statistics(
    true_values: np.ndarray,
    pred_values: np.ndarray,
    threshold: float,
    prediction_file_count: int,
) -> dict[str, Any]:
    true_labels = true_values > threshold
    pred_labels = pred_values > threshold

    true_positive = int(np.sum(true_labels & pred_labels))
    false_positive = int(np.sum(~true_labels & pred_labels))
    true_negative = int(np.sum(~true_labels & ~pred_labels))
    false_negative = int(np.sum(true_labels & ~pred_labels))
    positive_count = int(np.sum(true_labels))
    negative_count = int(np.sum(~true_labels))

    sample_count = int(true_labels.shape[0])
    if sample_count <= 0:
        raise ValueError("At least one valid sample is required to compute classification statistics.")

    accuracy = (true_positive + true_negative) / sample_count
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    specificity = true_negative / max(true_negative + false_positive, 1)
    f1 = 0.0 if precision + recall <= 0.0 else 2.0 * precision * recall / (precision + recall)

    return {
        "f1": float(f1),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "positive_rate_true": float(np.mean(true_labels)),
        "positive_rate_pred": float(np.mean(pred_labels)),
        "tp": true_positive,
        "fp": false_positive,
        "tn": true_negative,
        "fn": false_negative,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "sample_count": sample_count,
        "prediction_file_count": int(prediction_file_count),
    }


def eval_regressor_as_classifier(
    experiment_dir: Path,
    target: str,
    threshold: float,
) -> dict[str, Any]:
    fold_groups = _discover_fold_prediction_files(experiment_dir)
    group_summaries = []
    overall_true_arrays = []
    overall_pred_arrays = []
    overall_file_count = 0

    for group_name, prediction_files in fold_groups:
        true_values, pred_values = _load_valid_prediction_values(prediction_files, target, group_name)
        statistics = _calculate_classification_statistics(
            true_values=true_values,
            pred_values=pred_values,
            threshold=threshold,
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
    overall_statistics = _calculate_classification_statistics(
        true_values=overall_true,
        pred_values=overall_pred,
        threshold=threshold,
        prediction_file_count=overall_file_count,
    )

    return {
        "experiment_dir": str(experiment_dir),
        "target": target,
        "threshold": float(threshold),
        "groups": group_summaries,
        "overall": overall_statistics,
    }


def main() -> None:
    args = _parse_args()
    summary = eval_regressor_as_classifier(
        experiment_dir=args.experiment_dir,
        target=args.target,
        threshold=args.threshold,
    )

    output_dir = args.experiment_dir / "post_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "classification_from_regression_{}.json".format(
        args.target,
    )
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    overall = summary["overall"]
    print("Saved classification statistics to {}".format(output_path))
    print(
        "overall: f1={:.6f}, accuracy={:.6f}, precision={:.6f}, recall={:.6f}, "
        "positive_count={}, negative_count={}, sample_count={}".format(
            overall["f1"],
            overall["accuracy"],
            overall["precision"],
            overall["recall"],
            overall["positive_count"],
            overall["negative_count"],
            overall["sample_count"],
        )
    )


if __name__ == "__main__":
    main()
