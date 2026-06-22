"""Generate Chinese-labeled prediction plots from saved test prediction CSVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Chinese-labeled time-series prediction plots from regression test prediction CSV files."
    )
    parser.add_argument(
        "--experiment_dir",
        required=True,
        type=Path,
        help=(
            "Experiment output directory containing fold_*/test_predictions/segment_*.csv "
            "or ensemble/test_predictions/segment_*.csv files."
        ),
    )
    return parser.parse_args()


def _configure_matplotlib() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = CHINESE_FONT_CANDIDATES
    plt.rcParams["axes.unicode_minus"] = False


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


def _load_variable_unit_map(experiment_dir: Path) -> dict[str, str]:
    config_path = experiment_dir / "config.yml"
    if not config_path.exists():
        return {}

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        return {}
    data_config = config.get("data")
    if not isinstance(data_config, dict):
        return {}
    cache_dir_value = data_config.get("cache_dir")
    if not cache_dir_value:
        return {}

    cache_dir = Path(str(cache_dir_value))
    candidate_dirs = [cache_dir]
    if not cache_dir.is_absolute():
        candidate_dirs = [Path.cwd() / cache_dir, experiment_dir / cache_dir]

    for candidate_dir in candidate_dirs:
        metadata_path = candidate_dir / "metadata.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        variable_unit_map = metadata.get("variable_unit_map") if isinstance(metadata, dict) else None
        if isinstance(variable_unit_map, dict):
            return {str(name): str(unit) for name, unit in variable_unit_map.items()}

    return {}


def _infer_regression_variables(frame: pd.DataFrame, prediction_file: Path) -> list[str]:
    variables = []
    for column in frame.columns:
        if not column.endswith("_true"):
            continue
        variable_name = column[:-len("_true")]
        if variable_name.endswith("_label"):
            continue
        pred_column = "{}_pred".format(variable_name)
        if pred_column in frame.columns:
            variables.append(variable_name)

    if not variables:
        raise ValueError(
            "No regression prediction columns were found in {}. Expected <variable>_true and <variable>_pred columns.".format(
                prediction_file
            )
        )

    return variables


def _extract_quantile_columns(frame: pd.DataFrame, variable_name: str) -> list[tuple[float, str]]:
    prefix = "{}_q".format(variable_name)
    quantile_columns = []

    for column in frame.columns:
        if not column.startswith(prefix):
            continue
        quantile_label = column[len(prefix):]
        try:
            quantile_value = float(quantile_label.replace("_", "."))
        except ValueError as exc:
            raise ValueError(
                "Could not parse quantile column {!r} for variable {!r}.".format(
                    column,
                    variable_name,
                )
            ) from exc
        quantile_columns.append((quantile_value, column))

    return sorted(quantile_columns, key=lambda item: item[0])


def _validate_quantile_columns(quantile_columns: list[tuple[float, str]], variable_name: str) -> None:
    if not quantile_columns:
        return

    quantile_values = [value for value, _ in quantile_columns]
    if len(quantile_values) % 2 == 0:
        raise ValueError(
            "Quantile columns for variable {!r} must contain an odd number of quantiles, but got {}.".format(
                variable_name,
                len(quantile_values),
            )
        )
    median_position = len(quantile_values) // 2
    if abs(quantile_values[median_position] - 0.5) > 1e-8:
        raise ValueError(
            "Quantile columns for variable {!r} must contain q=0.5 at the center, but got {}.".format(
                variable_name,
                quantile_values,
            )
        )


def _safe_name(value: str) -> str:
    safe_characters = []
    for character in str(value).lower():
        if character.isalnum() or character in {" ", "-", "_"}:
            safe_characters.append(character)
        else:
            safe_characters.append("_")
    return "".join(safe_characters).strip().replace(" ", "_")


def _format_fold_label(fold_name: str) -> str:
    if fold_name == "ensemble":
        return "集成模型"

    prefix = "fold_"
    if fold_name.startswith(prefix):
        fold_number = fold_name[len(prefix):]
        if fold_number.isdigit():
            return "第{}折".format(int(fold_number))
    return fold_name


def _format_segment_label(prediction_file: Path) -> str:
    prefix = "segment_"
    stem = prediction_file.stem
    if stem.startswith(prefix):
        return stem[len(prefix):]
    return stem


def _format_y_label(variable_name: str, variable_unit_map: dict[str, str]) -> str:
    unit_text = variable_unit_map.get(variable_name, "")
    if unit_text:
        return "{}（{}）".format(variable_name, unit_text)
    return variable_name


def _to_float_array(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].to_numpy(dtype=float)


def _plot_variable(
    frame: pd.DataFrame,
    prediction_file: Path,
    output_dir: Path,
    fold_name: str,
    variable_name: str,
    variable_unit_map: dict[str, str],
) -> Path:
    time_values = pd.to_datetime(frame["time"])
    true_values = _to_float_array(frame, "{}_true".format(variable_name))
    pred_values = _to_float_array(frame, "{}_pred".format(variable_name))
    valid_mask = np.isfinite(true_values) & np.isfinite(pred_values)
    sample_count = int(valid_mask.sum())
    rmse = (
        float(np.sqrt(np.mean((pred_values[valid_mask] - true_values[valid_mask])**2)))
        if sample_count > 0
        else float("nan")
    )

    figure, axis = plt.subplots(figsize=(12, 5))
    legend_entries = []

    true_line = axis.plot(time_values, true_values, color="black", linewidth=1.5, label="真实值")[0]
    legend_entries.append(true_line)

    quantile_columns = _extract_quantile_columns(frame, variable_name)
    _validate_quantile_columns(quantile_columns, variable_name)
    if quantile_columns:
        quantile_values = [value for value, _ in quantile_columns]
        median_position = len(quantile_values) // 2
        interval_entries = []

        for band_position in range(median_position):
            lower_position = band_position
            upper_position = len(quantile_values) - 1 - band_position
            lower_quantile, lower_column = quantile_columns[lower_position]
            upper_quantile, upper_column = quantile_columns[upper_position]
            layer_fraction = band_position / max(median_position - 1, 1)
            band_color = plt.cm.Blues(0.30 + 0.45 * layer_fraction)
            band_alpha = 0.14 + 0.12 * layer_fraction
            coverage_percent = 100.0 * (upper_quantile - lower_quantile)

            interval_band = axis.fill_between(
                time_values,
                _to_float_array(frame, lower_column),
                _to_float_array(frame, upper_column),
                color=band_color,
                alpha=band_alpha,
                label="{:.1f}%预测区间 (q={:.3g}-q={:.3g})".format(
                    coverage_percent,
                    lower_quantile,
                    upper_quantile,
                ),
            )
            interval_entries.append(interval_band)

        pred_line = axis.plot(time_values, pred_values, color="blue", linewidth=1.6, label="预测值(q=0.5)")[0]
        legend_entries.append(pred_line)
        legend_entries.extend(reversed(interval_entries))
    else:
        pred_line = axis.plot(time_values, pred_values, color="blue", linewidth=1.5, label="预测值")[0]
        legend_entries.append(pred_line)

    std_column = "{}_std".format(variable_name)
    if std_column in frame.columns:
        std_values = _to_float_array(frame, std_column)
        for sigma_scale, alpha_value in [(3.0, 0.10), (2.0, 0.20), (1.0, 0.40)]:
            lower = pred_values - sigma_scale * std_values
            upper = pred_values + sigma_scale * std_values
            sigma_band = axis.fill_between(
                time_values,
                lower,
                upper,
                alpha=alpha_value,
                label="{}σ预测区间".format(int(sigma_scale)),
            )
            legend_entries.append(sigma_band)

    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(formatter)
    axis.set_xlabel("时间")
    axis.set_ylabel(_format_y_label(variable_name, variable_unit_map))
    axis.set_title(
        "{} | {} | 片段 {} | 样本数={} | RMSE={:.3f}".format(
            variable_name,
            _format_fold_label(fold_name),
            _format_segment_label(prediction_file),
            sample_count,
            rmse,
        )
    )
    axis.grid(True, alpha=0.3)
    axis.legend(handles=legend_entries, loc="best")
    figure.autofmt_xdate()
    figure.tight_layout()

    variable_dir = output_dir / _safe_name(variable_name)
    variable_dir.mkdir(parents=True, exist_ok=True)
    output_path = variable_dir / "{}.png".format(prediction_file.stem)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return output_path


def _plot_prediction_file(
    prediction_file: Path,
    output_dir: Path,
    fold_name: str,
    variable_unit_map: dict[str, str],
) -> list[Path]:
    frame = pd.read_csv(prediction_file)
    if "time" not in frame.columns:
        raise ValueError("Prediction file {} is missing required column 'time'.".format(prediction_file))

    variables = _infer_regression_variables(frame, prediction_file)
    output_paths = []
    for variable_name in variables:
        output_paths.append(
            _plot_variable(
                frame=frame,
                prediction_file=prediction_file,
                output_dir=output_dir,
                fold_name=fold_name,
                variable_name=variable_name,
                variable_unit_map=variable_unit_map,
            )
        )
    return output_paths


def plot_timeseries_prediction_cn(experiment_dir: Path) -> dict[str, Any]:
    experiment_dir = Path(experiment_dir)
    prediction_groups = _discover_prediction_files(experiment_dir)
    variable_unit_map = _load_variable_unit_map(experiment_dir)
    output_root = experiment_dir / "cn_visualization"

    generated_paths = []
    for group_name, prediction_files in prediction_groups:
        group_output_dir = output_root / group_name
        for prediction_file in prediction_files:
            generated_paths.extend(
                _plot_prediction_file(
                    prediction_file=prediction_file,
                    output_dir=group_output_dir,
                    fold_name=group_name,
                    variable_unit_map=variable_unit_map,
                )
            )

    return {
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_root),
        "group_count": len(prediction_groups),
        "prediction_file_count": int(sum(len(files) for _, files in prediction_groups)),
        "image_count": len(generated_paths),
    }


def main() -> None:
    args = _parse_args()
    _configure_matplotlib()
    summary = plot_timeseries_prediction_cn(args.experiment_dir)
    print(
        "Saved {} Chinese prediction plots under {} from {} prediction CSV files in {} groups.".format(
            summary["image_count"],
            summary["output_dir"],
            summary["prediction_file_count"],
            summary["group_count"],
        )
    )


if __name__ == "__main__":
    main()
