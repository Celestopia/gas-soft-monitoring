"""Visualization helpers for fold-level gas forecasting outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from ..evaluation.regression import RegressorPredictionResult


def save_prediction_visualizations(
    output_dir: str | Path,
    results: list[RegressorPredictionResult],
    var_unit_map: dict[str, str],
) -> None:
    """Save one visualization per segment under one variable-specific directory."""

    if not results:
        raise ValueError("At least one prediction result is required for visualization.")

    output_dir = Path(output_dir)
    target_var_names = list(results[0].target_var_names)

    for variable_index, variable_name in enumerate(target_var_names):
        variable_dir = output_dir / _safe_name(variable_name)
        variable_dir.mkdir(parents=True, exist_ok=True)
        y_label = variable_name
        unit_text = var_unit_map.get(variable_name, "")
        if unit_text:
            y_label = "{} ({})".format(variable_name, unit_text)

        for segment_index, result in enumerate(results, start=1):
            figure, axis = plt.subplots(figsize=(12, 5))
            legend_entries = [] # For consistent legend ordering across segments, we build the list of entries in the order they are added to the plot.

            time_values = np.asarray(result.time)
            true_values = np.asarray(result.true)[:, variable_index]
            pred_values = np.asarray(result.pred)[:, variable_index]

            true_line = axis.plot(time_values, true_values, color="black", linewidth=1.5, label="true")[0]
            legend_entries.append(true_line)

            if result.quantile_predictions is not None and result.quantiles is not None:
                quantile_values = np.asarray(result.quantiles, dtype=float)
                quantile_order = np.argsort(quantile_values)
                sorted_quantiles = quantile_values[quantile_order]
                sorted_predictions = np.asarray(result.quantile_predictions)[
                    :,
                    variable_index,
                    quantile_order,
                ]
                median_position = len(sorted_quantiles) // 2

                interval_entries = []
                for band_position in range(median_position):
                    lower_position = band_position
                    upper_position = len(sorted_quantiles) - 1 - band_position
                    lower_quantile = sorted_quantiles[lower_position]
                    upper_quantile = sorted_quantiles[upper_position]
                    layer_fraction = band_position / max(median_position - 1, 1)
                    band_color = plt.cm.Blues(0.30 + 0.45 * layer_fraction)
                    band_alpha = 0.14 + 0.12 * layer_fraction
                    coverage_percent = 100.0 * (upper_quantile - lower_quantile)

                    interval_band = axis.fill_between(
                        time_values,
                        sorted_predictions[:, lower_position],
                        sorted_predictions[:, upper_position],
                        color=band_color,
                        alpha=band_alpha,
                        label="{:.1f}% interval (q={:.3g}-q={:.3g})".format(
                            coverage_percent,
                            lower_quantile,
                            upper_quantile,
                        ),
                    )
                    interval_entries.append(interval_band)

                pred_line = axis.plot(time_values, pred_values, color="blue", linewidth=1.6, label="pred (q=0.5)")[0]
                legend_entries.append(pred_line)
                legend_entries.extend(reversed(interval_entries))
            else:
                pred_line = axis.plot(time_values, pred_values, color="blue", linewidth=1.5, label="pred")[0]
                legend_entries.append(pred_line)

            if result.std is not None:
                std_values = np.asarray(result.std)[:, variable_index]
                for sigma_scale, alpha_value in [(3.0, 0.10), (2.0, 0.20), (1.0, 0.40)]:
                    lower = pred_values - sigma_scale * std_values
                    upper = pred_values + sigma_scale * std_values
                    sigma_band = axis.fill_between(
                        time_values,
                        lower,
                        upper,
                        alpha=alpha_value,
                        label="{}sigma".format(int(sigma_scale)),
                    )
                    legend_entries.append(sigma_band)

            valid_mask = np.isfinite(true_values) & np.isfinite(pred_values)
            sample_count = int(valid_mask.sum())
            rmse = float(np.sqrt(np.mean((
                pred_values[valid_mask] - true_values[valid_mask])**2))
            ) if sample_count > 0 else float("nan")

            locator = mdates.AutoDateLocator()
            formatter = mdates.ConciseDateFormatter(locator)
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(formatter)
            axis.set_xlabel("Time")
            axis.set_ylabel(y_label)
            axis.set_title("{} | Segment {} | Samples={} | RMSE={:.3f}".format(
                variable_name,
                segment_index,
                sample_count,
                rmse,
                )
            )
            axis.grid(True, alpha=0.3)
            axis.legend(handles=legend_entries, loc="best")
            figure.autofmt_xdate()
            figure.tight_layout()
            figure.savefig(
                variable_dir / "segment_{:03d}.png".format(segment_index),
                dpi=150,
            )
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
