"""Training entrypoint for sklearn-based classical gas forecasting regressors."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold

from .core.dataset import (
    SlicedSequenceDataset,
    fit_standardization_stats,
    load_dataframes,
    standardize_dataframes,
)
from .preprocessing import load_dataset_metadata
from .evaluation.regression import RegressionEvaluator
from .models import build_model, get_model_backend
from .utils.format import namespace2dict
from .utils.logging import setup_root_logger
from .utils.visualization import save_prediction_visualizations


def set_seed(seed: int) -> None:
    """Seed Python and NumPy for reproducible classical experiments."""
    random.seed(seed)
    np.random.seed(seed)


def _build_segment_feature_matrix(
    dataset: SlicedSequenceDataset,
    segment_index: int,
    pool_size: int,
) -> np.ndarray:
    """Build pooled and flattened sklearn features for all valid windows in one segment."""
    if dataset.input_arrays is None:
        raise ValueError("Dataset input arrays are not built.")
    if not isinstance(segment_index, int) or not (0 <= segment_index < len(dataset.input_arrays)):
        raise IndexError("`segment_index` is out of range: {}.".format(segment_index))

    input_array = dataset.input_arrays[segment_index]
    required_rows = dataset.input_len + dataset.pred_len
    pooled_input_len = dataset.input_len // pool_size
    feature_count = pooled_input_len * len(dataset.input_var_names)
    if input_array.shape[0] < required_rows:
        return np.empty((0, feature_count), dtype=np.float32)

    max_start = input_array.shape[0] - required_rows
    windows = [
        input_array[start_index:start_index + dataset.input_len]
        for start_index in range(max_start + 1)
    ]
    window_array = np.stack(windows).astype(np.float32, copy=False)
    if pool_size != 1:
        window_array = window_array.reshape(
            len(windows),
            pooled_input_len,
            pool_size,
            len(dataset.input_var_names),
        ).mean(axis=2)
    return window_array.reshape(len(windows), feature_count)


def _build_segment_target_matrix(
    dataset: SlicedSequenceDataset,
    segment_index: int,
) -> np.ndarray:
    """Build standardized one-step regression targets for one segment."""
    if dataset.target_arrays is None:
        raise ValueError("Dataset target arrays are not built.")
    if dataset.pred_len != 1:
        raise ValueError("Classical regressor training only supports `pred_len == 1`.")
    if not isinstance(segment_index, int) or not (0 <= segment_index < len(dataset.target_arrays)):
        raise IndexError("`segment_index` is out of range: {}.".format(segment_index))

    target_array = dataset.target_arrays[segment_index]
    required_rows = dataset.input_len + dataset.pred_len
    target_count = len(dataset.target_var_names)
    if target_array.shape[0] < required_rows:
        return np.empty((0, target_count), dtype=np.float32)

    max_start = target_array.shape[0] - required_rows
    rows = [
        target_array[start_index + dataset.input_len]
        for start_index in range(max_start + 1)
    ]
    return np.stack(rows).astype(np.float32, copy=False)


def _dataset_to_tabular_arrays(dataset: SlicedSequenceDataset, pool_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert one sequence dataset into sklearn ``X`` and ``y`` arrays."""
    feature_matrices: list[np.ndarray] = []
    target_matrices: list[np.ndarray] = []

    for segment_index in range(dataset.get_num_segments()):
        segment_features = _build_segment_feature_matrix(dataset, segment_index, pool_size)
        if segment_features.shape[0] == 0:
            continue
        feature_matrices.append(segment_features)
        target_matrices.append(_build_segment_target_matrix(dataset, segment_index))

    if not feature_matrices:
        raise ValueError("No valid samples are available for classical regressor training.")

    features = np.concatenate(feature_matrices, axis=0)
    targets = np.concatenate(target_matrices, axis=0)
    if targets.shape[1] == 1:
        return features, targets[:, 0]
    return features, targets


def _check_config(config: argparse.Namespace) -> None:
    """Check the validity of the provided configuration for classical regressor training."""
    if get_model_backend(config.model.name) != "sklearn":
        raise ValueError(
            "`train_classical_regressor` only supports sklearn models, but got {!r}.".format(
                config.model.name,
            )
        )
    if config.extension.name is not None:
        raise ValueError(
            "Classical regressor training does not support extensions, but got extension {!r}.".format(
                config.extension.name,
            )
        )


def train_classical_regressor(config: argparse.Namespace) -> pd.DataFrame:
    """Run classical sklearn regressor training and point-prediction evaluation."""
    _check_config(config)
    set_seed(config.training.seed)

    # Set up output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.experiment.output_root) / "{}_{}".format(
        timestamp,
        config.experiment.name,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set up logger
    setup_root_logger(str(output_dir))
    logging.info("Running classical sklearn training pipeline.")
    logging.info("Experiment output directory: {!r}.".format(output_dir))

    # Save the used configuration
    config_dict = namespace2dict(config)
    config_save_path = output_dir / "config.yml"
    with config_save_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config_dict, handle, allow_unicode=True, sort_keys=False)
        logging.info("Configuration saved to {!r}.".format(config_save_path))
    if hasattr(config, "cli_args"):
        cli_args_path = output_dir / "cli_args.yml"
        with cli_args_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config.cli_args, handle, allow_unicode=True, sort_keys=False)
        logging.info("CLI arguments saved to {!r}.".format(cli_args_path))

    # Set and load raw dataset
    dataset_metadata = load_dataset_metadata(config.data.cache_dir)
    var_unit_map = dataset_metadata["variable_unit_map"]
    var_units = list(dataset_metadata["variable_units"])

    raw_dataframes = load_dataframes(Path(config.data.cache_dir) / "data")
    logging.info("Loaded {} raw dataframe segments.".format(len(raw_dataframes)))

    # Set up dataset splitting method
    segment_indices = np.arange(len(raw_dataframes), dtype=int)
    splitter = KFold(
        n_splits=config.training.splitter.num_folds,
        shuffle=config.training.splitter.shuffle_segments,
        random_state=config.training.seed if config.training.splitter.shuffle_segments else None,
    )

    # Run multi-fold training and evaluation pipeline
    fold_metric_rows: list[dict[str, object]] = []

    for fold_index, (train_positions, test_positions) in enumerate(splitter.split(segment_indices), start=1):
        fold_seed = config.training.seed + fold_index - 1
        set_seed(fold_seed)

        # Set up fold directory
        fold_dir = output_dir / "fold_{}".format(fold_index)
        fold_dir.mkdir(parents=True, exist_ok=True)

        # Build train and test datasets
        train_segment_indices = segment_indices[train_positions].tolist()
        test_segment_indices = segment_indices[test_positions].tolist()
        raw_train_dataframes = [raw_dataframes[index] for index in train_segment_indices]
        raw_test_dataframes = [raw_dataframes[index] for index in test_segment_indices]
        logging.info(
            "Starting fold {}/{} | train_segments={} | test_segments={}".format(
                fold_index,
                config.training.splitter.num_folds,
                train_segment_indices,
                test_segment_indices,
            )
        )

        # Standardize train and test datasets
        var_means, var_stds = fit_standardization_stats(raw_train_dataframes)
        train_dataframes, _, _ = standardize_dataframes(
            raw_train_dataframes,
            means=var_means,
            stds=var_stds,
        )
        test_dataframes, _, _ = standardize_dataframes(
            raw_test_dataframes,
            means=var_means,
            stds=var_stds,
        )

        standardized_train_dataset = SlicedSequenceDataset(
            input_len=config.model.input_len,
            pred_len=config.model.pred_len,
            input_var_names=list(config.training.input_var_names),
            target_var_names=list(config.training.regression.target_var_names),
        ).load_data_from_dataframes(train_dataframes).set_var_units(var_units)
        standardized_test_dataset = SlicedSequenceDataset(
            input_len=config.model.input_len,
            pred_len=config.model.pred_len,
            input_var_names=list(config.training.input_var_names),
            target_var_names=list(config.training.regression.target_var_names),
        ).load_data_from_dataframes(test_dataframes).set_var_units(var_units)

        # Build training dataset in array form
        train_features, train_targets = _dataset_to_tabular_arrays(standardized_train_dataset, config.model.pool_size)
        target_count = len(config.training.regression.target_var_names)
        logging.info(
            "Built training arrays for fold {}: features shape {}, targets shape {}.".format(
                fold_index,
                train_features.shape,
                train_targets.shape,
            )
        )

        # Build, fit, and save model
        model = build_model(
            name=config.model.name,
            input_dim=len(config.training.input_var_names),
            output_dim=target_count,
            params=namespace2dict(config.model.registry)[config.model.name],
            seq_length=config.model.input_len,
        )

        fit_start_time = time.perf_counter()
        model.fit(train_features, train_targets)
        fit_time_seconds = float(time.perf_counter() - fit_start_time)

        model_dir = fold_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_save_path = model_dir / "last_model.pkl"
        with model_save_path.open("wb") as handle:
            pickle.dump(model, handle)
        logging.info("Saved fitted classical model to {!r}.".format(model_save_path))

        # Collect test prediction results and calculate metrics
        evaluator = RegressionEvaluator(
            model=model,
            means=var_means,
            stds=var_stds,
            prediction_mode="point",
            model_backend="sklearn",
            pool_size=config.model.pool_size,
        )
        test_prediction_results = evaluator.collect_predictions(standardized_test_dataset)
        test_metrics_dict = RegressionEvaluator.summarize_regressor_prediction_metrics(test_prediction_results)

        # Save model prediction results on the test set
        if config.evaluation.save_test_predictions:
            test_prediction_dir = fold_dir / "test_predictions"
            test_prediction_dir.mkdir(parents=True, exist_ok=True)
            for segment_index, result in enumerate(test_prediction_results, start=1):
                result.to_dataframe().to_csv(
                    test_prediction_dir / "segment_{:03d}.csv".format(segment_index),
                    index=False,
                )

        # Visualize model prediction results
        if config.visualization.enabled:
            visualization_dir = fold_dir / "visualization"
            visualization_dir.mkdir(parents=True, exist_ok=True)
            save_prediction_visualizations(
                output_dir=visualization_dir,
                results=test_prediction_results,
                var_unit_map=var_unit_map,
            )

        # Build and save fold summary
        fold_summary = {
            "fold": fold_index,
            "model_backend": "sklearn",
            "model_name": config.model.name,
            "prediction_mode": "point",
            "active_extension": None,
            "pool_size": int(config.model.pool_size),
            "pooled_input_len": int(config.model.input_len // config.model.pool_size),
            "test_metrics": test_metrics_dict,
            "training_summary": {
                "fit_time_seconds": fit_time_seconds,
                "train_sample_count": int(train_features.shape[0]),
                "feature_count": int(train_features.shape[1]),
                "target_count": int(target_count),
            },
            "split_info": {
                "train_sample_count": len(standardized_train_dataset),
                "test_sample_count": len(standardized_test_dataset),
                "train_segment_indices": train_segment_indices,
                "test_segment_indices": test_segment_indices,
            },
            "standardization_stats": {
                "means": {key: float(value) for key, value in var_means.to_dict().items()},
                "stds": {key: float(value) for key, value in var_stds.to_dict().items()},
            },
        }
        with (fold_dir / "fold_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(fold_summary, handle, indent=2, ensure_ascii=False)

        # Record for combined summary of all folds
        fold_metric_row: dict[str, object] = {
            "fold": str(fold_index),
        }
        for key, value in test_metrics_dict.items():
            fold_metric_row["test_{}".format(key)] = value
        fold_metric_rows.append(fold_metric_row)

        logging.info(
            "Finished fold {}/{} | fit_time_seconds={:.3f}.".format(
                fold_index,
                config.training.splitter.num_folds,
                fit_time_seconds,
            )
        )

    # Save combined results for all folds
    fold_metric_frame = pd.DataFrame(fold_metric_rows)
    numeric_fold_metrics = fold_metric_frame.select_dtypes(include=["number"])

    fold_metric_mean_row: dict[str, object] = {"fold": "mean"}
    fold_metric_mean_row.update(numeric_fold_metrics.mean().to_dict())
    fold_metric_std_row: dict[str, object] = {"fold": "std"}
    fold_metric_std_row.update(numeric_fold_metrics.std().to_dict())
    fold_metric_stat_frame = pd.DataFrame([fold_metric_mean_row, fold_metric_std_row])

    metrics_summary_frame = pd.concat([fold_metric_stat_frame, fold_metric_frame], ignore_index=True)
    metrics_summary_path = output_dir / "metrics_summary.csv"
    metrics_summary_frame.transpose().to_csv(metrics_summary_path, index=True, header=False)

    logging.info("Saved fold metrics to {!r}.".format(metrics_summary_path))
    return metrics_summary_frame
