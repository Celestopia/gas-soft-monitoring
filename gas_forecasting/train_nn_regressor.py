"""Main training entrypoint for torch-based gas forecasting models."""

from __future__ import annotations

import json
import logging
import random
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import numpy as np
import yaml
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, default_collate

from .preprocessing import load_dataset_metadata
from .core.dataset import SlicedSequenceDataset, fit_standardization_stats, load_dataframes, standardize_dataframes
from .core.losses import GaussianWeightedLoss, IntervalWeightedLoss, QuantilePinballLoss, build_loss
from .core.trainer import TorchModelTrainer
from .utils.visualization import save_prediction_visualizations
from .evaluation.regression import RegressionEvaluator
from .models import build_model
from .models.wrappers import MCDropoutRegressor, QuantileRegressor
from .utils.format import namespace2dict
from .utils.logging import setup_root_logger


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_single_step_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate one batch while removing the length-1 prediction dimension."""
    return (
        default_collate([inputs for inputs, _ in batch]),
        default_collate([targets[0] for _, targets in batch]),
    )


def train_nn_regressor(config: argparse.Namespace) -> dict[str, object]:
    """Main control flow of neural-network regressor training and evaluation pipeline."""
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
    logging.info("Running torch training pipeline.")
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

    # Set up device
    device_name = config.training.trainer.device
    if device_name not in {"cpu", "cuda"}:
        raise ValueError("`config.training.trainer.device` must be either 'cpu' or 'cuda', but got {!r}.".format(device_name))
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("`config.training.trainer.device` is set to 'cuda', but CUDA is not available.")
    device = torch.device(device_name)
    logging.info("Using device {!r}.".format(device))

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

    # Set up extensions
    active_extension_name = config.extension.name
    prediction_mode = "point"
    quantiles: list[float] | None = None
    if active_extension_name == "quantile_regression":
        prediction_mode = "quantile"
        quantiles = list(config.extension.registry.quantile_regression.quantiles)
    elif active_extension_name == "bayesian_uncertainty":
        prediction_mode = "uncertainty"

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
        train_dataframes, _, _ = standardize_dataframes(raw_train_dataframes, means=var_means, stds=var_stds)
        test_dataframes, _, _ = standardize_dataframes(raw_test_dataframes, means=var_means, stds=var_stds)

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

        # Set up data loaders for training and evaluation
        train_loader = DataLoader(
            standardized_train_dataset,
            batch_size=config.training.trainer.batch_size,
            shuffle=True,
            num_workers=config.training.trainer.num_workers,
            collate_fn=collate_single_step_batch,
        )
        val_loader = DataLoader(
            standardized_test_dataset,
            batch_size=config.training.trainer.batch_size,
            shuffle=False,
            num_workers=config.training.trainer.num_workers,
            collate_fn=collate_single_step_batch,
        )

        # Set up neural network model
        model_config_dict = namespace2dict(config.model.registry)[config.model.name]
        output_dim = len(config.training.regression.target_var_names)
        model_output_dim = output_dim
        if prediction_mode == "quantile":
            model_output_dim = output_dim * len(quantiles)
        base_model = build_model(
            name=config.model.name,
            input_dim=len(config.training.input_var_names),
            output_dim=model_output_dim,
            params=model_config_dict,
            seq_length=config.model.input_len,
        )
        logging.info(
            "Number of model parameters: {}.".format(
                sum(parameter.numel() for parameter in base_model.parameters())
            )
        )
        model = base_model
        if prediction_mode == "quantile":
            model = QuantileRegressor(
                base_model=base_model,
                output_dim=output_dim,
                quantiles=quantiles,
            )

        # Set up optimizer and scheduler
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.training.optimizer.learning_rate,
            weight_decay=config.training.optimizer.weight_decay,
        )
        scheduler = None
        if config.training.scheduler.enabled:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config.training.scheduler.step_size,
                gamma=config.training.scheduler.gamma,
            )

        # Set up loss used for training
        loss_fn = build_loss(config.training.regression.loss)
        if prediction_mode == "quantile":
            quantile_loss = QuantilePinballLoss(quantiles)
            loss_fn = lambda predictions, targets: quantile_loss(predictions, targets).mean()
        elif active_extension_name in {"interval_weighted_loss", "gaussian_weighted_loss"}:
            target_means = {
                target_name: float(var_means.loc[target_name])
                for target_name in config.training.regression.target_var_names
            }
            target_stds = {
                target_name: float(var_stds.loc[target_name])
                for target_name in config.training.regression.target_var_names
            }
            base_loss = build_loss(config.training.regression.loss, reduction="none")
            if active_extension_name == "interval_weighted_loss":
                loss_fn = IntervalWeightedLoss(
                    base_loss=base_loss,
                    target_columns=list(config.training.regression.target_var_names),
                    target_specs=namespace2dict(config.extension.registry.interval_weighted_loss.targets),
                    target_means=target_means,
                    target_stds=target_stds,
                )
            else:
                loss_fn = GaussianWeightedLoss(
                    base_loss=base_loss,
                    target_columns=list(config.training.regression.target_var_names),
                    target_specs=namespace2dict(config.extension.registry.gaussian_weighted_loss.targets),
                    target_means=target_means,
                    target_stds=target_stds,
                )

        # Set up trainer and execute training
        trainer = TorchModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            scheduler=scheduler,
            save_dir=fold_dir,
            log_interval=config.training.trainer.log_interval,
            save_interval=config.training.trainer.save_interval,
            early_stopping_patience=config.training.trainer.early_stopping_patience,
            early_stopping_min_delta=config.training.trainer.early_stopping_min_delta,
            early_stopping_min_epochs=config.training.trainer.early_stopping_min_epochs,
            logger=logging.getLogger(),
        )
        trainer_summary = trainer.train(
            num_epochs=config.training.trainer.num_epochs,
            resume_from=config.training.trainer.resume_checkpoint,
            restore_best_model=config.training.trainer.restore_best_model,
        )

        # Collect prediction results
        eval_model = trainer.model
        mc_samples = None
        if prediction_mode == "uncertainty":
            eval_model = MCDropoutRegressor(trainer.model)
            mc_samples = config.extension.registry.bayesian_uncertainty.mc_samples
        evaluator = RegressionEvaluator(
            model=eval_model,
            means=var_means,
            stds=var_stds,
            prediction_mode=prediction_mode,
            model_backend="torch",
            device=device,
            batch_size=config.training.trainer.batch_size,
            quantiles=quantiles,
            mc_samples=mc_samples,
        )
        test_prediction_results = evaluator.collect_predictions(standardized_test_dataset)

        test_metrics_dict = RegressionEvaluator.summarize_regressor_prediction_metrics(test_prediction_results)

        # Save model prediction results on the test set
        if config.evaluation.save_test_predictions:
            test_prediction_dir = fold_dir / "test_predictions"
            test_prediction_dir.mkdir(parents=True, exist_ok=True)
            for segment_index, test_prediction_result in enumerate(test_prediction_results, start=1):
                test_prediction_result.to_dataframe().to_csv(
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
            "device": str(device),
            "model_name": config.model.name,
            "prediction_mode": prediction_mode,
            "active_extension": active_extension_name,
            "test_metrics": test_metrics_dict,
            "trainer_summary": trainer_summary,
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
            "Finished fold {}/{} | best_val_loss={}.".format(
                fold_index,
                config.training.splitter.num_folds,
                trainer_summary.get("best_val_loss"),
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
