"""Training entrypoint for ensembled torch neural-network regressors."""

from __future__ import annotations

import argparse
import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, default_collate

from .core.dataset import (
    SlicedSequenceDataset,
    fit_standardization_stats,
    load_dataframes,
    standardize_dataframes,
)
from .core.losses import build_loss
from .core.trainer import TorchModelTrainer
from .preprocessing import load_dataset_metadata
from .evaluation.regression import RegressionEvaluator, RegressorPredictionResult
from .models import build_model, get_model_backend
from .utils.format import namespace2dict
from .utils.logging import setup_root_logger
from .utils.visualization import save_prediction_visualizations


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch for reproducible ensemble experiments."""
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


def _split_segment_indices(
    segment_count: int,
    train_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Create one deterministic segment-level train/test split."""
    if segment_count < 2:
        raise ValueError("Ensemble regression requires at least two data segments.")

    segment_indices = np.arange(segment_count, dtype=int)
    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(segment_indices)
    train_count = int(np.floor(segment_count * float(train_ratio)))
    train_count = min(max(train_count, 1), segment_count - 1)

    train_segment_indices = sorted(int(index) for index in shuffled_indices[:train_count])
    test_segment_indices = sorted(int(index) for index in shuffled_indices[train_count:])
    return train_segment_indices, test_segment_indices


def _aggregate_member_predictions(
    member_results: list[list[RegressorPredictionResult]],
) -> list[RegressorPredictionResult]:
    """Aggregate per-member point predictions into ensemble mean and sample standard deviation."""
    if not member_results:
        raise ValueError("At least one member prediction result list is required.")

    reference_results = member_results[0]
    aggregate_results: list[RegressorPredictionResult] = []

    for segment_index, reference_result in enumerate(reference_results):
        stacked_predictions = np.stack(
            [results[segment_index].pred for results in member_results],
            axis=0,
        ).astype(np.float32, copy=False)
        finite_mask = np.isfinite(stacked_predictions)
        valid_count = finite_mask.sum(axis=0)

        prediction_sum = np.where(finite_mask, stacked_predictions, 0.0).sum(axis=0)
        mean_prediction = np.full(reference_result.pred.shape, np.nan, dtype=np.float32)
        np.divide(
            prediction_sum,
            valid_count,
            out=mean_prediction,
            where=valid_count > 0,
        )

        centered_predictions = np.where(
            finite_mask,
            stacked_predictions - mean_prediction[np.newaxis, :, :],
            0.0,
        )
        squared_sum = (centered_predictions**2).sum(axis=0)
        variance = np.full(reference_result.pred.shape, np.nan, dtype=np.float32)
        np.divide(
            squared_sum,
            valid_count - 1,
            out=variance,
            where=valid_count > 1,
        )
        std_prediction = np.sqrt(variance).astype(np.float32, copy=False)

        aggregate_results.append(
            RegressorPredictionResult(
                target_var_names=list(reference_result.target_var_names),
                time=reference_result.time,
                true=reference_result.true,
                pred=mean_prediction,
                std=std_prediction,
            )
        )

    return aggregate_results


def _check_config(config: argparse.Namespace) -> None:
    """Check config compatibility with ensemble NN regressor training."""
    if get_model_backend(config.model.name) != "torch":
        raise ValueError(
            "`train_ensemble_nn_regressors` only supports torch models, but got {!r}.".format(
                config.model.name,
            )
        )
    if config.extension.name != "ensemble_uncertainty":
        raise ValueError(
            "`train_ensemble_nn_regressors` requires extension 'ensemble_uncertainty', but got {!r}.".format(
                config.extension.name,
            )
        )


def train_ensemble_nn_regressors(config: argparse.Namespace) -> pd.DataFrame:
    """Run torch ensemble neural-network regressor training and aggregate uncertainty evaluation."""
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
    logging.info("Running torch ensemble training pipeline.")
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
        raise ValueError(
            "`config.training.trainer.device` must be either 'cpu' or 'cuda', but got {!r}.".format(
                device_name,
            )
        )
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

    # Create train/test split
    ensemble_config = config.extension.registry.ensemble_uncertainty
    train_segment_indices, test_segment_indices = _split_segment_indices(
        segment_count=len(raw_dataframes),
        train_ratio=float(ensemble_config.train_ratio),
        seed=config.training.seed,
    )
    raw_train_dataframes = [raw_dataframes[index] for index in train_segment_indices]
    raw_test_dataframes = [raw_dataframes[index] for index in test_segment_indices]
    logging.info(
        "Using ensemble split | train_segments={} | test_segments={}.".format(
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

    # Run ensemble member training and evaluation pipeline
    member_test_results: list[list[RegressorPredictionResult]] = []
    member_summaries: list[dict[str, object]] = []
    member_seeds: list[int] = []

    for member_index in range(1, int(ensemble_config.ensemble_size) + 1):
        member_seed = config.training.seed + (member_index - 1) * int(ensemble_config.seed_stride)
        member_seeds.append(int(member_seed))
        set_seed(member_seed)

        # Set up ensemble member directory
        member_dir = output_dir / "member_{:03d}".format(member_index)
        member_dir.mkdir(parents=True, exist_ok=True)
        logging.info(
            "Starting ensemble member {}/{} | seed={}.".format(
                member_index,
                int(ensemble_config.ensemble_size),
                member_seed,
            )
        )

        # Build ensemble member model
        model = build_model(
            name=config.model.name,
            input_dim=len(config.training.input_var_names),
            output_dim=len(config.training.regression.target_var_names),
            params=namespace2dict(config.model.registry)[config.model.name],
            seq_length=config.model.input_len,
        )
        logging.info(
            "Member {} model parameters: {}.".format(
                member_index,
                sum(parameter.numel() for parameter in model.parameters()),
            )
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

        # Set up trainer and execute training
        trainer = TorchModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=build_loss(config.training.regression.loss),
            device=device,
            scheduler=scheduler,
            save_dir=member_dir,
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
        evaluator = RegressionEvaluator(
            model=trainer.model,
            means=var_means,
            stds=var_stds,
            prediction_mode="point",
            model_backend="torch",
            device=device,
            batch_size=config.training.trainer.batch_size,
        )
        test_prediction_results = evaluator.collect_predictions(standardized_test_dataset)
        member_test_results.append(test_prediction_results)
        member_summaries.append(
            {
                "member": member_index,
                "seed": int(member_seed),
                "trainer_summary": trainer_summary,
            }
        )
        logging.info(
            "Finished ensemble member {}/{} | best_val_loss={}.".format(
                member_index,
                int(ensemble_config.ensemble_size),
                trainer_summary.get("best_val_loss"),
            )
        )

    # Aggregate member predictions and evaluate ensemble performance
    aggregate_test_results = _aggregate_member_predictions(member_test_results)
    test_metrics_dict = RegressionEvaluator.summarize_regressor_prediction_metrics(aggregate_test_results)

    # Save model prediction results on the test set
    ensemble_dir = output_dir / "ensemble"
    if config.evaluation.save_test_predictions:
        test_prediction_dir = ensemble_dir / "test_predictions"
        test_prediction_dir.mkdir(parents=True, exist_ok=True)
        for segment_index, test_prediction_result in enumerate(aggregate_test_results, start=1):
            test_prediction_result.to_dataframe().to_csv(
                test_prediction_dir / "segment_{:03d}.csv".format(segment_index),
                index=False,
            )

    # Visualize model prediction results
    if config.visualization.enabled:
        visualization_dir = ensemble_dir / "visualization"
        visualization_dir.mkdir(parents=True, exist_ok=True)
        save_prediction_visualizations(
            output_dir=visualization_dir,
            results=aggregate_test_results,
            var_unit_map=var_unit_map,
        )

    # Build and save ensemble summary
    ensemble_summary = {
        "model_backend": "torch",
        "model_name": config.model.name,
        "prediction_mode": "ensemble_uncertainty",
        "active_extension": "ensemble_uncertainty",
        "device": str(device),
        "ensemble_size": int(ensemble_config.ensemble_size),
        "member_seeds": member_seeds,
        "train_ratio": float(ensemble_config.train_ratio),
        "test_metrics": test_metrics_dict,
        "member_summaries": member_summaries,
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
    with (output_dir / "ensemble_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(ensemble_summary, handle, indent=2, ensure_ascii=False)

    metric_row: dict[str, object] = {
        "run": "ensemble",
    }
    for key, value in test_metrics_dict.items():
        metric_row["test_{}".format(key)] = value
    metrics_summary_frame = pd.DataFrame([metric_row])
    metrics_summary_path = output_dir / "metrics_summary.csv"
    metrics_summary_frame.to_csv(metrics_summary_path, index=False)

    logging.info("Saved ensemble summary to {!r}.".format(output_dir / "ensemble_summary.json"))
    logging.info("Saved ensemble metrics to {!r}.".format(metrics_summary_path))
    return metrics_summary_frame
