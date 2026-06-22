"""CLI entrypoint for the gas forecasting project."""

from __future__ import annotations

import os
import sys
import argparse

from gas_forecasting.utils.config import EXTENSION_NAMES, load_config
from gas_forecasting.preprocess import preprocess
from gas_forecasting.train_nn_regressor import train_nn_regressor
from gas_forecasting.train_classical_regressor import train_classical_regressor
from gas_forecasting.train_ensemble_nn_regressors import train_ensemble_nn_regressors
from gas_forecasting.train_nn_classifier import train_nn_classifier
from gas_forecasting.models import get_model_backend


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the experiment runner."""
    parser = argparse.ArgumentParser(description="Gas Emission Forecasting Project")
    parser.add_argument(
        "--config",
        default=os.path.join("gas_forecasting", "config", "default.yml"),
        help="Path to the main YAML configuration file.",
    )
    parser.add_argument(
        "--data-dir",
        dest="data_dir",
        help="Directory that contains the source dataset.",
    )
    parser.add_argument(
        "--cache-dir",
        dest="cache_dir",
        help="Directory that contains the preprocessed dataset.",
    )
    parser.add_argument(
        "--preprocess",
        dest="preprocess",
        action="store_true",
        help="Whether to run the data preprocessing pipeline.",
    )
    parser.add_argument(
        "--train-regressor",
        dest="train_regressor",
        action="store_true",
        help="Whether to run the regression model training and evaluation pipeline.",
    )
    parser.add_argument(
        "--train-classifier",
        dest="train_classifier",
        action="store_true",
        help="Whether to run the classifier training and evaluation pipeline.",
    )
    parser.add_argument(
        "--model-name",
        dest="model_name",
        help="Model to use for training and inference.",
    )
    parser.add_argument(
        "--experiment-name",
        dest="experiment_name",
        help="Customized name for the experiment.",
    )
    parser.add_argument(
        "--extension",
        dest="extension",
        choices=EXTENSION_NAMES,
        help="Activated experiment extension.",
    )
    parser.add_argument(
        "--set",
        dest="set_values",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any nested config value, for example, --set training.trainer.num_epochs=40.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config, overrides=args)
    config.cli_args = vars(args) # Record the used CLI arguments
    
    if config.preprocessing.enabled:
        preprocess(config)
    if config.training.regression.enabled:
        if get_model_backend(config.model.name) == "sklearn":
            train_classical_regressor(config)
        if get_model_backend(config.model.name) == "torch":
            if config.extension.name == "ensemble_uncertainty":
                train_ensemble_nn_regressors(config)
            else:
                train_nn_regressor(config)
    if config.training.classification.enabled:
        train_nn_classifier(config)

    return 0


if __name__ == "__main__":
    sys.exit(main())
