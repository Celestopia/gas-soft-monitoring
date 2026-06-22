"""Tests for CLI extension activation overrides."""

from __future__ import annotations

import argparse
import sys
import unittest
from unittest.mock import patch

import main as project_main
from gas_forecasting.utils.config import (
    EXTENSION_NAMES,
    _apply_cli_overrides,
)
from gas_forecasting.utils.format import dict2namespace


def _build_extension_config():
    return dict2namespace(
        {
            "data": {
                "data_dir": "data",
                "cache_dir": "cache",
            },
            "preprocessing": {
                "enabled": False,
            },
            "training": {
                "regression": {
                    "enabled": False,
                },
                "classification": {
                    "enabled": False,
                },
                "trainer": {
                    "device": "cuda",
                },
            },
            "model": {
                "name": "mlp",
            },
            "experiment": {
                "name": "cli_extension_test",
            },
            "extension": {
                "name": None,
                "registry": {
                    extension_name: {}
                    for extension_name in EXTENSION_NAMES
                },
            },
        }
    )


def _build_legacy_extension_flags():
    return dict2namespace(
        {
            "extension": {
                "name": None,
                "registry": {
                    extension_name: {
                        "enabled": False,
                    }
                    for extension_name in EXTENSION_NAMES
                },
            },
        }
    )


def _build_overrides(extension_name: str | None):
    return argparse.Namespace(
        data_dir=None,
        cache_dir=None,
        preprocess=False,
        train_regressor=False,
        train_classifier=False,
        model_name=None,
        experiment_name=None,
        extension=extension_name,
        set_values=[],
    )


class CLIExtensionActivationTestCase(unittest.TestCase):
    """Exercise CLI extension parsing and config override behavior."""

    def test_extension_override_enables_only_selected_extension(self) -> None:
        config = _build_extension_config()
        overrides = _build_overrides("quantile_regression")

        updated_config = _apply_cli_overrides(config, overrides)

        self.assertEqual(updated_config.extension.name, "quantile_regression")

    def test_extension_override_does_not_mutate_registry_flags(self) -> None:
        config = _build_legacy_extension_flags()
        config.extension.registry.bayesian_uncertainty.enabled = True
        overrides = _build_overrides("quantile_regression")

        updated_config = _apply_cli_overrides(config, overrides)

        self.assertEqual(updated_config.extension.name, "quantile_regression")
        self.assertTrue(updated_config.extension.registry.bayesian_uncertainty.enabled)

    def test_invalid_extension_name_is_rejected_by_argparse_choices(self) -> None:
        with patch.object(sys, "argv", ["main.py", "--extension", "not_an_extension"]):
            with self.assertRaises(SystemExit):
                project_main.parse_args()

    def test_main_passes_extension_override_and_dispatches_ensemble_flow(self) -> None:
        config = dict2namespace(
            {
                "preprocessing": {
                    "enabled": False,
                },
                "training": {
                    "regression": {
                        "enabled": True,
                    },
                    "classification": {
                        "enabled": False,
                    },
                },
                "extension": {
                    "name": "ensemble_uncertainty",
                },
                "model": {
                    "name": "mlp",
                },
            }
        )

        with (
            patch.object(
                sys,
                "argv",
                ["main.py", "--train-regressor", "--extension", "ensemble_uncertainty"],
            ),
            patch.object(project_main, "load_config", return_value=config) as load_config_mock,
            patch.object(project_main, "preprocess") as preprocess_mock,
            patch.object(project_main, "train_nn_regressor") as nn_regressor_mock,
            patch.object(project_main, "train_classical_regressor") as classical_regressor_mock,
            patch.object(project_main, "train_ensemble_nn_regressors") as ensemble_regressor_mock,
            patch.object(project_main, "train_nn_classifier") as nn_classifier_mock,
        ):
            result = project_main.main()

        self.assertEqual(result, 0)
        overrides = load_config_mock.call_args.kwargs["overrides"]
        self.assertEqual(overrides.extension, "ensemble_uncertainty")
        self.assertTrue(overrides.train_regressor)
        self.assertEqual(config.cli_args["extension"], "ensemble_uncertainty")
        self.assertTrue(config.cli_args["train_regressor"])
        preprocess_mock.assert_not_called()
        nn_regressor_mock.assert_not_called()
        classical_regressor_mock.assert_not_called()
        ensemble_regressor_mock.assert_called_once_with(config)
        nn_classifier_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
