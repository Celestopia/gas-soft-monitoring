"""Integration tests for the classical regressor training control flow."""

from __future__ import annotations

import argparse
import json
import unittest
from unittest.mock import patch

import pandas as pd

import main as project_main
from gas_forecasting.models import get_model_backend
from gas_forecasting.train_classical_regressor import train_classical_regressor
from gas_forecasting.utils.config import load_config, _validate_config
from gas_forecasting.utils.format import set_namespace_value

from .experiment_fixtures import (
    DEFAULT_CONFIG_PATH,
    TEST_OUTPUT_ROOT,
    build_classical_regressor_config,
    prepare_training_cache,
    reset_directory,
)


class TrainClassicalRegressorControlFlowTestCase(unittest.TestCase):
    """Exercise the sklearn regressor entry point with a small prepared cache."""

    def setUp(self) -> None:
        self.cache_dir = TEST_OUTPUT_ROOT / "fixture_data" / "prepared_cache_classical_regressor"
        self.output_root = TEST_OUTPUT_ROOT / "classical_regressor"
        prepare_training_cache(self.cache_dir)
        reset_directory(self.output_root)

    def test_train_classical_regressor_writes_expected_artifacts(self) -> None:
        config = build_classical_regressor_config(self.cache_dir, self.output_root, "ridge")
        self.assertEqual(config.training.trainer.device, "cpu")
        self.assertEqual(get_model_backend(config.model.name), "sklearn")

        metrics_summary = train_classical_regressor(config)

        self.assertIsInstance(metrics_summary, pd.DataFrame)
        self.assertFalse(metrics_summary.empty)
        self.assertTrue(any(str(column).startswith("test_") for column in metrics_summary.columns))
        self.assertFalse(any(str(column).startswith("train_") for column in metrics_summary.columns))
        output_dir = self._single_output_dir()
        self.assertTrue((output_dir / "config.yml").exists())
        self.assertTrue((output_dir / "metrics_summary.csv").exists())

        for fold_index in range(1, config.training.splitter.num_folds + 1):
            fold_dir = output_dir / "fold_{}".format(fold_index)
            self.assertTrue((fold_dir / "fold_summary.json").exists())
            self.assertTrue((fold_dir / "models" / "last_model.pkl").exists())
            self.assertFalse((fold_dir / "models" / "best_model.pt").exists())
            self.assertFalse((fold_dir / "models" / "last_model.pt").exists())
            self.assertFalse((fold_dir / "train_stats" / "history.csv").exists())
            self.assertFalse((fold_dir / "train_predictions").exists())

            with (fold_dir / "fold_summary.json").open("r", encoding="utf-8") as handle:
                fold_summary = json.load(handle)
            self.assertEqual(fold_summary["prediction_mode"], "point")
            self.assertEqual(fold_summary["model_backend"], "sklearn")
            self.assertEqual(fold_summary["active_extension"], None)
            self.assertEqual(fold_summary["model_name"], "ridge")
            self.assertEqual(fold_summary["pool_size"], 2)
            self.assertEqual(fold_summary["pooled_input_len"], 2)
            self.assertEqual(
                fold_summary["training_summary"]["feature_count"],
                2 * len(config.training.input_var_names),
            )
            self.assertIn("test_metrics", fold_summary)
            self.assertNotIn("train_metrics", fold_summary)

            prediction_paths = sorted((fold_dir / "test_predictions").glob("segment_*.csv"))
            self.assertGreater(len(prediction_paths), 0)
            prediction_frame = pd.read_csv(prediction_paths[0])
            self.assertIn("NOx_true", prediction_frame.columns)
            self.assertIn("NOx_pred", prediction_frame.columns)

    def test_save_test_predictions_false_skips_prediction_csvs(self) -> None:
        config = build_classical_regressor_config(self.cache_dir, self.output_root, "ridge")
        set_namespace_value(config, "evaluation.save_test_predictions", False)
        _validate_config(config)

        metrics_summary = train_classical_regressor(config)

        self.assertIsInstance(metrics_summary, pd.DataFrame)
        self.assertFalse(metrics_summary.empty)
        output_dir = self._single_output_dir()
        for fold_index in range(1, config.training.splitter.num_folds + 1):
            fold_dir = output_dir / "fold_{}".format(fold_index)
            self.assertFalse((fold_dir / "test_predictions").exists())
            self.assertFalse((fold_dir / "train_predictions").exists())
            with (fold_dir / "fold_summary.json").open("r", encoding="utf-8") as handle:
                fold_summary = json.load(handle)
            self.assertIn("test_metrics", fold_summary)
            self.assertNotIn("train_metrics", fold_summary)

    def test_cli_override_accepts_classical_regressor_model_name(self) -> None:
        overrides = argparse.Namespace(
            data_dir=None,
            cache_dir=None,
            preprocess=False,
            train_regressor=True,
            train_classifier=False,
            model_name="ridge",
            experiment_name="classical_cli",
            extension=None,
            set_values=[],
        )

        config = load_config(str(DEFAULT_CONFIG_PATH), overrides=overrides)

        self.assertTrue(config.training.regression.enabled)
        self.assertEqual(config.model.name, "ridge")
        self.assertEqual(get_model_backend(config.model.name), "sklearn")

    def test_classical_regressor_rejects_extensions_during_validation(self) -> None:
        config = build_classical_regressor_config(self.cache_dir, self.output_root, "ridge")
        set_namespace_value(config, "extension.name", "quantile_regression")

        with self.assertRaisesRegex(ValueError, "Classical regression"):
            _validate_config(config)

    def test_classical_regressor_rejects_incompatible_pool_size(self) -> None:
        config = build_classical_regressor_config(self.cache_dir, self.output_root, "ridge")
        set_namespace_value(config, "model.pool_size", 3)

        with self.assertRaisesRegex(ValueError, "pool_size"):
            _validate_config(config)

    def test_main_dispatches_sklearn_regressor_to_classical_flow(self) -> None:
        config = build_classical_regressor_config(self.cache_dir, self.output_root, "ridge")
        args = argparse.Namespace(config=str(DEFAULT_CONFIG_PATH))

        with (
            patch.object(project_main, "parse_args", return_value=args),
            patch.object(project_main, "load_config", return_value=config),
            patch.object(project_main, "preprocess") as preprocess_mock,
            patch.object(project_main, "train_nn_regressor") as torch_regressor_mock,
            patch.object(project_main, "train_classical_regressor") as classical_regressor_mock,
            patch.object(project_main, "train_nn_classifier") as classifier_mock,
        ):
            result = project_main.main()

        self.assertEqual(result, 0)
        preprocess_mock.assert_not_called()
        torch_regressor_mock.assert_not_called()
        classical_regressor_mock.assert_called_once_with(config)
        classifier_mock.assert_not_called()

    def _single_output_dir(self):
        output_dirs = [path for path in self.output_root.iterdir() if path.is_dir()]
        self.assertEqual(len(output_dirs), 1)
        return output_dirs[0]


if __name__ == "__main__":
    unittest.main()
