"""Integration tests for the ensemble neural-network regressor training control flow."""

from __future__ import annotations

import argparse
import json
import unittest
from unittest.mock import patch

import pandas as pd

import main as project_main
from gas_forecasting.train_ensemble_nn_regressors import train_ensemble_nn_regressors
from gas_forecasting.utils.config import _validate_config
from gas_forecasting.utils.format import set_namespace_value

from .experiment_fixtures import (
    DEFAULT_CONFIG_PATH,
    TEST_OUTPUT_ROOT,
    build_ensemble_regressor_config,
    prepare_training_cache,
    reset_directory,
)


class TrainEnsembleNNRegressorsControlFlowTestCase(unittest.TestCase):
    """Exercise the torch ensemble neural-network regressor entry point with a small prepared cache."""

    def setUp(self) -> None:
        self.cache_dir = TEST_OUTPUT_ROOT / "fixture_data" / "prepared_cache_ensemble_regressor"
        self.output_root = TEST_OUTPUT_ROOT / "ensemble_regressor"
        prepare_training_cache(self.cache_dir)
        reset_directory(self.output_root)

    def test_train_ensemble_nn_regressors_writes_expected_artifacts(self) -> None:
        config = build_ensemble_regressor_config(self.cache_dir, self.output_root)
        metrics_summary = train_ensemble_nn_regressors(config)

        self.assertIsInstance(metrics_summary, pd.DataFrame)
        self.assertFalse(metrics_summary.empty)
        self.assertTrue(any(str(column).startswith("test_") for column in metrics_summary.columns))
        self.assertFalse(any(str(column).startswith("train_") for column in metrics_summary.columns))
        output_dir = self._single_output_dir()
        self.assertTrue((output_dir / "config.yml").exists())
        self.assertTrue((output_dir / "metrics_summary.csv").exists())
        self.assertTrue((output_dir / "ensemble_summary.json").exists())
        self.assertFalse((output_dir / "fold_1").exists())

        for member_index in range(1, config.extension.registry.ensemble_uncertainty.ensemble_size + 1):
            member_dir = output_dir / "member_{:03d}".format(member_index)
            self.assertTrue((member_dir / "models" / "last_model.pt").exists())
            self.assertTrue((member_dir / "train_stats" / "history.csv").exists())

        prediction_paths = sorted((output_dir / "ensemble" / "test_predictions").glob("segment_*.csv"))
        self.assertGreater(len(prediction_paths), 0)
        self.assertFalse((output_dir / "ensemble" / "train_predictions").exists())
        prediction_frame = pd.read_csv(prediction_paths[0])
        self.assertIn("NOx_true", prediction_frame.columns)
        self.assertIn("NOx_pred", prediction_frame.columns)
        self.assertIn("NOx_std", prediction_frame.columns)

        with (output_dir / "ensemble_summary.json").open("r", encoding="utf-8") as handle:
            ensemble_summary = json.load(handle)
        self.assertEqual(ensemble_summary["prediction_mode"], "ensemble_uncertainty")
        self.assertEqual(ensemble_summary["model_backend"], "torch")
        self.assertEqual(ensemble_summary["active_extension"], "ensemble_uncertainty")
        self.assertEqual(ensemble_summary["ensemble_size"], 2)
        self.assertEqual(len(ensemble_summary["member_summaries"]), 2)
        self.assertIn("test_metrics", ensemble_summary)
        self.assertNotIn("train_metrics", ensemble_summary)

    def test_ensemble_regressor_validation_accepts_valid_config(self) -> None:
        config = build_ensemble_regressor_config(self.cache_dir, self.output_root)

        _validate_config(config)

    def test_ensemble_regressor_validation_rejects_invalid_settings(self) -> None:
        invalid_cases = [
            ("extension.registry.ensemble_uncertainty.ensemble_size", 1, "ensemble_size"),
            ("extension.registry.ensemble_uncertainty.seed_stride", 0, "seed_stride"),
            ("extension.registry.ensemble_uncertainty.train_ratio", 1.0, "train_ratio"),
        ]

        for key, value, expected_message in invalid_cases:
            with self.subTest(key=key):
                config = build_ensemble_regressor_config(self.cache_dir, self.output_root)
                set_namespace_value(config, key, value)
                with self.assertRaisesRegex(ValueError, expected_message):
                    _validate_config(config)

    def test_main_dispatches_ensemble_regressor_to_ensemble_flow(self) -> None:
        config = build_ensemble_regressor_config(self.cache_dir, self.output_root)
        args = argparse.Namespace(config=str(DEFAULT_CONFIG_PATH))

        with (
            patch.object(project_main, "parse_args", return_value=args),
            patch.object(project_main, "load_config", return_value=config),
            patch.object(project_main, "preprocess") as preprocess_mock,
            patch.object(project_main, "train_nn_regressor") as torch_regressor_mock,
            patch.object(project_main, "train_classical_regressor") as classical_regressor_mock,
            patch.object(project_main, "train_ensemble_nn_regressors") as ensemble_regressor_mock,
            patch.object(project_main, "train_nn_classifier") as classifier_mock,
        ):
            result = project_main.main()

        self.assertEqual(result, 0)
        preprocess_mock.assert_not_called()
        torch_regressor_mock.assert_not_called()
        classical_regressor_mock.assert_not_called()
        ensemble_regressor_mock.assert_called_once_with(config)
        classifier_mock.assert_not_called()

    def _single_output_dir(self):
        output_dirs = [path for path in self.output_root.iterdir() if path.is_dir()]
        self.assertEqual(len(output_dirs), 1)
        return output_dirs[0]


if __name__ == "__main__":
    unittest.main()
