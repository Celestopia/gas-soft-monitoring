"""Integration tests for the neural-network regressor training experiment control flow."""

from __future__ import annotations

import json
import unittest

import pandas as pd
import torch

from gas_forecasting.train_nn_regressor import train_nn_regressor

from .experiment_fixtures import (
    TEST_OUTPUT_ROOT,
    build_regressor_config,
    prepare_training_cache,
    reset_directory,
)


@unittest.skipUnless(torch.cuda.is_available(), "regressor control-flow tests require CUDA")
class TrainNNRegressorControlFlowTestCase(unittest.TestCase):
    """Exercise default and implemented extension modes for the neural-network regressor entry point."""

    CASES = [
        (None, "point"),
        ("interval_weighted_loss", "point"),
        ("gaussian_weighted_loss", "point"),
        ("bayesian_uncertainty", "uncertainty"),
        ("quantile_regression", "quantile"),
    ]

    def setUp(self) -> None:
        self.cache_dir = TEST_OUTPUT_ROOT / "fixture_data" / "prepared_cache_regressor"
        prepare_training_cache(self.cache_dir)

    def test_train_nn_regressor_default_and_supported_extensions(self) -> None:
        for extension_name, expected_prediction_mode in self.CASES:
            with self.subTest(extension_name=extension_name):
                case_name = "default" if extension_name is None else extension_name
                output_root = TEST_OUTPUT_ROOT / "regressor_{}".format(case_name)
                reset_directory(output_root)
                config = build_regressor_config(self.cache_dir, output_root, extension_name)
                self.assertEqual(config.training.trainer.device, "cuda")
                self.assertEqual(config.training.trainer.batch_size, 32)
                self.assertEqual(config.training.trainer.num_epochs, 3)
                self.assertEqual(config.training.trainer.early_stopping_min_epochs, 3)

                metrics_summary = train_nn_regressor(config)

                self.assertIsInstance(metrics_summary, pd.DataFrame)
                self.assertFalse(metrics_summary.empty)
                self.assertTrue(any(str(column).startswith("test_") for column in metrics_summary.columns))
                self.assertFalse(any(str(column).startswith("train_") for column in metrics_summary.columns))
                output_dir = self._single_output_dir(output_root)
                self.assertTrue((output_dir / "config.yml").exists())
                self.assertTrue((output_dir / "metrics_summary.csv").exists())

                for fold_index in range(1, config.training.splitter.num_folds + 1):
                    fold_dir = output_dir / "fold_{}".format(fold_index)
                    self.assertTrue((fold_dir / "fold_summary.json").exists())
                    self.assertTrue((fold_dir / "models" / "best_model.pt").exists())
                    self.assertTrue((fold_dir / "models" / "last_model.pt").exists())
                    self.assertTrue((fold_dir / "train_stats" / "history.csv").exists())
                    self.assertFalse((fold_dir / "train_predictions").exists())

                    with (fold_dir / "fold_summary.json").open("r", encoding="utf-8") as handle:
                        fold_summary = json.load(handle)
                    self.assertEqual(fold_summary["active_extension"], extension_name)
                    self.assertEqual(fold_summary["prediction_mode"], expected_prediction_mode)
                    self.assertIn("test_metrics", fold_summary)
                    self.assertNotIn("train_metrics", fold_summary)

                    prediction_paths = sorted((fold_dir / "test_predictions").glob("segment_*.csv"))
                    self.assertGreater(len(prediction_paths), 0)
                    prediction_frame = pd.read_csv(prediction_paths[0])
                    self.assertIn("NOx_true", prediction_frame.columns)
                    self.assertIn("NOx_pred", prediction_frame.columns)
                    if extension_name == "bayesian_uncertainty":
                        self.assertIn("NOx_std", prediction_frame.columns)
                    if extension_name == "quantile_regression":
                        self.assertIn("NOx_q0_5", prediction_frame.columns)

    def _single_output_dir(self, output_root):
        output_dirs = [path for path in output_root.iterdir() if path.is_dir()]
        self.assertEqual(len(output_dirs), 1)
        return output_dirs[0]


if __name__ == "__main__":
    unittest.main()
