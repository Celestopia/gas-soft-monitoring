"""Integration tests for the neural-network classifier training experiment control flow."""

from __future__ import annotations

import json
import unittest

import pandas as pd
import torch

from gas_forecasting.train_nn_classifier import train_nn_classifier

from .experiment_fixtures import (
    TEST_OUTPUT_ROOT,
    build_classifier_config,
    prepare_training_cache,
    reset_directory,
)


@unittest.skipUnless(torch.cuda.is_available(), "classifier control-flow test requires CUDA")
class TrainNNClassifierControlFlowTestCase(unittest.TestCase):
    """Exercise the neural-network classifier entry point with a small prepared cache."""

    def setUp(self) -> None:
        self.cache_dir = TEST_OUTPUT_ROOT / "fixture_data" / "prepared_cache_classifier"
        self.output_root = TEST_OUTPUT_ROOT / "classifier"
        prepare_training_cache(self.cache_dir)
        reset_directory(self.output_root)

    def test_train_nn_classifier_writes_expected_artifacts(self) -> None:
        config = build_classifier_config(self.cache_dir, self.output_root)
        self.assertEqual(config.training.trainer.device, "cuda")
        self.assertEqual(config.training.trainer.batch_size, 32)
        self.assertEqual(config.training.trainer.num_epochs, 3)
        self.assertEqual(config.training.trainer.early_stopping_min_epochs, 3)

        metrics_summary = train_nn_classifier(config)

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
            self.assertTrue((fold_dir / "models" / "best_model.pt").exists())
            self.assertTrue((fold_dir / "models" / "last_model.pt").exists())
            self.assertTrue((fold_dir / "train_stats" / "history.csv").exists())
            self.assertFalse((fold_dir / "train_predictions").exists())
            prediction_paths = sorted((fold_dir / "test_predictions").glob("segment_*.csv"))
            self.assertGreater(len(prediction_paths), 0)

            with (fold_dir / "fold_summary.json").open("r", encoding="utf-8") as handle:
                fold_summary = json.load(handle)
            self.assertEqual(fold_summary["prediction_mode"], "binary_classification")
            self.assertEqual(fold_summary["classification"]["target_var_name"], "NOx")
            self.assertIn("test_metrics", fold_summary)
            self.assertNotIn("train_metrics", fold_summary)

            prediction_frame = pd.read_csv(prediction_paths[0])
            self.assertIn("NOx_true", prediction_frame.columns)
            self.assertIn("NOx_label_true", prediction_frame.columns)
            self.assertIn("NOx_label_pred", prediction_frame.columns)
            self.assertIn("NOx_probability", prediction_frame.columns)

    def _single_output_dir(self):
        output_dirs = [path for path in self.output_root.iterdir() if path.is_dir()]
        self.assertEqual(len(output_dirs), 1)
        return output_dirs[0]


if __name__ == "__main__":
    unittest.main()
