"""Tests for confidence interval coverage post-analysis script."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.eval_interval_coverage import eval_interval_coverage, main

from .experiment_fixtures import TEST_OUTPUT_ROOT, reset_directory


class PredictionIntervalCoverageAnalysisTestCase(unittest.TestCase):
    """Exercise uncertainty coverage analysis on synthetic prediction CSVs."""

    def setUp(self) -> None:
        self.experiment_dir = TEST_OUTPUT_ROOT / "interval_coverage_analysis"
        reset_directory(self.experiment_dir)

    def test_main_writes_fold_interval_coverage_summary(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "fold_1" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0, 1, 2, 3],
                "time": ["t0", "t1", "t2", "t3"],
                "NOx_true": [0.0, 1.0, 3.0, None],
                "NOx_pred": [0.0, 0.0, 0.0, 0.0],
                "NOx_std": [1.0, 1.0, 1.0, 1.0],
            },
        )

        with patch.object(
            sys,
            "argv",
            [
                "eval_interval_coverage.py",
                "--experiment_dir",
                str(self.experiment_dir),
                "--interval",
                "0.15865525393145707",
                "0.8413447460685429",
            ],
        ):
            main()

        output_path = self.experiment_dir / "post_analysis" / "confidence_interval_coverage.json"
        self.assertTrue(output_path.exists())
        summary = json.loads(output_path.read_text(encoding="utf-8"))
        interval_key = summary["intervals"][0]["key"]
        self.assertEqual(summary["targets"], ["NOx"])
        self.assertEqual(summary["groups"][0]["group"], "fold_1")
        self.assertAlmostEqual(summary["overall"]["NOx"][interval_key]["coverage"], 2.0 / 3.0)
        self.assertEqual(summary["overall"]["NOx"][interval_key]["sample_count"], 3)
        self.assertEqual(summary["overall"]["NOx"][interval_key]["covered_count"], 2)
        self.assertEqual(summary["overall"]["NOx"][interval_key]["prediction_file_count"], 1)

    def test_analyzes_ensemble_layout(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "ensemble" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0, 1],
                "time": ["t0", "t1"],
                "NOx_true": [0.0, 10.0],
                "NOx_pred": [0.0, 0.0],
                "NOx_std": [1.0, 1.0],
            },
        )

        summary = eval_interval_coverage(
            experiment_dir=self.experiment_dir,
            intervals=[(0.025, 0.975)],
        )

        interval_key = summary["intervals"][0]["key"]
        self.assertEqual(summary["groups"][0]["group"], "ensemble")
        self.assertEqual(summary["overall"]["NOx"][interval_key]["sample_count"], 2)
        self.assertEqual(summary["overall"]["NOx"][interval_key]["covered_count"], 1)

    def test_missing_std_column_raises_error(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "fold_1" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0],
                "time": ["t0"],
                "NOx_true": [0.0],
                "NOx_pred": [0.0],
            },
        )

        with self.assertRaisesRegex(ValueError, "No uncertainty targets"):
            eval_interval_coverage(
                experiment_dir=self.experiment_dir,
                intervals=[(0.025, 0.975)],
            )

    def test_negative_std_raises_error(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "fold_1" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0],
                "time": ["t0"],
                "NOx_true": [0.0],
                "NOx_pred": [0.0],
                "NOx_std": [-1.0],
            },
        )

        with self.assertRaisesRegex(ValueError, "negative finite predictive std"):
            eval_interval_coverage(
                experiment_dir=self.experiment_dir,
                intervals=[(0.025, 0.975)],
            )

    def _write_prediction_csv(self, path: Path, data: dict[str, list[object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data).to_csv(path, index=False)


if __name__ == "__main__":
    unittest.main()
