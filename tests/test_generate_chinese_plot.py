"""Tests for Chinese prediction plot generation script."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.plot_timeseries_prediction_cn import plot_timeseries_prediction_cn, main

from .experiment_fixtures import TEST_OUTPUT_ROOT, reset_directory


class ChinesePredictionPlotGenerationTestCase(unittest.TestCase):
    """Exercise Chinese plot generation from synthetic regression prediction CSVs."""

    def setUp(self) -> None:
        self.experiment_dir = TEST_OUTPUT_ROOT / "chinese_plot_generation"
        self.cache_dir = TEST_OUTPUT_ROOT / "chinese_plot_generation_cache"
        reset_directory(self.experiment_dir)
        reset_directory(self.cache_dir)
        self._write_metadata()
        self._write_config()

    def test_main_writes_chinese_plots_for_fold_predictions(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "fold_1" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0, 1, 2, 3],
                "time": [
                    "2025-10-13 00:00:00",
                    "2025-10-13 00:00:01",
                    "2025-10-13 00:00:02",
                    "2025-10-13 00:00:03",
                ],
                "NOx_true": [10.0, 11.0, 12.0, 13.0],
                "NOx_pred": [None, 10.5, 12.5, 13.5],
                "O2_true": [3.0, 3.1, 3.2, 3.3],
                "O2_pred": [None, 3.0, 3.4, 3.2],
            },
        )

        with patch.object(
            sys,
            "argv",
            [
                "plot_timeseries_prediction_cn.py",
                "--experiment_dir",
                str(self.experiment_dir),
            ],
        ):
            main()

        nox_path = self.experiment_dir / "cn_visualization" / "fold_1" / "nox" / "segment_001.png"
        oxygen_path = self.experiment_dir / "cn_visualization" / "fold_1" / "o2" / "segment_001.png"
        self.assertTrue(nox_path.exists())
        self.assertTrue(oxygen_path.exists())
        self.assertGreater(nox_path.stat().st_size, 0)
        self.assertGreater(oxygen_path.stat().st_size, 0)

    def test_writes_quantile_prediction_plot(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "fold_2" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0, 1, 2],
                "time": [
                    "2025-10-13 00:00:00",
                    "2025-10-13 00:00:01",
                    "2025-10-13 00:00:02",
                ],
                "NOx_true": [10.0, 11.0, 12.0],
                "NOx_pred": [None, 11.0, 12.0],
                "NOx_q0_05": [None, 10.0, 11.0],
                "NOx_q0_5": [None, 11.0, 12.0],
                "NOx_q0_95": [None, 12.0, 13.0],
            },
        )

        summary = plot_timeseries_prediction_cn(self.experiment_dir)

        output_path = self.experiment_dir / "cn_visualization" / "fold_2" / "nox" / "segment_001.png"
        self.assertTrue(output_path.exists())
        self.assertEqual(summary["group_count"], 1)
        self.assertEqual(summary["prediction_file_count"], 1)
        self.assertEqual(summary["image_count"], 1)

    def test_writes_ensemble_prediction_plot(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "ensemble" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0, 1, 2],
                "time": [
                    "2025-10-13 00:00:00",
                    "2025-10-13 00:00:01",
                    "2025-10-13 00:00:02",
                ],
                "NOx_true": [10.0, 11.0, 12.0],
                "NOx_pred": [None, 11.0, 12.0],
                "NOx_std": [None, 0.5, 0.8],
            },
        )

        summary = plot_timeseries_prediction_cn(self.experiment_dir)

        output_path = self.experiment_dir / "cn_visualization" / "ensemble" / "nox" / "segment_001.png"
        self.assertTrue(output_path.exists())
        self.assertEqual(summary["group_count"], 1)
        self.assertEqual(summary["prediction_file_count"], 1)
        self.assertEqual(summary["image_count"], 1)

    def test_classifier_prediction_csv_raises_error(self) -> None:
        self._write_prediction_csv(
            self.experiment_dir / "fold_1" / "test_predictions" / "segment_001.csv",
            {
                "sample_index": [0, 1],
                "time": ["2025-10-13 00:00:00", "2025-10-13 00:00:01"],
                "NOx_true": [26.0, 31.0],
                "NOx_label_true": [0.0, 1.0],
                "NOx_label_pred": [None, 1.0],
                "NOx_probability": [None, 0.9],
            },
        )

        with self.assertRaisesRegex(ValueError, "No regression prediction columns"):
            plot_timeseries_prediction_cn(self.experiment_dir)

    def _write_config(self) -> None:
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_dir.joinpath("config.yml").write_text(
            "data:\n  cache_dir: {}\n".format(self.cache_dir.as_posix()),
            encoding="utf-8",
        )

    def _write_metadata(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "variable_unit_map": {
                "NOx": "mg/m³",
                "O2": "%",
            }
        }
        self.cache_dir.joinpath("metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    def _write_prediction_csv(self, path: Path, data: dict[str, list[object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data).to_csv(path, index=False)


if __name__ == "__main__":
    unittest.main()
