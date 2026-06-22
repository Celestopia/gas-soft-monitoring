"""Tests for Chinese heatmap plot generation script."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.plot_cache_heatmaps_cn import plot_cache_heatmaps_cn, main

from .experiment_fixtures import TEST_OUTPUT_ROOT, reset_directory


class HeatmapChinesePlotGenerationTestCase(unittest.TestCase):
    """Exercise Chinese heatmap generation from synthetic preprocessing CSVs."""

    def setUp(self) -> None:
        self.cache_dir = TEST_OUTPUT_ROOT / "heatmap_chinese_plot_cache"
        reset_directory(self.cache_dir)
        self.heatmaps_dir = self.cache_dir / "heatmaps"
        self.heatmaps_dir.mkdir(parents=True, exist_ok=True)

    def test_main_writes_all_supported_chinese_heatmaps(self) -> None:
        self._write_all_heatmap_csvs()

        with patch.object(
            sys,
            "argv",
            [
                "plot_cache_heatmaps_cn.py",
                "--cache_dir",
                str(self.cache_dir),
            ],
        ):
            main()

        for output_name in [
            "pearson_correlation.png",
            "spearman_correlation.png",
            "mutual_information.png",
        ]:
            output_path = self.cache_dir / "heatmaps_cn" / output_name
            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_generate_returns_heatmap_count(self) -> None:
        self._write_heatmap_csv("pearson_correlation.csv")

        summary = plot_cache_heatmaps_cn(self.cache_dir)

        self.assertEqual(summary["heatmap_count"], 1)
        self.assertTrue((self.cache_dir / "heatmaps_cn" / "pearson_correlation.png").exists())

    def test_missing_heatmaps_dir_raises_error(self) -> None:
        missing_cache_dir = TEST_OUTPUT_ROOT / "heatmap_chinese_plot_missing"
        reset_directory(missing_cache_dir)

        with self.assertRaisesRegex(FileNotFoundError, "Heatmap directory does not exist"):
            plot_cache_heatmaps_cn(missing_cache_dir)

    def test_no_supported_csv_raises_error(self) -> None:
        self.heatmaps_dir.joinpath("unknown.csv").write_text(
            "input_variable,NOx\nBoiler pressure,0.1\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(FileNotFoundError, "No supported heatmap CSV files"):
            plot_cache_heatmaps_cn(self.cache_dir)

    def _write_all_heatmap_csvs(self) -> None:
        for csv_name in [
            "pearson_correlation.csv",
            "spearman_correlation.csv",
            "mutual_information.csv",
        ]:
            self._write_heatmap_csv(csv_name)

    def _write_heatmap_csv(self, csv_name: str) -> None:
        frame = pd.DataFrame(
            {
                "input_variable": [
                    "Boiler pressure",
                    "Feedback value of combustion load",
                    "Instantaneous flow rate of natural gas",
                ],
                "NOx": [0.1, -0.2, 0.3],
                "O2": [0.2, 0.4, -0.1],
                "CO2": [0.5, 0.6, 0.7],
                "Flue gas temperature": [0.8, 0.9, 1.0],
            }
        )
        frame.to_csv(self.heatmaps_dir / csv_name, index=False)


if __name__ == "__main__":
    unittest.main()
