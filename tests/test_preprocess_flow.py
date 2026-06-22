"""Integration tests for the preprocessing experiment control flow."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from gas_forecasting.preprocess import preprocess

from .experiment_fixtures import (
    TEST_OUTPUT_ROOT,
    VARIABLE_NAMES,
    VARIABLE_UNITS,
    build_preprocess_config,
    prepare_raw_preprocess_data,
    remove_path,
)


class PreprocessControlFlowTestCase(unittest.TestCase):
    """Exercise the main preprocessing entry point on multiple raw CSV files."""

    def setUp(self) -> None:
        self.raw_dir = TEST_OUTPUT_ROOT / "fixture_data" / "raw_preprocess_data"
        self.cache_dir = TEST_OUTPUT_ROOT / "preprocess_cache"
        remove_path(self.cache_dir)
        prepare_raw_preprocess_data(self.raw_dir)

    def test_preprocess_writes_cache_under_test_outputs(self) -> None:
        config = build_preprocess_config(self.raw_dir, self.cache_dir)

        result = preprocess(config)

        self.assertEqual(result, 0)
        self.assertTrue(self.cache_dir.exists())
        self.assertEqual(config.data.cache_dir, str(self.cache_dir))
        self.assertTrue(str(self.cache_dir).endswith("test_outputs\\preprocess_cache") or str(self.cache_dir).endswith("test_outputs/preprocess_cache"))

        metadata_path = self.cache_dir / "metadata.json"
        self.assertTrue(metadata_path.exists())
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.assertEqual(metadata["variable_names"], VARIABLE_NAMES)
        self.assertEqual(metadata["variable_units"], VARIABLE_UNITS)
        self.assertEqual(
            metadata["variable_unit_map"],
            {
                variable_name: variable_unit
                for variable_name, variable_unit in zip(VARIABLE_NAMES, VARIABLE_UNITS)
            },
        )

        segment_paths = sorted((self.cache_dir / "data").glob("segment_*.csv"))
        self.assertGreaterEqual(len(segment_paths), 2)
        first_segment = pd.read_csv(segment_paths[0])
        self.assertEqual(first_segment.columns.tolist(), VARIABLE_NAMES)
        self.assertGreaterEqual(len(first_segment), 10)
        processed_segments = pd.concat(
            [pd.read_csv(segment_path) for segment_path in segment_paths],
            axis=0,
            ignore_index=True,
        )
        self.assertLessEqual(float(processed_segments["NOx"].max()), 50.0)
        self.assertLessEqual(float(processed_segments["CO"].max()), 100.0)
        self.assertLessEqual(float(processed_segments["CO2"].max()), 10.0)

        timeseries_paths = list((self.cache_dir / "timeseries").glob("*/*.png"))
        self.assertGreater(len(timeseries_paths), 0)
        self.assertTrue((self.cache_dir / "histograms" / "raw" / "nox_histogram.png").exists())
        self.assertTrue((self.cache_dir / "histograms" / "raw" / "nox_histogram.csv").exists())
        self.assertTrue((self.cache_dir / "histograms" / "processed" / "nox_histogram.png").exists())
        self.assertTrue((self.cache_dir / "histograms" / "processed" / "nox_histogram.csv").exists())
        histogram_frame = pd.read_csv(self.cache_dir / "histograms" / "processed" / "nox_histogram.csv")
        self.assertEqual(histogram_frame.columns.tolist(), ["bin_left", "bin_right", "count", "density"])
        self.assertEqual(len(histogram_frame), 50)

        heatmap_dir = self.cache_dir / "heatmaps"
        for file_name in [
            "pearson_correlation.png",
            "pearson_correlation.csv",
            "spearman_correlation.png",
            "spearman_correlation.csv",
            "mutual_information.png",
            "mutual_information.csv",
        ]:
            self.assertTrue((heatmap_dir / file_name).exists())

        pearson_matrix = pd.read_csv(heatmap_dir / "pearson_correlation.csv", index_col=0)
        self.assertIn("NOx", pearson_matrix.columns)
        self.assertIn("Boiler pressure", pearson_matrix.index)


if __name__ == "__main__":
    unittest.main()
