"""Tests for Chinese cache time-series plot generation script."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.plot_cache_timeseries_cn import plot_cache_timeseries_cn, main

from .experiment_fixtures import (
    TEST_OUTPUT_ROOT,
    VARIABLE_NAMES,
    VARIABLE_UNITS,
    build_sample_frame,
    reset_directory,
    write_source_csv,
)


class CacheChinesePlotGenerationTestCase(unittest.TestCase):
    """Exercise Chinese preprocessing plot generation from synthetic cache data."""

    def setUp(self) -> None:
        self.raw_dir = TEST_OUTPUT_ROOT / "cache_chinese_plot_raw"
        self.cache_dir = TEST_OUTPUT_ROOT / "cache_chinese_plot_cache"
        reset_directory(self.raw_dir)
        reset_directory(self.cache_dir)
        self._write_raw_data(self.raw_dir)
        self._write_cache(self.cache_dir, self.raw_dir)

    def test_main_writes_chinese_cache_timeseries_plots(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "plot_cache_timeseries_cn.py",
                "--cache_dir",
                str(self.cache_dir),
            ],
        ):
            main()

        nox_path = self.cache_dir / "cn_timeseries" / "nox" / "segment_1.png"
        pressure_path = self.cache_dir / "cn_timeseries" / "boiler_pressure" / "segment_1.png"
        self.assertTrue(nox_path.exists())
        self.assertTrue(pressure_path.exists())
        self.assertGreater(nox_path.stat().st_size, 0)
        self.assertGreater(pressure_path.stat().st_size, 0)

    def test_raw_data_dir_argument_overrides_missing_config(self) -> None:
        (self.cache_dir / "config.yml").unlink()

        summary = plot_cache_timeseries_cn(
            cache_dir=self.cache_dir,
            raw_data_dir=self.raw_dir,
        )

        self.assertEqual(summary["segment_count"], 1)
        self.assertGreater(summary["image_count"], 0)
        self.assertTrue((self.cache_dir / "cn_timeseries" / "nox" / "segment_1.png").exists())

    def test_missing_segment_files_raise_error(self) -> None:
        empty_cache_dir = TEST_OUTPUT_ROOT / "cache_chinese_plot_empty_cache"
        reset_directory(empty_cache_dir)
        empty_cache_dir.joinpath("config.yml").write_text(
            "data:\n  data_dir: {}\n".format(self.raw_dir.as_posix()),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(FileNotFoundError, "No processed segment CSV files"):
            plot_cache_timeseries_cn(empty_cache_dir)

    def _write_raw_data(self, raw_dir: Path) -> None:
        frame = build_sample_frame(0, 8, "2026-01-01 00:00:00")
        write_source_csv(raw_dir / "sample_source.csv", frame)

    def _write_cache(self, cache_dir: Path, raw_dir: Path) -> None:
        cache_dir.joinpath("data").mkdir(parents=True, exist_ok=True)
        cache_dir.joinpath("config.yml").write_text(
            "data:\n  data_dir: {}\n".format(raw_dir.as_posix()),
            encoding="utf-8",
        )
        metadata = {
            "variable_names": VARIABLE_NAMES,
            "variable_units": VARIABLE_UNITS,
            "variable_unit_map": {
                variable_name: variable_unit
                for variable_name, variable_unit in zip(VARIABLE_NAMES, VARIABLE_UNITS)
            },
        }
        cache_dir.joinpath("metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False),
            encoding="utf-8",
        )

        processed_frame = build_sample_frame(1, 4, "2026-01-01 00:00:02")
        pd.DataFrame(processed_frame, columns=VARIABLE_NAMES).to_csv(
            cache_dir / "data" / "segment_1.csv",
            index=False,
        )


if __name__ == "__main__":
    unittest.main()
