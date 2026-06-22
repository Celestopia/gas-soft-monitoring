"""Tests for preprocessing segment filters."""

from __future__ import annotations

import unittest

from gas_forecasting.preprocessing.filtering import filter_segment_with_extreme_values
from gas_forecasting.utils.config import load_config

from .experiment_fixtures import DEFAULT_CONFIG_PATH, build_sample_frame


class SegmentFilteringTestCase(unittest.TestCase):
    """Exercise segment-level preprocessing filters."""

    def test_filter_segment_with_extreme_values_returns_dataframe_when_within_bounds(self) -> None:
        frame = build_sample_frame(0, 8, "2026-01-01 00:00:00")

        result = filter_segment_with_extreme_values(frame, {"NOx": 75.0})

        self.assertIs(result, frame)

    def test_filter_segment_with_extreme_values_rejects_segment_above_bound(self) -> None:
        frame = build_sample_frame(0, 8, "2026-01-01 00:00:00")
        frame.loc[3, "NOx"] = 80.0

        result = filter_segment_with_extreme_values(frame, {"NOx": 75.0})

        self.assertIsNone(result)

    def test_filter_segment_with_extreme_values_rejects_missing_variable(self) -> None:
        frame = build_sample_frame(0, 8, "2026-01-01 00:00:00")

        with self.assertRaisesRegex(ValueError, "not found"):
            filter_segment_with_extreme_values(frame, {"Missing": 75.0})

    def test_default_config_contains_extreme_value_filter(self) -> None:
        config = load_config(str(DEFAULT_CONFIG_PATH))

        self.assertEqual(config.preprocessing.extreme_value_filter.targets.NOx, 75.0)


if __name__ == "__main__":
    unittest.main()
