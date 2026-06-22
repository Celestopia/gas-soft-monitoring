"""Tests for explicit-value clipping helpers."""

from __future__ import annotations

from copy import deepcopy
import unittest

import pandas as pd

from gas_forecasting.preprocessing.clipping import clip_outlier
from gas_forecasting.utils.config import _validate_config
from gas_forecasting.utils.format import set_namespace_value

from .experiment_fixtures import load_test_config


class ClipOutlierTestCase(unittest.TestCase):
    """Validate the explicit lower/upper clipping contract."""

    def test_clip_outlier_uses_default_lower_zero_and_upper_bound(self) -> None:
        frame = pd.DataFrame({"NOx": [-5.0, 12.0, 55.0]})

        clipped = clip_outlier(frame, target_ranges={"NOx": {"upper": 50.0}})

        self.assertEqual(clipped["NOx"].tolist(), [0.0, 12.0, 50.0])
        self.assertEqual(frame["NOx"].tolist(), [-5.0, 12.0, 55.0])

    def test_clip_outlier_uses_explicit_lower_bound(self) -> None:
        frame = pd.DataFrame({"NOx": [-5.0, 12.0, 55.0]})

        clipped = clip_outlier(
            frame,
            target_ranges={"NOx": {"lower": 10.0, "upper": 50.0}},
        )

        self.assertEqual(clipped["NOx"].tolist(), [10.0, 12.0, 50.0])

    def test_clip_outlier_rejects_invalid_contracts(self) -> None:
        frame = pd.DataFrame({"NOx": [1.0, 2.0, 3.0]})
        cases = [
            ({}, "non-empty dictionary"),
            ({"Missing": {"upper": 10.0}}, "not found"),
            ({"NOx": []}, "must be a dictionary"),
            ({"NOx": {"lower": 0.0}}, "must define `upper`"),
            ({"NOx": {"upper": "bad"}}, "upper bound"),
            ({"NOx": {"upper": 0.0}}, "positive"),
            ({"NOx": {"lower": 10.0, "upper": 10.0}}, "lower < upper"),
            ({"NOx": {"upper": 10.0, "unexpected": 1.0}}, "unsupported keys"),
        ]

        for target_ranges, message in cases:
            with self.subTest(target_ranges=target_ranges):
                with self.assertRaisesRegex(ValueError, message):
                    clip_outlier(frame, target_ranges=target_ranges)


class OutlierClipConfigValidationTestCase(unittest.TestCase):
    """Validate configuration rules for explicit outlier clipping."""

    def test_config_rejects_invalid_outlier_clip_range(self) -> None:
        config = deepcopy(load_test_config())
        set_namespace_value(config, "preprocessing.clipping.outlier_clip_ranges.NOx.lower", 50.0)

        with self.assertRaisesRegex(ValueError, "lower < upper"):
            _validate_config(config)


if __name__ == "__main__":
    unittest.main()
