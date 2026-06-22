"""Unit tests for the shared neural-network base class."""

from __future__ import annotations

import unittest

import torch

from gas_forecasting.models.nn.base import BaseNNRegressor


class DummyNNRegressor(BaseNNRegressor):
    """Minimal concrete subclass used to exercise the abstract base class."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.validate_inputs(inputs)
        return inputs.mean(dim=1)


class BaseNNRegressorTestCase(unittest.TestCase):
    """Verify common validation and metadata behavior for neural regressors."""

    def test_constructor_stores_validated_dimensions(self) -> None:
        model = DummyNNRegressor(input_dim=4, output_dim=2, seq_length=8, model_name="dummy")

        self.assertEqual(model.input_dim, 4)
        self.assertEqual(model.output_dim, 2)
        self.assertEqual(model.seq_length, 8)
        self.assertEqual(model.model_name, "dummy")

    def test_constructor_allows_missing_sequence_length(self) -> None:
        model = DummyNNRegressor(input_dim=4, output_dim=2)

        self.assertIsNone(model.seq_length)

    def test_constructor_rejects_non_integer_dimensions(self) -> None:
        with self.assertRaises(TypeError):
            DummyNNRegressor(input_dim=4.0, output_dim=2)

        with self.assertRaises(TypeError):
            DummyNNRegressor(input_dim=4, output_dim=True)

        with self.assertRaises(TypeError):
            DummyNNRegressor(input_dim=4, output_dim=2, seq_length=8.0)

    def test_constructor_rejects_non_positive_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            DummyNNRegressor(input_dim=0, output_dim=2)

        with self.assertRaises(ValueError):
            DummyNNRegressor(input_dim=4, output_dim=-1)

        with self.assertRaises(ValueError):
            DummyNNRegressor(input_dim=4, output_dim=2, seq_length=0)

    def test_validate_inputs_accepts_valid_tensor(self) -> None:
        model = DummyNNRegressor(input_dim=3, output_dim=2, seq_length=5)
        inputs = torch.randn(4, 5, 3)

        model.validate_inputs(inputs)

    def test_validate_inputs_rejects_non_tensor_values(self) -> None:
        model = DummyNNRegressor(input_dim=3, output_dim=2)

        with self.assertRaises(TypeError):
            model.validate_inputs([[1.0, 2.0, 3.0]])

    def test_validate_inputs_rejects_wrong_rank(self) -> None:
        model = DummyNNRegressor(input_dim=3, output_dim=2)

        with self.assertRaises(ValueError):
            model.validate_inputs(torch.randn(4, 3))

    def test_validate_inputs_rejects_wrong_feature_dimension(self) -> None:
        model = DummyNNRegressor(input_dim=3, output_dim=2)

        with self.assertRaises(ValueError):
            model.validate_inputs(torch.randn(4, 5, 4))

    def test_validate_inputs_rejects_wrong_sequence_length_when_fixed(self) -> None:
        model = DummyNNRegressor(input_dim=3, output_dim=2, seq_length=5)

        with self.assertRaises(ValueError):
            model.validate_inputs(torch.randn(4, 6, 3))


if __name__ == "__main__":
    unittest.main()
