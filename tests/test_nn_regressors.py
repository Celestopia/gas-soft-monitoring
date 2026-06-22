"""Unit tests for concrete neural-network regressors."""

from __future__ import annotations

import unittest

import torch

from gas_forecasting.models.nn.cnn import CNNRegressor
from gas_forecasting.models.nn.cnn_lstm import CNNLSTMRegressor
from gas_forecasting.models.nn.lstm import LSTMRegressor
from gas_forecasting.models.nn.mlp import MLPRegressor
from gas_forecasting.models.nn.tcn import Chomp1d, TCNRegressor, TemporalBlock


class NeuralRegressorForwardTestCase(unittest.TestCase):
    """Check output shapes and basic invariants of each neural regressor."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.batch_size = 4
        self.seq_length = 12
        self.input_dim = 5
        self.output_dim = 3
        self.inputs = torch.randn(self.batch_size, self.seq_length, self.input_dim)

    def test_cnn_forward_shape(self) -> None:
        model = CNNRegressor(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            channels=(8, 16),
            kernel_size=3,
            dropout=0.0,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_cnn_forward_shape_with_grouped_convolutions(self) -> None:
        model = CNNRegressor(
            input_dim=5,
            output_dim=self.output_dim,
            channels=(10, 10),
            kernel_size=3,
            groups=5,
            dropout=0.0,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_cnn_rejects_invalid_groups(self) -> None:
        with self.assertRaises(ValueError):
            CNNRegressor(
                input_dim=5,
                output_dim=self.output_dim,
                channels=(8, 16),
                kernel_size=3,
                groups=3,
                dropout=0.0,
            )

    def test_lstm_forward_shape(self) -> None:
        model = LSTMRegressor(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            hidden_size=7,
            num_layers=2,
            dropout=0.0,
            bidirectional=True,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_mlp_forward_shape(self) -> None:
        model = MLPRegressor(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            seq_length=self.seq_length,
            hidden_dims=(16, 8),
            dropout=0.0,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_mlp_rejects_wrong_sequence_length(self) -> None:
        model = MLPRegressor(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            seq_length=self.seq_length,
            hidden_dims=(16, 8),
            dropout=0.0,
        )

        with self.assertRaises(ValueError):
            model(torch.randn(self.batch_size, self.seq_length + 1, self.input_dim))

    def test_cnn_lstm_forward_shape(self) -> None:
        model = CNNLSTMRegressor(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            conv_channels=(8, 16),
            kernel_size=3,
            lstm_hidden_size=10,
            lstm_num_layers=2,
            dropout=0.0,
            bidirectional=True,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_cnn_lstm_forward_shape_with_grouped_convolutions(self) -> None:
        model = CNNLSTMRegressor(
            input_dim=5,
            output_dim=self.output_dim,
            conv_channels=(10, 10),
            kernel_size=3,
            groups=5,
            lstm_hidden_size=10,
            lstm_num_layers=1,
            dropout=0.0,
            bidirectional=False,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_cnn_lstm_rejects_invalid_groups(self) -> None:
        with self.assertRaises(ValueError):
            CNNLSTMRegressor(
                input_dim=5,
                output_dim=self.output_dim,
                conv_channels=(8, 16),
                kernel_size=3,
                groups=3,
                lstm_hidden_size=10,
                lstm_num_layers=1,
                dropout=0.0,
                bidirectional=False,
            )

    def test_tcn_forward_shape(self) -> None:
        model = TCNRegressor(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            channels=(8, 8, 16),
            kernel_size=3,
            dropout=0.0,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_tcn_forward_shape_with_grouped_convolutions(self) -> None:
        model = TCNRegressor(
            input_dim=5,
            output_dim=self.output_dim,
            channels=(10, 10),
            kernel_size=3,
            groups=5,
            dropout=0.0,
        )

        outputs = model(self.inputs)

        self.assertEqual(outputs.shape, (self.batch_size, self.output_dim))

    def test_tcn_rejects_invalid_groups(self) -> None:
        with self.assertRaises(ValueError):
            TCNRegressor(
                input_dim=5,
                output_dim=self.output_dim,
                channels=(8, 16),
                kernel_size=3,
                groups=3,
                dropout=0.0,
            )


class TemporalBuildingBlockTestCase(unittest.TestCase):
    """Check the smaller TCN building blocks independently."""

    def test_chomp1d_removes_trailing_positions(self) -> None:
        module = Chomp1d(chomp_size=2)
        inputs = torch.arange(24, dtype=torch.float32).view(2, 3, 4)

        outputs = module(inputs)

        self.assertEqual(outputs.shape, (2, 3, 2))
        self.assertTrue(torch.equal(outputs, inputs[:, :, :-2]))

    def test_chomp1d_with_zero_size_returns_original_tensor(self) -> None:
        module = Chomp1d(chomp_size=0)
        inputs = torch.randn(2, 3, 4)

        outputs = module(inputs)

        self.assertIs(outputs, inputs)

    def test_temporal_block_preserves_sequence_length(self) -> None:
        block = TemporalBlock(
            in_channels=5,
            out_channels=7,
            kernel_size=3,
            dilation=4,
            dropout=0.0,
        )
        inputs = torch.randn(2, 5, 12)

        outputs = block(inputs)

        self.assertEqual(outputs.shape, (2, 7, 12))


if __name__ == "__main__":
    unittest.main()
