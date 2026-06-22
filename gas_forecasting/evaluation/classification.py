"""Classification evaluation data containers and evaluators.

This module owns the binary-classification evaluation contract: segment-level
prediction result containers, torch prediction collection, and split-level
metric summarization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..core.dataset import SlicedSequenceDataset, inverse_standardize_values


@dataclass
class ClassifierPredictionResult:
    """Container for original-scale classifier prediction outputs and metadata.

    Each instance corresponds to one continuous-time segment. The continuous
    target values are stored on the original physical scale, while binary true
    labels are derived by applying the configured classification threshold.
    Prediction rows that cannot be evaluated because of insufficient input
    history are represented with ``NaN`` values.

    Args:
        target_var_name: Name of the classified target variable. Only one
            target variable is supported.
        time: Full timestamp array of one continuous segment, shaped
            ``(n_timestamps,)``.
        true: Original-scale continuous target values, shaped
            ``(n_timestamps,)``.
        true_label: Binary ground-truth labels, shaped ``(n_timestamps,)``.
        pred_logit: Model logits aligned to the segment timeline, shaped
            ``(n_timestamps,)``.
        pred_prob: Predicted positive-class probabilities aligned to the
            segment timeline, shaped ``(n_timestamps,)``.
        pred_label: Binary predicted labels aligned to the segment timeline,
            shaped ``(n_timestamps,)``.
    """

    target_var_name: str
    time: np.ndarray
    true: np.ndarray
    true_label: np.ndarray
    pred_logit: np.ndarray
    pred_prob: np.ndarray
    pred_label: np.ndarray

    def __post_init__(self) -> None:
        """Validate container fields immediately after dataclass construction."""
        self._validate()

    def _validate(self) -> None:
        """Validate array ranks, shapes, finite labels, and probability ranges."""
        if not isinstance(self.target_var_name, str) or not self.target_var_name.strip():
            raise ValueError("`target_var_name` must be a non-empty string.")

        if not isinstance(self.time, np.ndarray):
            raise ValueError("`time` must be a NumPy array.")
        if self.time.ndim != 1:
            raise ValueError("`time` must be a 1D NumPy array, but got ndim={}.".format(self.time.ndim))

        array_fields = {
            "true": self.true,
            "true_label": self.true_label,
            "pred_logit": self.pred_logit,
            "pred_prob": self.pred_prob,
            "pred_label": self.pred_label,
        }
        for field_name, field_value in array_fields.items():
            if not isinstance(field_value, np.ndarray):
                raise ValueError("`{}` must be a NumPy array.".format(field_name))
            if field_value.ndim != 1:
                raise ValueError(
                    "`{}` must be a 1D NumPy array, but got ndim={}.".format(
                        field_name,
                        field_value.ndim,
                    )
                )
            if field_value.shape != self.time.shape:
                raise ValueError(
                    "The shape of `{}` ({}) does not match the shape of `time` ({}).".format(
                        field_name,
                        field_value.shape,
                        self.time.shape,
                    )
                )

        if not np.all(np.isfinite(self.true)):
            raise ValueError("`true` must contain only finite values.")
        if not np.all(np.isin(self.true_label, [0.0, 1.0])):
            raise ValueError("`true_label` must contain only 0.0 and 1.0 values.")

        finite_prob = self.pred_prob[np.isfinite(self.pred_prob)]
        if finite_prob.size > 0 and not np.all((0.0 <= finite_prob) & (finite_prob <= 1.0)):
            raise ValueError("Finite values in `pred_prob` must be in [0.0, 1.0].")

        finite_pred_label = self.pred_label[np.isfinite(self.pred_label)]
        if finite_pred_label.size > 0 and not np.all(np.isin(finite_pred_label, [0.0, 1.0])):
            raise ValueError("Finite values in `pred_label` must contain only 0.0 and 1.0.")

    def to_dataframe(self) -> pd.DataFrame:
        """Convert this classifier result into a prediction table.

        Returns:
            A dataframe with ``sample_index`` and ``time`` columns, followed by
            original target values, true labels, predicted labels, logits, and
            positive-class probabilities.
        """
        frame = pd.DataFrame()
        frame["sample_index"] = np.arange(self.time.shape[0], dtype=int)
        frame["time"] = self.time
        frame["{}_true".format(self.target_var_name)] = self.true
        frame["{}_label_true".format(self.target_var_name)] = self.true_label
        frame["{}_label_pred".format(self.target_var_name)] = self.pred_label
        frame["{}_logit".format(self.target_var_name)] = self.pred_logit
        frame["{}_probability".format(self.target_var_name)] = self.pred_prob
        return frame


@dataclass
class ClassificationEvaluator:
    """Collect and summarize binary classifier predictions for one fitted model.

    The evaluator owns the fitted model, normalization statistics, and
    inference settings. The classifier model is expected to emit one logit per
    input window.

    Args:
        model: Fitted torch binary-classification model.
        device: Torch device used for inference.
        batch_size: Torch mini-batch size used during prediction collection.
        means: Training-fold per-variable means used to inverse-standardize
            continuous target values.
        stds: Training-fold per-variable standard deviations used to
            inverse-standardize continuous target values.
        threshold: Original-scale threshold used to convert continuous target
            values into binary true labels.
    """

    model: torch.nn.Module
    device: torch.device
    batch_size: int
    means: pd.Series
    stds: pd.Series
    threshold: float

    def collect_predictions(self, dataset: SlicedSequenceDataset) -> list[ClassifierPredictionResult]:
        """Collect segment-level binary classifier prediction results.

        Args:
            dataset: Standardized sliced sequence dataset with built target
                arrays and segment windows.

        Returns:
            One ``ClassifierPredictionResult`` per non-empty dataset segment.
            Returned arrays cover the full segment length; the initial
            ``dataset.input_len`` prediction rows are left as ``NaN`` because
            no complete input window exists for those timestamps.
        """
        if dataset.target_arrays is None:
            raise ValueError("Dataset target arrays are not built.")

        self.model.eval()
        results: list[ClassifierPredictionResult] = []
        target_var_name = dataset.target_var_names[0]

        with torch.no_grad():
            for segment_index in range(dataset.get_num_segments()):
                inputs, _ = dataset.get_segment_windows(segment_index)
                if inputs.shape[0] == 0:
                    continue

                time_values = dataset.get_segment_time(segment_index)
                true_array = np.asarray(
                    inverse_standardize_values(
                        dataset.target_arrays[segment_index],
                        [target_var_name],
                        self.means,
                        self.stds,
                    ),
                    dtype=np.float32,
                ).reshape(-1)
                true_label_array = (true_array > float(self.threshold)).astype(np.float32)

                logit_array = np.full(true_array.shape, np.nan, dtype=np.float32)
                probability_array = np.full(true_array.shape, np.nan, dtype=np.float32)
                pred_label_array = np.full(true_array.shape, np.nan, dtype=np.float32)

                logit_batches: list[np.ndarray] = []
                for batch_start in range(0, inputs.shape[0], self.batch_size):
                    batch_inputs = inputs[batch_start:batch_start + self.batch_size].to(self.device)
                    batch_logits = self.model(batch_inputs)
                    logit_batches.append(
                        batch_logits.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=False)
                    )

                valid_logits = np.concatenate(logit_batches, axis=0)
                valid_probabilities = 1.0 / (1.0 + np.exp(-valid_logits))
                valid_pred_labels = (valid_probabilities >= 0.5).astype(np.float32)

                logit_array[dataset.input_len:] = valid_logits
                probability_array[dataset.input_len:] = valid_probabilities
                pred_label_array[dataset.input_len:] = valid_pred_labels

                results.append(
                    ClassifierPredictionResult(
                        target_var_name=target_var_name,
                        time=time_values,
                        true=true_array,
                        true_label=true_label_array,
                        pred_logit=logit_array,
                        pred_prob=probability_array,
                        pred_label=pred_label_array,
                    )
                )

        if not results:
            raise ValueError("The classifier prediction dataset is empty.")

        return results

    @classmethod
    def summarize_classifier_prediction_metrics(
        cls,
        results: list[ClassifierPredictionResult],
    ) -> dict[str, float]:
        """Compute split-level classifier metrics from segment-level results.

        Metrics are computed after dropping rows with non-finite predicted
        labels, which correspond to timestamps without enough preceding input
        history. The returned dictionary includes F1, accuracy, precision,
        recall, specificity, true/predicted positive rates, confusion-matrix
        counts, and sample count.

        Args:
            results: Segment-level classifier prediction results from one
                evaluation split.

        Returns:
            A flat metric dictionary for the binary classifier.

        Raises:
            ValueError: If no prediction results are provided, results refer to
            different targets, or no finite predictions are available.
        """
        if not results:
            raise ValueError("At least one classifier prediction result is required.")

        reference_target = results[0].target_var_name
        for result in results:
            if result.target_var_name != reference_target:
                raise ValueError(
                    "All classifier prediction results must share the same target. "
                    "Expected {!r}, but got {!r}.".format(
                        reference_target,
                        result.target_var_name,
                    )
                )

        true_labels_full = np.concatenate([result.true_label for result in results], axis=0)
        predicted_labels_full = np.concatenate([result.pred_label for result in results], axis=0)

        valid_mask = np.isfinite(predicted_labels_full)
        if not bool(valid_mask.any()):
            raise ValueError("No valid classifier predictions were found.")

        true_labels = true_labels_full[valid_mask].astype(np.float32, copy=False)
        predicted_labels = predicted_labels_full[valid_mask].astype(np.float32, copy=False)

        true_positive = float(np.sum((true_labels == 1.0) & (predicted_labels == 1.0)))
        false_positive = float(np.sum((true_labels == 0.0) & (predicted_labels == 1.0)))
        true_negative = float(np.sum((true_labels == 0.0) & (predicted_labels == 0.0)))
        false_negative = float(np.sum((true_labels == 1.0) & (predicted_labels == 0.0)))

        sample_count = float(true_labels.shape[0])
        accuracy = (true_positive + true_negative) / sample_count
        precision = true_positive / max(true_positive + false_positive, 1.0)
        recall = true_positive / max(true_positive + false_negative, 1.0)
        specificity = true_negative / max(true_negative + false_positive, 1.0)
        f1 = 0.0 if precision + recall <= 0.0 else 2.0 * precision * recall / (precision + recall)

        return {
            "f1": float(f1),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "positive_rate_true": float(np.mean(true_labels)),
            "positive_rate_pred": float(np.mean(predicted_labels)),
            "specificity": float(specificity),
            "tp": true_positive,
            "fp": false_positive,
            "tn": true_negative,
            "fn": false_negative,
            "sample_count": sample_count,
        }
