"""Shared fixture helpers for experiment control-flow tests."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from pathlib import Path

import pandas as pd

from gas_forecasting.utils.config import load_config, _validate_config
from gas_forecasting.utils.format import set_namespace_value
from gas_forecasting.utils.logging import reset_root_logger


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "gas_forecasting" / "config" / "default.yml"
TEST_OUTPUT_ROOT = REPO_ROOT / "test_outputs"

TIME_COLUMN = "Timestamp"
VARIABLE_NAMES = [
    TIME_COLUMN,
    "Boiler pressure",
    "Boiler water temperature",
    "Feedback value of combustion load",
    "Instantaneous steam flow rate",
    "Instantaneous flow rate of natural gas",
    "Natural gas intake pressure",
    "Natural gas inlet temperature",
    "Fan frequency",
    "Gas servo opening",
    "Air servo opening",
    "Air temperature",
    "Air humidity",
    "Air pressure",
    "CO",
    "CO2",
    "NOx",
    "O2",
    "Flue gas temperature",
]
VARIABLE_UNITS = [
    "",
    "MPa",
    "degC",
    "%",
    "t/h",
    "m3/h",
    "kPa",
    "degC",
    "Hz",
    "%",
    "%",
    "degC",
    "%",
    "kPa",
    "ppm",
    "%",
    "mg/m³",
    "%",
    "degC",
]


def reset_directory(path: Path) -> None:
    """Remove and recreate one test-owned directory."""
    reset_root_logger()
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def remove_path(path: Path) -> None:
    """Remove one test-owned file or directory if it exists."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def build_sample_frame(segment_index: int, row_count: int, start_time: str) -> pd.DataFrame:
    """Build one deterministic gas-process dataframe."""
    time_values = pd.date_range(start=start_time, periods=row_count, freq="s")
    rows = []
    for row_index, timestamp in enumerate(time_values):
        rows.append(
            {
                TIME_COLUMN: timestamp,
                "Boiler pressure": 1.0 + 0.03 * segment_index + 0.005 * row_index,
                "Boiler water temperature": 72.0 + segment_index + 0.10 * row_index,
                "Feedback value of combustion load": 22.0 + segment_index + 0.25 * row_index,
                "Instantaneous steam flow rate": 5.0 + 0.10 * segment_index + 0.02 * row_index,
                "Instantaneous flow rate of natural gas": 36.0 + segment_index + 0.15 * row_index,
                "Natural gas intake pressure": 2.2 + 0.02 * segment_index + 0.003 * row_index,
                "Natural gas inlet temperature": 19.0 + 0.05 * row_index,
                "Fan frequency": 31.0 + 0.20 * segment_index + 0.05 * row_index,
                "Gas servo opening": 43.0 + 0.30 * segment_index + 0.08 * row_index,
                "Air servo opening": 47.0 + 0.20 * segment_index + 0.07 * row_index,
                "Air temperature": 24.0 + 0.02 * row_index,
                "Air humidity": 38.0 + 0.10 * segment_index + 0.03 * row_index,
                "Air pressure": 101.0 + 0.02 * segment_index + 0.004 * row_index,
                "CO": 8.0 + 0.15 * segment_index + 0.04 * row_index,
                "CO2": 3.1 + 0.02 * segment_index + 0.01 * row_index,
                "NOx": 12.0 + 0.20 * segment_index + 0.35 * row_index,
                "O2": 4.8 - 0.03 * segment_index - 0.01 * row_index,
                "Flue gas temperature": 142.0 + 0.5 * segment_index + 0.20 * row_index,
            }
        )
    return pd.DataFrame(rows, columns=VARIABLE_NAMES)


def write_source_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write one raw source CSV with name and unit rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data_frame = frame.copy()
    data_frame[TIME_COLUMN] = data_frame[TIME_COLUMN].dt.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("{}\n".format(",".join(VARIABLE_NAMES)))
        handle.write("{}\n".format(",".join(VARIABLE_UNITS)))
        data_frame.to_csv(handle, index=False, header=False)


def prepare_raw_preprocess_data(raw_dir: Path) -> None:
    """Create multiple raw source CSV files for the preprocessing pipeline."""
    reset_directory(raw_dir)
    first_frame = build_sample_frame(0, 18, "2026-01-01 00:00:00")
    first_frame.loc[8, "NOx"] = 250.0
    first_frame.loc[8, "CO"] = 250.0
    first_frame.loc[8, "CO2"] = 25.0
    write_source_csv(
        raw_dir / "sample_source_001.csv",
        first_frame,
    )
    write_source_csv(
        raw_dir / "sample_source_002.csv",
        build_sample_frame(1, 18, "2026-01-01 01:00:00"),
    )


def prepare_training_cache(cache_dir: Path) -> None:
    """Create a prepared segment cache consumed by classifier and regressor flows."""
    reset_directory(cache_dir)
    data_dir = cache_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for segment_index in range(4):
        frame = build_sample_frame(
            segment_index,
            20,
            "2026-01-02 {:02d}:00:00".format(segment_index),
        )
        frame.to_csv(data_dir / "segment_{}.csv".format(segment_index + 1), index=False)

    metadata = {
        "variable_names": VARIABLE_NAMES,
        "variable_units": VARIABLE_UNITS,
        "variable_unit_map": {
            variable_name: variable_unit
            for variable_name, variable_unit in zip(VARIABLE_NAMES, VARIABLE_UNITS)
        },
    }
    with (cache_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


def load_test_config():
    """Load a fresh validated copy of the default experiment config."""
    return load_config(str(DEFAULT_CONFIG_PATH))


def build_preprocess_config(raw_dir: Path, cache_dir: Path):
    """Build a small preprocessing config that writes its cache under test_outputs."""
    config = deepcopy(load_test_config())
    set_namespace_value(config, "data.data_dir", str(raw_dir))
    set_namespace_value(config, "data.cache_dir", str(cache_dir))
    set_namespace_value(config, "preprocessing.segment_filter.min_rows", 12)
    set_namespace_value(config, "preprocessing.segment_filter.startup_rows_to_remove", 2)
    set_namespace_value(config, "preprocessing.unstable_filter.targets.NOx", 10.0)
    set_namespace_value(config, "preprocessing.extreme_value_filter.targets.NOx", 300.0)
    set_namespace_value(config, "preprocessing.split.max_segment_length", 100)
    set_namespace_value(config, "preprocessing.denoise.level", 1)
    set_namespace_value(config, "preprocessing.smooth.method", "moving_average")
    set_namespace_value(config, "preprocessing.smooth.window_size", 3)
    _validate_config(config)
    return config


def build_classifier_config(cache_dir: Path, output_root: Path):
    """Build a CUDA classifier integration config with reduced data dimensions."""
    config = deepcopy(load_test_config())
    _apply_common_training_overrides(config, cache_dir, output_root)
    set_namespace_value(config, "experiment.name", "classifier_control_flow")
    set_namespace_value(config, "training.regression.enabled", False)
    set_namespace_value(config, "training.classification.enabled", True)
    set_namespace_value(config, "training.classification.threshold", 15.0)
    _validate_config(config)
    return config


def build_regressor_config(cache_dir: Path, output_root: Path, extension_name: str | None):
    """Build a CUDA regressor integration config for one extension mode."""
    config = deepcopy(load_test_config())
    _apply_common_training_overrides(config, cache_dir, output_root)
    experiment_name = "regressor_control_flow"
    if extension_name is not None:
        experiment_name = "{}_{}".format(experiment_name, extension_name)
    set_namespace_value(config, "experiment.name", experiment_name)
    set_namespace_value(config, "training.regression.enabled", True)
    set_namespace_value(config, "training.classification.enabled", False)
    set_namespace_value(config, "extension.name", extension_name)
    set_namespace_value(config, "extension.registry.bayesian_uncertainty.mc_samples", 3)
    set_namespace_value(config, "extension.registry.quantile_regression.quantiles", [0.1, 0.5, 0.9])
    _validate_config(config)
    return config


def build_classical_regressor_config(cache_dir: Path, output_root: Path, model_name: str = "ridge"):
    """Build a CPU classical-regressor integration config with reduced dimensions."""
    config = deepcopy(load_test_config())
    _apply_common_training_overrides(config, cache_dir, output_root)
    set_namespace_value(config, "experiment.name", "classical_regressor_control_flow")
    set_namespace_value(config, "model.name", model_name)
    set_namespace_value(config, "model.pool_size", 2)
    set_namespace_value(config, "training.regression.enabled", True)
    set_namespace_value(config, "training.classification.enabled", False)
    set_namespace_value(config, "training.trainer.device", "cpu")
    set_namespace_value(config, "extension.name", None)
    _validate_config(config)
    return config


def build_ensemble_regressor_config(cache_dir: Path, output_root: Path):
    """Build a CPU ensemble-regressor integration config with reduced dimensions."""
    config = deepcopy(load_test_config())
    _apply_common_training_overrides(config, cache_dir, output_root)
    set_namespace_value(config, "experiment.name", "ensemble_regressor_control_flow")
    set_namespace_value(config, "training.regression.enabled", True)
    set_namespace_value(config, "training.classification.enabled", False)
    set_namespace_value(config, "training.trainer.device", "cpu")
    set_namespace_value(config, "extension.name", "ensemble_uncertainty")
    set_namespace_value(config, "extension.registry.ensemble_uncertainty.ensemble_size", 2)
    set_namespace_value(config, "extension.registry.ensemble_uncertainty.seed_stride", 100)
    set_namespace_value(config, "extension.registry.ensemble_uncertainty.train_ratio", 0.5)
    _validate_config(config)
    return config


def _apply_common_training_overrides(config, cache_dir: Path, output_root: Path) -> None:
    """Apply shared fast-path training settings without changing the CUDA device."""
    set_namespace_value(config, "data.cache_dir", str(cache_dir))
    set_namespace_value(config, "experiment.output_root", str(output_root))
    set_namespace_value(config, "model.name", "mlp")
    set_namespace_value(config, "model.input_len", 4)
    set_namespace_value(config, "model.pred_len", 1)
    set_namespace_value(config, "model.registry.mlp.hidden_dims", [8])
    set_namespace_value(config, "model.registry.mlp.dropout", 0.1)
    set_namespace_value(config, "training.splitter.num_folds", 2)
    set_namespace_value(config, "training.splitter.shuffle_segments", True)
    set_namespace_value(config, "training.trainer.batch_size", 32)
    set_namespace_value(config, "training.trainer.num_epochs", 3)
    set_namespace_value(config, "training.trainer.early_stopping_min_epochs", 3)
    set_namespace_value(config, "training.trainer.num_workers", 0)
    set_namespace_value(config, "training.scheduler.enabled", False)
    set_namespace_value(config, "visualization.enabled", False)
    set_namespace_value(config, "evaluation.save_test_predictions", True)
