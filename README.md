# Gas Soft Monitoring Undergraduate Thesis Project

This is the codebase of my undergraduate thesis project titled "Data-Driven Soft Monitoring Method for Combustion Equipment Emissions".

## Quick Start

```bash
# 1. Run the data preprocessing pipeline
python main.py --preprocess

# 2. Train a regressor with specified model name and experiment name
python main.py --train-regressor \
  --model-name cnn_lstm \
  --experiment-name cnn_lstm_regressor

# 3. Run the full experiment suite (may require ~10h)
./run.sh
```

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ and PyTorch with CUDA support are required.

## CLI Usage

All pipelines are launched from `main.py`. Behaviour is controlled through a YAML configuration file and CLI arguments. CLI arguments override the corresponding config values.

```
python main.py [--config PATH] [--data-dir DIR] [--cache-dir DIR]
               [--preprocess]
               [--train-regressor] [--train-classifier]
               [--model-name NAME] [--experiment-name NAME]
               [--extension EXT] [--set KEY=VALUE ...]
```

| Flag                 | Description                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------- |
| `--config`           | Path to the YAML config file ([`gas_forecasting/config/default.yml`](gas_forecasting/config/default.yml)) |
| `--data-dir`         | Directory containing raw CSV data files                                                                   |
| `--cache-dir`        | Directory for preprocessed data (written by `--preprocess`, read by training)                             |
| `--preprocess`       | Run the full preprocessing pipeline                                                                       |
| `--train-regressor`  | Train and evaluate a regression model                                                                     |
| `--train-classifier` | Train and evaluate a binary classification model                                                          |
| `--model-name`       | Model identifier (see supported models below)                                                             |
| `--experiment-name`  | Custom name appended to the timestamped output directory                                                  |
| `--extension`        | Activate an experiment extension (see extensions below)                                                   |
| `--set KEY=VALUE`    | Override any nested configuration key (repeatable)                                                        |

### Preprocessing

```bash
python main.py --preprocess
```

This runs the full preprocessing pipeline, including timestamp deduplication, value clipping, continuous-segment splitting, unstable/extreme segment removal, missing-value interpolation, wavelet denoising, Gaussian smoothing, and sliding-window sample construction. Outputs are written to the configured `cache_dir`.

### Training

**Regression:**

```bash
# Deep learning models (PyTorch)
python main.py --train-regressor --model-name cnn_lstm
python main.py --train-regressor --model-name lstm
python main.py --train-regressor --model-name cnn
python main.py --train-regressor --model-name tcn
python main.py --train-regressor --model-name mlp

# Classical / sklearn models
python main.py --train-regressor --model-name linear
python main.py --train-regressor --model-name xgboost
python main.py --train-regressor --model-name random_forest
python main.py --train-regressor --model-name ridge
python main.py --train-regressor --model-name lasso
python main.py --train-regressor --model-name elasticnet
python main.py --train-regressor --model-name svr
```

> Warning: The computational complexity of `random_forest`, `xgboost` and `svr` may be too large. These models couldn't be trained in reasonable time with the current code and data.

**Classification:**

```bash
python main.py --train-classifier --model-name cnn_lstm
```

By default the classifier threshold is 30 mg/m³, and the positive class weight is automatically determined by the ratio of positive and negative samples in the dataset. Positive class weight can be manually configured via the config file or `--set`:

```bash
python main.py --train-classifier --model-name cnn_lstm \
  --set training.classification.loss.auto_pos_weight=false \
  --set training.classification.loss.pos_weight=10
```

### Extensions

Extensions modify the training objective or inference behaviour. Pass `--extension` with one of the registered names:

| Extension                | Description                                                                 |
| ------------------------ | --------------------------------------------------------------------------- |
| `gaussian_weighted_loss` | Gaussian-weighted loss near the threshold                                   |
| `quantile_regression`    | Simultaneous multi-quantile output for prediction intervals                 |
| `bayesian_uncertainty`   | MC Dropout for approximate Bayesian predictive uncertainty                  |
| `ensemble_uncertainty`   | Deep ensemble trained with distinct seeds and data splits                   |
| `interval_weighted_loss` | Piecewise-constant interval weights as an alternative to Gaussian weighting |

```bash
# Threshold-sensitive regression
python main.py --train-regressor --model-name cnn_lstm \
  --experiment-name gaussian_weighted_loss \
  --extension gaussian_weighted_loss

python main.py --train-regressor --model-name cnn_lstm \
  --experiment-name interval_weighted_loss \
  --extension interval_weighted_loss

# Uncertainty quantification
python main.py --train-regressor --model-name cnn_lstm \
  --experiment-name quantile_regression \
  --extension quantile_regression

python main.py --train-regressor --model-name cnn_lstm \
  --experiment-name bayesian_uncertainty \
  --extension bayesian_uncertainty

python main.py --train-regressor --model-name cnn_lstm \
  --experiment-name ensemble_uncertainty \
  --extension ensemble_uncertainty
```

### CLI Overrides of Configuration

Any nested YAML key of the configuration file ([`gas_forecasting/config/default.yml`](gas_forecasting/config/default.yml)) can be overridden from the CLI:

```bash
# Change the emission threshold
python main.py --train-classifier --model-name cnn_lstm \
  --set training.classification.threshold=50.0

# Adjust training hyperparameters
python main.py --train-regressor --model-name cnn_lstm \
  --set training.trainer.num_epochs=100 \
  --set training.optimizer.learning_rate=0.0001
```

## Supported Models

| Name            | Backend | Description                                      |
| --------------- | ------- | ------------------------------------------------ |
| `cnn_lstm`      | PyTorch | CNN encoder + LSTM sequence encoder (main model) |
| `cnn`           | PyTorch | 1-D convolutional network                        |
| `lstm`          | PyTorch | Bidirectional LSTM                               |
| `tcn`           | PyTorch | Temporal convolutional network                   |
| `mlp`           | PyTorch | Multi-layer perceptron                           |
| `linear`        | sklearn | Ridge linear regression                          |
| `ridge`         | sklearn | Ridge regression with L2 penalty                 |
| `lasso`         | sklearn | Lasso regression with L1 penalty                 |
| `elasticnet`    | sklearn | Elastic Net                                      |
| `svr`           | sklearn | Support vector regression                        |
| `random_forest` | sklearn | Random forest regressor                          |
| `xgboost`       | XGBoost | Gradient-boosted trees                           |

## Post-Analysis Scripts

Scripts under `scripts/` operate on experiment outputs to generate post analysis results. See [scripts/README.md](scripts/README.md) for full usage details.

| Script                                       | Description                                                                                                               |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `eval_regressor_as_classifier.py`            | Evaluate regression predictions as a threshold-based binary classifier (precision, recall, F1, confusion matrix per fold) |
| `eval_regression_threshold_neighbourhood.py` | Compute neighbourhood RMSE and severe directional misjudgment ratios                                                      |
| `eval_interval_coverage.py`                  | Measure empirical confidence-interval coverage for uncertainty-quantification outputs                                     |
| `plot_timeseries_prediction_cn.py`           | Plot true-vs-predicted time series from an experiment output directory in Chinese                                         |
| `plot_cache_timeseries_cn.py`                | Plot raw-vs-processed time-series overlays from a preprocessing cache in Chinese                                          |
| `plot_cache_heatmaps_cn.py`                  | Plot Pearson, Spearman, and mutual-information heatmaps from a preprocessing cache in Chinese                             |
| `plot_raw_timeseries_cn.py`                  | Plot a single raw target variable split into continuous segments in Chinese                                               |

## Visualization Platform

This project also provides a desktop application for browsing experiment outputs interactively. See [gas_visualization/README.md](gas_visualization/README.md) for full usage details and [gas_visualization/PROJECT.md](gas_visualization/PROJECT.md) for architecture and design decisions.

| Page      | Description               |
| --------- | ------------------------- |
| Dashboard | Landing page              |
| Detail    | Data analysis             |
| Realtime  | Simulated live monitoring |

Usage:

```bash
cd gas_visualization
npm install
npm run dev
```

## Miscellaneous

1. Thanks a lot to Codex (GPT-5.4 & GPT-5.5)! The completion of this project highly relies on its assistance.
2. Most of the code in this project are carefully reviewed by me, and I believe they are clean, logical, and well-organized. Several helper modules are purely AI generated without human audit, including the post analysis scripts under `scripts/`, the test scripts under `tests/`, the visualization platform under `gas_visualization/`, some  configuration validation functions, as long as some explanatory comments.
