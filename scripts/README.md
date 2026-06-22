# Post-Analysis Scripts

Scripts in this directory operate on artifacts produced by experiment runs.

## Analysis Scripts

### Regression-as-Classifier Evaluation

Evaluate how well a regression model's point predictions perform as a threshold-based binary classifier. The script reads the same test-prediction CSV files produced by `--train-regressor`, converts continuous `<target>_pred` values to binary labels using `--threshold`, and computes per-fold and overall classification metrics.

```bash
python scripts/eval_regressor_as_classifier.py \
  --experiment_dir outputs/<timestamp>_<name> \
  --target NOx --threshold 30.0
```

| Argument           | Description                                                                    |
| ------------------ | ------------------------------------------------------------------------------ |
| `--experiment_dir` | Experiment output directory containing `fold_*/test_predictions/segment_*.csv` |
| `--target`         | Target variable name (expects `<target>_true` and `<target>_pred` columns)     |
| `--threshold`      | Numeric threshold: `true_value > threshold` defines the positive class         |

Expected prediction layout:

```text
<experiment_dir>/
  fold_1/test_predictions/segment_*.csv
  fold_2/test_predictions/segment_*.csv
  ...
```

Rows where either `_true` or `_pred` is not finite are silently skipped. The JSON output reports the following metrics for each fold and for the aggregated dataset:

| Metric                 | Definition                                        |
| ---------------------- | ------------------------------------------------- |
| `accuracy`             | (TP + TN) / total                                 |
| `precision`            | TP / (TP + FP)                                    |
| `recall`               | TP / (TP + FN)                                    |
| `specificity`          | TN / (TN + FP)                                    |
| `f1`                   | Harmonic mean of precision and recall             |
| `positive_rate_true`   | Fraction of true-positive samples (class balance) |
| `positive_rate_pred`   | Fraction of predicted-positive samples            |
| `tp`, `fp`, `tn`, `fn` | Raw confusion-matrix counts                       |

Output:

```text
<experiment_dir>/post_analysis/classification_from_regression_<target>.json
```

### Range-Specific Regression Errors

Compute regression error statistics restricted to a target-value range, plus severe threshold-crossing error ratios. "Severe" errors are directional misjudgments that cross the entire `[low, high]` band — for example, predicting below `low` when the true value is above `high` (severe underestimation).

```bash
python scripts/eval_regression_threshold_neighbourhood.py \
  --experiment_dir outputs/<timestamp>_<name> \
  --target NOx --low 25.0 --high 35.0
```

| Argument           | Description                                                                    |
| ------------------ | ------------------------------------------------------------------------------ |
| `--experiment_dir` | Experiment output directory containing `fold_*/test_predictions/segment_*.csv` |
| `--target`         | Target variable name (expects `<target>_true` and `<target>_pred` columns)     |
| `--low`            | Lower bound of the neighbourhood (must be < `--high`)                          |
| `--high`           | Upper bound of the neighbourhood                                               |

The script computes per-fold and overall statistics:

| Metric                         | Definition                                                                    |
| ------------------------------ | ----------------------------------------------------------------------------- |
| `range_rmse`                   | RMSE for rows where `true ∈ [low, high]` (`null` if no samples fall in range) |
| `range_mae`                    | MAE for rows where `true ∈ [low, high]`                                       |
| `range_sample_count`           | Number of in-range samples                                                    |
| `range_sample_count_ratio`     | Fraction of total valid samples that fall in range                            |
| `severe_overestimation_ratio`  | Fraction of rows where `true < low` and `pred > high`                         |
| `severe_underestimation_ratio` | Fraction of rows where `true > high` and `pred < low`                         |

Output:

```text
<experiment_dir>/post_analysis/range_errors_<target>_low_<low>_high_<high>.json
```

### Prediction Interval Coverage

Evaluate empirical confidence-interval coverage for uncertainty-quantification experiments (MC Dropout or deep ensembles). The script reads prediction CSVs containing `<target>_true`, `<target>_pred`, and `<target>_std` columns, converts each quantile pair to normal z-scores, constructs intervals as `pred + z_lower * std` … `pred + z_upper * std`, and checks whether the true value falls inside.

```bash
python scripts/eval_interval_coverage.py \
  --experiment_dir outputs/<timestamp>_<name> \
  --interval 0.005 0.995 \
  --interval 0.025 0.975
```

| Argument                 | Description                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `--experiment_dir`       | Experiment output directory (supports both `fold_*/test_predictions/` and `ensemble/test_predictions/` layouts) |
| `--interval LOWER UPPER` | Prediction-interval quantile bounds (repeatable)                                                                |

Targets are auto-detected: any column ending in `_std` that has corresponding `_true` and `_pred` columns is treated as an uncertainty target. Rows with non-finite true, pred, or std values are skipped. Negative finite std values raise an error.

Expected prediction layouts (both supported):

```text
<experiment_dir>/
  fold_1/test_predictions/segment_*.csv
  fold_2/test_predictions/segment_*.csv

<experiment_dir>/
  ensemble/test_predictions/segment_*.csv
```

For each target and interval, the JSON output reports:

| Metric                   | Definition                                                    |
| ------------------------ | ------------------------------------------------------------- |
| `coverage`               | Fraction of samples where `true ∈ [lower_bound, upper_bound]` |
| `covered_count`          | Absolute number of covered samples                            |
| `average_interval_width` | Mean of `upper_bound − lower_bound`                           |

Output:

```text
<experiment_dir>/post_analysis/confidence_interval_coverage.json
```

## Plotting Scripts

### Prediction Time-Series Plots

Generate Chinese-labeled time-series plots from regression test-prediction CSV files. For each fold (or ensemble) and each segment, the script plots every target variable's true-vs-predicted curve. If quantile columns are present, it renders nested prediction-interval bands around the median. If a `_std` column is present, it draws ±1σ / ±2σ / ±3σ bands.

```bash
python scripts/plot_timeseries_prediction_cn.py \
  --experiment_dir outputs/<timestamp>_<name>
```

Expected prediction layout:

```text
<experiment_dir>/
  fold_1/test_predictions/segment_*.csv
  fold_2/test_predictions/segment_*.csv
  ...
  ensemble/test_predictions/segment_*.csv    # optional
```

Each CSV must contain a `time` column, plus `<var>_true` and `<var>_pred` column pairs. Quantile columns (`<var>_q0_005`, etc.) and standard-deviation columns (`<var>_std`) are detected automatically.

Output:

```text
<experiment_dir>/cn_visualization/
  fold_1/<variable>/segment_*.png
  fold_2/<variable>/segment_*.png
  ...
  ensemble/<variable>/segment_*.png         # if ensemble output exists
```

### Preprocessing Before-After Plots

Plot raw-vs-processed time-series comparisons from a preprocessing cache, one variable per figure. Raw data is overlaid in translucent blue and the processed (denoised, smoothed) result in red, making it easy to verify that the preprocessing pipeline preserved trends while suppressing noise.

```bash
python scripts/plot_cache_timeseries_cn.py \
  --cache_dir cache/<name>
```

If the raw data directory cannot be resolved from `cache/<name>/config.yml`, pass it explicitly:

```bash
python scripts/plot_cache_timeseries_cn.py \
  --cache_dir cache/<name> \
  --raw_data_dir data/FangKuai_01
```

Output:

```text
<cache_dir>/timeseries_cn/<variable>/segment_*.png
```

### Correlation Heatmap Plots

Generate Chinese-labeled heatmap figures from the correlation CSV files produced during preprocessing. The script reads three matrices from `<cache_dir>/heatmaps/`:

| Source CSV                 | Output PNG                 | Description                                      |
| -------------------------- | -------------------------- | ------------------------------------------------ |
| `pearson_correlation.csv`  | `pearson_correlation.png`  | Pearson correlation coefficients (−1 to 1)       |
| `spearman_correlation.csv` | `spearman_correlation.png` | Spearman rank correlation coefficients (−1 to 1) |
| `mutual_information.csv`   | `mutual_information.png`   | Mutual information (≥ 0)                         |

Variable names are translated to Chinese using the mapping defined in the script. Each cell displays its numeric value.

```bash
python scripts/plot_cache_heatmaps_cn.py \
  --cache_dir cache/<name>
```

Output:

```text
<cache_dir>/heatmaps_cn/pearson_correlation.png
<cache_dir>/heatmaps_cn/spearman_correlation.png
<cache_dir>/heatmaps_cn/mutual_information.png
```

### Raw Target-Variable Time Series

Plot a single target variable's raw time series, split into continuous segments. This script reads directly from raw CSV data (not from a cache), deduplicates timestamps, segments by time continuity, and renders one figure per segment. It is useful for inspecting raw data quality before running the full preprocessing pipeline.

```bash
python scripts/plot_raw_timeseries_cn.py \
  --raw_data_dir data/FangKuai_01 \
  --target NOx \
  --output_dir figures/raw_nox_timeseries
```

| Argument                    | Description                                                    |
| --------------------------- | -------------------------------------------------------------- |
| `--raw_data_dir`            | Directory containing raw CSV files                             |
| `--target`                  | Target variable name (must match a column in the raw CSVs)     |
| `--output_dir`              | Directory where figures are written                            |
| `--time_interval_threshold` | Max gap in seconds before starting a new segment (default: 30) |
| `--dpi`                     | Figure output DPI (default: 200)                               |

Output file naming:

```text
<output_dir>/<target>_raw_timeseries_segment_<N>_<start_time>_<end_time>.png
```
