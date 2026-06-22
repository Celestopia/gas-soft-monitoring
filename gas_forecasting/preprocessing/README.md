# Data Preprocessing Package

This module contains **data preprocessing helpers**.

## Folder Structure

```text
preprocessing/
├── __init__.py
├── clipping.py
├── data_reading.py
├── filtering.py
├── interpolation.py
├── segmentation.py
├── smoothing.py
├── wavelet_denoising.py
├── correlation.py
├── visualization.py
└── README.md
```

## Canonical DataFrame Format

`CanonicalDataFrame` is a type alias for pandas dataframes that follow the canonical format defined in `check_df`.

Functions annotated with `CanonicalDataFrame` require the project-specific
format and call `check_df(...)` inside to validate format contract.

A canonical dataframe must satisfy these rules:

1. It is a non-empty pandas `DataFrame`.
2. Columns are a one-level index of non-empty, unique variable names.
3. The first column is the timestamp column, which
   - has pandas datetime dtype,
   - contains no missing values,
   - contains integer-second timestamps,
   - is sorted in ascending order,
   - may contain duplicate timestamps until `filter_repetitive_time(...)` is applied.
4. All non-time columns are numeric.
5. All non-time columns contain no missing values.
