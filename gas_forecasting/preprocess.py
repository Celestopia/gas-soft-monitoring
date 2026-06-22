"""Data preprocessing pipeline which generates cache for later experiments."""
import os
import logging
import json

import numpy as np
import pandas as pd
import yaml

from .preprocessing.data_reading import read_csv_files
from .preprocessing.segmentation import split_dataframe_by_continuous_time, split_dataframe_by_max_length
from .preprocessing.filtering import (
    filter_segment_with_extreme_values,
    filter_startup_rows,
    filter_repetitive_time,
    filter_unstable_segment,
)
from .preprocessing.clipping import clip_negative_to_zero, clip_outlier
from .preprocessing.correlation import (
    calculate_mutual_information_matrix,
    calculate_pairwise_correlation_matrix,
)
from .preprocessing.interpolation import interpolate_missing_values
from .preprocessing.wavelet_denoising import denoise_dataframe_by_wavelet
from .preprocessing.smoothing import smooth_dataframe
from .preprocessing.visualization import (
    save_preprocessing_histograms,
    save_preprocessing_heatmap,
    save_preprocessing_visualizations,
)
from .utils.format import namespace2dict
from .utils.logging import setup_root_logger


def preprocess(config):
    # Check and create cache directories
    if os.path.exists(config.data.cache_dir):
        raise FileExistsError("Cache directory already exists: {!r}.".format(config.data.cache_dir))
    os.makedirs(config.data.cache_dir)
    segment_data_dir = os.path.join(config.data.cache_dir, "data")
    os.makedirs(segment_data_dir)

    # Set up logger
    setup_root_logger(config.data.cache_dir)

    logging.info("Running data preprocessing pipeline.")
    logging.info("Created cache directory {!r}.".format(config.data.cache_dir))
    logging.info("Created segment data directory {!r}.".format(segment_data_dir))
    
    # Save the used configuration
    config_dict = namespace2dict(config)
    config_save_path = os.path.join(config.data.cache_dir, "config.yml")
    with open(config_save_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config_dict, handle, allow_unicode=True, sort_keys=False)
        logging.info("Configuration saved to {!r}.".format(config_save_path))
    if hasattr(config, "cli_args"):
        cli_args_path = os.path.join(config.data.cache_dir, "cli_args.yml")
        with open(cli_args_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config.cli_args, handle, allow_unicode=True, sort_keys=False)
        logging.info("CLI arguments saved to {!r}.".format(cli_args_path))

    # Load and combine source data
    combined_df, metadata = read_csv_files(config.data.data_dir)
    raw_combined_df = combined_df.copy()
    metadata_path = os.path.join(config.data.cache_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        logging.info("Saved dataset metadata to {!r}.".format(metadata_path))

    # Run data preprocessing pipeline
    outlier_clip_ranges = namespace2dict(config.preprocessing.clipping.outlier_clip_ranges)

    combined_df = filter_repetitive_time(combined_df)
    combined_df = clip_negative_to_zero(
        combined_df,
        target_var_names=config.preprocessing.clipping.non_negative_var_names
    )
    df_segments_raw = split_dataframe_by_continuous_time(
        combined_df,
        time_interval_threshold=config.preprocessing.split.time_interval_threshold,
    )
    
    saved_segment_count = 0
    saved_segment_length_sum = 0
    saved_processed_segments = []
    for i, df_segment_raw in enumerate(df_segments_raw, start=1):
        logging.info(
            "Processing segment {}. Shape: {}. Time: {} -- {}.".format(
                i,
                df_segment_raw.shape,
                df_segment_raw.iloc[0, 0].strftime("%Y-%m-%d %H:%M:%S"),
                df_segment_raw.iloc[-1, 0].strftime("%Y-%m-%d %H:%M:%S"),
            )
        )
        
        df_segment_filtered = filter_startup_rows(
            df_segment_raw,
            min_rows=config.preprocessing.segment_filter.min_rows,
            startup_rows_to_remove=config.preprocessing.segment_filter.startup_rows_to_remove
        )
        if df_segment_filtered is None:
            continue

        df_segment_filtered = interpolate_missing_values(
            df_segment_filtered,
            method=config.preprocessing.interpolation.method,
            precision_seconds=1,
            max_gap_seconds=config.preprocessing.split.time_interval_threshold
        )
        df_segment_filtered = filter_repetitive_time(df_segment_filtered)
        df_segments_filtered = split_dataframe_by_max_length(
            df_segment_filtered,
            max_segment_length=config.preprocessing.split.max_segment_length,
        )

        for df_segment_filtered in df_segments_filtered:
            df_segment_filtered = filter_unstable_segment(
                df_segment_filtered,
                targets=vars(config.preprocessing.unstable_filter.targets),
            )
            if df_segment_filtered is None:
                continue

            df_segment_filtered = filter_segment_with_extreme_values(
                df_segment_filtered,
                targets=vars(config.preprocessing.extreme_value_filter.targets),
            )
            if df_segment_filtered is None:
                continue
    
            df_segment_filtered = clip_outlier(
                df_segment_filtered,
                target_ranges=outlier_clip_ranges,
            )
            df_segment_denoised = denoise_dataframe_by_wavelet(
                df_segment_filtered,
                target_var_names=config.preprocessing.denoise.target_var_names,
                wavelet=config.preprocessing.denoise.wavelet,
                level=config.preprocessing.denoise.level,
                threshold_mode=config.preprocessing.denoise.threshold_mode,
                threshold_method=config.preprocessing.denoise.threshold_method,
                wavelet_mode=config.preprocessing.denoise.wavelet_mode
            )
            df_segment_smoothed = smooth_dataframe(
                df_segment_denoised,
                target_var_names=config.preprocessing.smooth.target_var_names,
                method=config.preprocessing.smooth.method,
                window_size=config.preprocessing.smooth.window_size,
                alpha=config.preprocessing.smooth.alpha,
                sigma=config.preprocessing.smooth.sigma
            )
            df_segment_smoothed = clip_outlier(
                df_segment_smoothed,
                target_ranges=outlier_clip_ranges,
            )

            saved_segment_count += 1
            saved_segment_length_sum += df_segment_smoothed.shape[0]
            output_file_path = os.path.join(segment_data_dir, "segment_{}.csv".format(saved_segment_count))
            df_segment_smoothed.to_csv(output_file_path, index=False)
            logging.info("Saved segment to {!r}.".format(output_file_path))
            saved_processed_segments.append(df_segment_smoothed)

    if saved_segment_count == 0:
        raise ValueError("Preprocessing did not save any segments. Check segment filtering thresholds and source data.")

    logging.info("Preprocessing completed. Total segments saved: {}, Total rows saved: {}".format(saved_segment_count, saved_segment_length_sum))

    # Save data analysis and visualization results
    save_preprocessing_visualizations(
        raw_combined_df=raw_combined_df,
        processed_segments=saved_processed_segments,
        output_dir=os.path.join(config.data.cache_dir, "timeseries"),
    )
    logging.info("Saved preprocessing time-series figures for {} segments.".format(saved_segment_count))

    save_preprocessing_histograms(
        frame=raw_combined_df,
        output_dir=os.path.join(config.data.cache_dir, "histograms", "raw"),
    )
    save_preprocessing_histograms(
        frame=pd.concat(saved_processed_segments, axis=0, ignore_index=True),
        output_dir=os.path.join(config.data.cache_dir, "histograms", "processed"),
    )
    logging.info("Saved aggregate preprocessing histograms for {} segments.".format(saved_segment_count))

    heatmap_dir = os.path.join(config.data.cache_dir, "heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)
    selected_var_names = config.training.input_var_names + config.training.regression.target_var_names
    relationship_frame = pd.concat(
        # Concatenate all processed segments for variable relationship analysis
        [processed_segment.loc[:, selected_var_names] for processed_segment in saved_processed_segments],
        axis=0,
        ignore_index=True,
    ).astype(float).replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    if relationship_frame.empty:
        raise ValueError("No finite rows are available for input-output relationship calculation.")

    pearson_matrix = calculate_pairwise_correlation_matrix(
        relationship_frame=relationship_frame,
        input_var_names=config.training.input_var_names,
        output_var_names=config.training.regression.target_var_names,
        method="pearson",
    )
    save_preprocessing_heatmap(
        matrix=pearson_matrix,
        output_path=os.path.join(heatmap_dir, "pearson_correlation.png"),
        title="Pearson Correlation",
        colorbar_label="Correlation",
        vmin=-1.0,
        vmax=1.0,
        cmap="coolwarm",
    )

    spearman_matrix = calculate_pairwise_correlation_matrix(
        relationship_frame=relationship_frame,
        input_var_names=config.training.input_var_names,
        output_var_names=config.training.regression.target_var_names,
        method="spearman",
    )
    save_preprocessing_heatmap(
        matrix=spearman_matrix,
        output_path=os.path.join(heatmap_dir, "spearman_correlation.png"),
        title="Spearman Correlation",
        colorbar_label="Correlation",
        vmin=-1.0,
        vmax=1.0,
        cmap="coolwarm",
    )

    mutual_information_matrix = calculate_mutual_information_matrix(
        relationship_frame=relationship_frame,
        input_var_names=config.training.input_var_names,
        output_var_names=config.training.regression.target_var_names,
        random_state=config.training.seed,
    )
    save_preprocessing_heatmap(
        matrix=mutual_information_matrix,
        output_path=os.path.join(heatmap_dir, "mutual_information.png"),
        title="Mutual Information",
        colorbar_label="Mutual Information",
        vmin=0.0,
        vmax=None,
        cmap="coolwarm",
    )
    logging.info("Saved preprocessing input-output relationship heatmaps.")

    return 0
