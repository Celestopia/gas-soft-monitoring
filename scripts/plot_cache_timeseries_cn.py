"""Generate Chinese-labeled preprocessing time-series plots from one cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gas_forecasting.preprocessing.data_reading import read_csv_files


CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Chinese-labeled raw-vs-processed time-series plots from one preprocessing cache."
    )
    parser.add_argument(
        "--cache_dir",
        required=True,
        type=Path,
        help="Preprocessing cache directory containing data/segment_*.csv.",
    )
    parser.add_argument(
        "--raw_data_dir",
        type=Path,
        default=None,
        help="Optional raw CSV data directory. Overrides data.data_dir in <cache_dir>/config.yml.",
    )
    return parser.parse_args()


def _configure_matplotlib() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = CHINESE_FONT_CANDIDATES
    plt.rcParams["axes.unicode_minus"] = False


def _load_cache_config(cache_dir: Path) -> dict[str, Any]:
    config_path = cache_dir / "config.yml"
    if not config_path.exists():
        return {}

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        return {}
    return config


def _resolve_existing_path(path_value: Path, base_dirs: list[Path]) -> Path | None:
    if path_value.is_absolute() and path_value.exists():
        return path_value
    if path_value.exists():
        return path_value

    for base_dir in base_dirs:
        candidate_path = base_dir / path_value
        if candidate_path.exists():
            return candidate_path

    return None


def _resolve_raw_data_dir(cache_dir: Path, raw_data_dir: Path | None) -> Path:
    if raw_data_dir is not None:
        resolved_raw_dir = _resolve_existing_path(raw_data_dir, [Path.cwd(), cache_dir])
        if resolved_raw_dir is None:
            raise FileNotFoundError("Raw data directory does not exist: {!r}.".format(raw_data_dir))
        return resolved_raw_dir

    config = _load_cache_config(cache_dir)
    data_config = config.get("data") if isinstance(config, dict) else None
    data_dir_value = data_config.get("data_dir") if isinstance(data_config, dict) else None
    if not data_dir_value:
        raise FileNotFoundError(
            "Could not find data.data_dir in {}. Pass --raw_data_dir explicitly.".format(
                cache_dir / "config.yml"
            )
        )

    config_raw_dir = Path(str(data_dir_value))
    resolved_raw_dir = _resolve_existing_path(config_raw_dir, [Path.cwd(), cache_dir])
    if resolved_raw_dir is None:
        raise FileNotFoundError(
            "Could not resolve raw data directory {!r} from {}. Pass --raw_data_dir explicitly.".format(
                data_dir_value,
                cache_dir / "config.yml",
            )
        )
    return resolved_raw_dir


def _load_variable_unit_map(cache_dir: Path) -> dict[str, str]:
    metadata_path = cache_dir / "metadata.json"
    if not metadata_path.exists():
        return {}

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    variable_unit_map = metadata.get("variable_unit_map") if isinstance(metadata, dict) else None
    if not isinstance(variable_unit_map, dict):
        return {}
    return {str(variable_name): str(variable_unit) for variable_name, variable_unit in variable_unit_map.items()}


def _discover_processed_segments(cache_dir: Path) -> list[Path]:
    segment_dir = cache_dir / "data"
    segment_paths = sorted(segment_dir.glob("segment_*.csv"))
    if not segment_paths:
        raise FileNotFoundError(
            "No processed segment CSV files were found under {} for layout data/segment_*.csv.".format(
                cache_dir
            )
        )
    return segment_paths


def _safe_name(value: str) -> str:
    safe_characters = []
    for character in str(value).lower():
        if character.isalnum() or character in {" ", "-", "_"}:
            safe_characters.append(character)
        else:
            safe_characters.append("_")
    return "".join(safe_characters).strip().replace(" ", "_")


def _format_y_label(variable_name: str, variable_unit_map: dict[str, str]) -> str:
    unit_text = variable_unit_map.get(variable_name, "")
    if unit_text:
        return "{}（{}）".format(variable_name, unit_text)
    return variable_name


def _format_segment_label(segment_path: Path) -> str:
    prefix = "segment_"
    stem = segment_path.stem
    if stem.startswith(prefix):
        return stem[len(prefix):]
    return stem


def _plot_variable(
    raw_segment_in_window: pd.DataFrame,
    processed_segment: pd.DataFrame,
    segment_path: Path,
    output_root: Path,
    variable_name: str,
    raw_time_column: str,
    processed_time_column: str,
    variable_unit_map: dict[str, str],
) -> Path:
    variable_dir = output_root / _safe_name(variable_name)
    variable_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(12, 5))
    if not raw_segment_in_window.empty:
        axis.plot(
            raw_segment_in_window[raw_time_column],
            raw_segment_in_window[variable_name],
            color="blue",
            linewidth=1.2,
            alpha=0.5,
            label="原始数据",
        )

    axis.plot(
        processed_segment[processed_time_column],
        processed_segment[variable_name],
        color="red",
        linewidth=1.5,
        alpha=0.8,
        label="处理后数据",
    )

    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(formatter)
    axis.set_xlabel("时间")
    axis.set_ylabel(_format_y_label(variable_name, variable_unit_map))
    axis.set_title(
        "数据预处理 | {} | 片段 {} | 样本数={}".format(
            variable_name,
            _format_segment_label(segment_path),
            len(processed_segment),
        )
    )
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")
    figure.autofmt_xdate()
    figure.tight_layout()

    output_path = variable_dir / "{}.png".format(segment_path.stem)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def _plot_processed_segment(
    raw_combined_df: pd.DataFrame,
    processed_segment: pd.DataFrame,
    segment_path: Path,
    output_root: Path,
    variable_unit_map: dict[str, str],
) -> list[Path]:
    if processed_segment.empty:
        raise ValueError("Processed segment {} is empty.".format(segment_path))

    raw_time_column = raw_combined_df.columns[0]
    processed_time_column = processed_segment.columns[0]
    processed_segment[processed_time_column] = pd.to_datetime(processed_segment[processed_time_column], errors="raise")
    raw_combined_df[raw_time_column] = pd.to_datetime(raw_combined_df[raw_time_column], errors="raise")

    processed_start_time = processed_segment.iloc[0, 0]
    processed_end_time = processed_segment.iloc[-1, 0]
    raw_time_mask = (
        (raw_combined_df[raw_time_column] >= processed_start_time)
        & (raw_combined_df[raw_time_column] <= processed_end_time)
    )
    raw_segment_in_window = raw_combined_df.loc[raw_time_mask, :]
    variable_names = [
        variable_name
        for variable_name in processed_segment.columns[1:]
        if variable_name in raw_combined_df.columns
    ]
    if not variable_names:
        raise ValueError(
            "No shared data variable columns were found between raw data and processed segment {}.".format(
                segment_path
            )
        )

    output_paths = []
    for variable_name in variable_names:
        output_paths.append(
            _plot_variable(
                raw_segment_in_window=raw_segment_in_window,
                processed_segment=processed_segment,
                segment_path=segment_path,
                output_root=output_root,
                variable_name=variable_name,
                raw_time_column=raw_time_column,
                processed_time_column=processed_time_column,
                variable_unit_map=variable_unit_map,
            )
        )

    return output_paths


def plot_cache_timeseries_cn(cache_dir: Path, raw_data_dir: Path | None = None) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    raw_data_dir = None if raw_data_dir is None else Path(raw_data_dir)
    resolved_raw_data_dir = _resolve_raw_data_dir(cache_dir, raw_data_dir)
    raw_combined_df, _ = read_csv_files(str(resolved_raw_data_dir))
    segment_paths = _discover_processed_segments(cache_dir)
    variable_unit_map = _load_variable_unit_map(cache_dir)
    output_root = cache_dir / "timeseries_cn"

    generated_paths = []
    for segment_path in segment_paths:
        processed_segment = pd.read_csv(segment_path)
        generated_paths.extend(
            _plot_processed_segment(
                raw_combined_df=raw_combined_df.copy(),
                processed_segment=processed_segment,
                segment_path=segment_path,
                output_root=output_root,
                variable_unit_map=variable_unit_map,
            )
        )

    return {
        "cache_dir": str(cache_dir),
        "raw_data_dir": str(resolved_raw_data_dir),
        "output_dir": str(output_root),
        "segment_count": len(segment_paths),
        "image_count": len(generated_paths),
    }


def main() -> None:
    args = _parse_args()
    _configure_matplotlib()
    summary = plot_cache_timeseries_cn(
        cache_dir=args.cache_dir,
        raw_data_dir=args.raw_data_dir,
    )
    print(
        "Saved {} Chinese preprocessing time-series plots under {} from {} processed segments.".format(
            summary["image_count"],
            summary["output_dir"],
            summary["segment_count"],
        )
    )


if __name__ == "__main__":
    main()
