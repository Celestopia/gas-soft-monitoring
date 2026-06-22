"""Generate Chinese-labeled heatmap plots from preprocessing cache CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
]

VARIABLE_NAME_MAP = {
    "Boiler pressure": "锅炉压力",
    "Boiler water temperature": "锅炉水温",
    "Feedback value of combustion load": "燃烧负荷反馈值",
    "Instantaneous steam flow rate": "瞬时蒸汽流量",
    "Instantaneous flow rate of natural gas": "天然气瞬时流量",
    "Natural gas intake pressure": "天然气进气压力",
    "Natural gas inlet temperature": "天然气进气温度",
    "Fan frequency": "风机频率",
    "Gas servo opening": "燃气伺服开度",
    "Air servo opening": "空气伺服开度",
    "Air temperature": "空气温度",
    "Air humidity": "空气湿度",
    "Air pressure": "空气压力",
    "NOx": "$\\mathrm{NO_x}$ 浓度",
    "O2": "$\\mathrm{O_2}$ 浓度",
    "CO": "CO 浓度",
    "CO2": "$\\mathrm{CO_2}$ 浓度",
    "Flue gas temperature": "烟气温度",
}

HEATMAP_SPECS: dict[str, dict[str, Any]] = {
    "pearson_correlation.csv": {
        "title": "Pearson相关系数",
        "colorbar_label": "Pearson相关系数",
        "vmin": -1.0,
        "vmax": 1.0,
        "cmap": "coolwarm",
        "output_name": "pearson_correlation.png",
    },
    "spearman_correlation.csv": {
        "title": "Spearman相关系数",
        "colorbar_label": "Spearman相关系数",
        "vmin": -1.0,
        "vmax": 1.0,
        "cmap": "coolwarm",
        "output_name": "spearman_correlation.png",
    },
    "mutual_information.csv": {
        "title": "互信息",
        "colorbar_label": "互信息",
        "vmin": 0.0,
        "vmax": None,
        "cmap": "coolwarm",
        "output_name": "mutual_information.png",
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Chinese-labeled preprocessing heatmap plots from one cache directory."
    )
    parser.add_argument(
        "--cache_dir",
        required=True,
        type=Path,
        help="Preprocessing cache directory containing heatmaps/*.csv files.",
    )
    return parser.parse_args()


def _configure_matplotlib() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = CHINESE_FONT_CANDIDATES
    plt.rcParams["axes.unicode_minus"] = False


def _discover_heatmap_csvs(cache_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    heatmaps_dir = cache_dir / "heatmaps"
    if not heatmaps_dir.exists():
        raise FileNotFoundError("Heatmap directory does not exist: {}.".format(heatmaps_dir))

    heatmap_csvs = []
    for csv_name, spec in HEATMAP_SPECS.items():
        csv_path = heatmaps_dir / csv_name
        if csv_path.exists():
            heatmap_csvs.append((csv_path, spec))

    if not heatmap_csvs:
        raise FileNotFoundError(
            "No supported heatmap CSV files were found under {}. Expected one of: {}.".format(
                heatmaps_dir,
                sorted(HEATMAP_SPECS.keys()),
            )
        )

    return heatmap_csvs


def _load_heatmap_matrix(csv_path: Path) -> pd.DataFrame:
    matrix = pd.read_csv(csv_path, index_col="input_variable")
    if matrix.empty:
        raise ValueError("Heatmap CSV {} is empty.".format(csv_path))
    return matrix


def _translate_variable_name(variable_name: str) -> str:
    return VARIABLE_NAME_MAP.get(str(variable_name), str(variable_name))


def _translate_matrix_labels(matrix: pd.DataFrame) -> pd.DataFrame:
    translated_matrix = matrix.copy()
    translated_matrix.index = [_translate_variable_name(value) for value in translated_matrix.index]
    translated_matrix.columns = [_translate_variable_name(value) for value in translated_matrix.columns]
    return translated_matrix


def _save_chinese_heatmap(
    matrix: pd.DataFrame,
    output_path: Path,
    title: str,
    colorbar_label: str,
    vmin: float | None,
    vmax: float | None,
    cmap: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure_width = max(8.0, 1.1 * len(matrix.columns) + 4.0)
    figure_height = max(6.0, 0.35 * len(matrix.index) + 2.0)
    figure, axis = plt.subplots(figsize=(figure_width, figure_height))
    values = matrix.to_numpy(dtype=float)
    image = axis.imshow(
        np.ma.masked_invalid(values),
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    axis.set_xticks(np.arange(len(matrix.columns)))
    axis.set_xticklabels(matrix.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(matrix.index)))
    axis.set_yticklabels(matrix.index)
    axis.set_title(title)

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            label = "nan" if not np.isfinite(value) else "{:.3f}".format(value)
            axis.text(column_index, row_index, label, ha="center", va="center", fontsize=8)

    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label(colorbar_label)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_cache_heatmaps_cn(cache_dir: Path) -> dict[str, Any]:
    _configure_matplotlib()
    cache_dir = Path(cache_dir)
    heatmap_csvs = _discover_heatmap_csvs(cache_dir)
    output_dir = cache_dir / "heatmaps_cn"

    output_paths = []
    for csv_path, spec in heatmap_csvs:
        matrix = _load_heatmap_matrix(csv_path)
        translated_matrix = _translate_matrix_labels(matrix)
        output_path = output_dir / str(spec["output_name"])
        _save_chinese_heatmap(
            matrix=translated_matrix,
            output_path=output_path,
            title=str(spec["title"]),
            colorbar_label=str(spec["colorbar_label"]),
            vmin=spec["vmin"],
            vmax=spec["vmax"],
            cmap=str(spec["cmap"]),
        )
        output_paths.append(output_path)

    return {
        "cache_dir": str(cache_dir),
        "output_dir": str(output_dir),
        "heatmap_count": len(output_paths),
    }


def main() -> None:
    args = _parse_args()
    _configure_matplotlib()
    summary = plot_cache_heatmaps_cn(args.cache_dir)
    print(
        "Saved {} Chinese heatmap plots under {}.".format(
            summary["heatmap_count"],
            summary["output_dir"],
        )
    )


if __name__ == "__main__":
    main()
