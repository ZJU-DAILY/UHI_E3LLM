#!/usr/bin/env python3
"""Plot cumulative-percentage histograms for the `Area` field in city metrics datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
import math

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Use a non-interactive backend suitable for scripts.
matplotlib.rcParams["font.family"] = "Times New Roman"
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BAR_COLOR = "#f6ae2d"
BAR_COLOR_COMPARE = "#5dade2"
BAR_COLOR_TRAIN = "#96ceb4"
GRID_COLOR = "#e5e7eb"
AXIS_FACE_COLOR = "#ffffff"
BAR_EDGE_COLOR = "#264653"
BAR_EDGE_COLOR_COMPARE = "#1b4965"
BAR_EDGE_COLOR_TRAIN = "#4f772d"
BAR_WIDTH = 0.3
BAR_SPACING = 0.5
FIG_BASE_WIDTH = 7.0
FIG_HEIGHT = 6.5
MAX_MAJOR_TICKS = 6
DENSITY_COLOR = "#1d3557"
DENSITY_COLOR_COMPARE = "#1f6f78"
DENSITY_COLOR_TRAIN = "#4d908e"
CURVE_POINTS = 200
CURVE_EXTENSION = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("Final_dataset/city_metrics/city_metrics_test.csv"),
        help="Path to the primary city metrics CSV file.",
    )
    parser.add_argument(
        "--compare-input",
        type=Path,
        default=Path("Final_dataset/city_metrics/city_metrics_full_with_uhi.csv"),
        help="Path to an optional comparison CSV file plotted on the same axes.",
    )
    parser.add_argument(
        "--train-input",
        type=Path,
        default=Path("Final_dataset/city_metrics/city_metrics_train.csv"),
        help="Path to the training cities CSV file.",
    )
    parser.add_argument(
        "--label-primary",
        default="city_metrics_test",
        help="Legend label for the primary dataset.",
    )
    parser.add_argument(
        "--label-compare",
        default="city_metrics_full_with_uhi",
        help="Legend label for the comparison dataset.",
    )
    parser.add_argument(
        "--label-train",
        default="city_metrics_train",
        help="Legend label for the training dataset.",
    )
    parser.add_argument(
        "--ymax-primary",
        type=float,
        default=60,
        help="Y-axis upper limit for the primary count plot (auto if omitted).",
    )
    parser.add_argument(
        "--ymax-compare",
        type=float,
        default=600,
        help="Y-axis upper limit for the comparison count plot (auto if omitted).",
    )
    parser.add_argument(
        "--ymax-train",
        type=float,
        default=None,
        help="Y-axis upper limit for the training count plot (auto if omitted).",
    )
    parser.add_argument(
        "--column",
        default="Area",
        help="Numeric column to plot. Defaults to 'Area'.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=30,
        help="Number of histogram bins.",
    )
    parser.add_argument(
        "--bin-edges",
        dest="bin_edges",
        type=str,
        default="100,150,450,800,1500,11000",
        help=(
            "Custom bin edges separated by commas (e.g. '0,50,100'). "
            "Overrides --bins when provided."
        ),
    )
    parser.add_argument(
        "--min",
        dest="min_value",
        type=float,
        default=None,
        help="Minimum value to include when plotting.",
    )
    parser.add_argument(
        "--max",
        dest="max_value",
        type=float,
        default=None,
        help="Maximum value to include when plotting.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("visualization/Final_Figure/Fig1a-c.png"),
        help="Path to save the histogram image.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Resolution for the saved figure.",
    )
    return parser.parse_args()


def style_axes(ax: plt.Axes) -> None:
    """Apply a clean, academic-inspired appearance to the axes."""
    ax.set_facecolor(AXIS_FACE_COLOR)
    ax.grid(False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#4a4a4a")
        ax.spines[spine].set_linewidth(1.1)
    ax.tick_params(axis="both", which="major", labelsize=18, colors="#2f2f2f")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=MAX_MAJOR_TICKS, integer=True))


def apply_xtick_density(
    ax: plt.Axes, positions: list[float], labels: list[str]
) -> None:
    if not positions:
        return
    if len(positions) <= MAX_MAJOR_TICKS:
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        return
    step = max(1, math.ceil(len(positions) / MAX_MAJOR_TICKS))
    reduced_positions = positions[::step]
    reduced_labels = labels[::step]
    ax.set_xticks(reduced_positions)
    ax.set_xticklabels(reduced_labels, rotation=35, ha="right")


def load_numeric_series(
    path: Path, column: str, min_value: float | None, max_value: float | None
) -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in CSV {path}. "
            f"Available columns: {', '.join(df.columns)}"
        )

    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        raise ValueError(f"No numeric data found in column '{column}' for {path}.")

    if min_value is not None:
        series = series[series >= min_value]
    if max_value is not None:
        series = series[series <= max_value]
    if series.empty:
        raise ValueError(
            f"No data left after applying the requested value range for {path}."
        )
    return series


def to_cumulative_percentage(counts: np.ndarray) -> np.ndarray:
    """Convert raw bin counts to cumulative percentages."""
    total = counts.sum()
    if total == 0:
        return np.zeros_like(counts, dtype=float)
    cumulative = np.cumsum(counts, dtype=float) / float(total) * 100.0
    return np.clip(cumulative, 0.0, 100.0)


def _compute_slopes(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    slopes = np.zeros_like(ys)
    dx = np.diff(xs)
    dy = np.diff(ys)
    slopes[0] = dy[0] / dx[0] if dx[0] != 0 else 0.0
    slopes[-1] = dy[-1] / dx[-1] if dx[-1] != 0 else 0.0
    for i in range(1, len(xs) - 1):
        dx_prev = xs[i] - xs[i - 1]
        dx_next = xs[i + 1] - xs[i]
        slope_prev = dy[i - 1] / dx_prev if dx_prev != 0 else 0.0
        slope_next = dy[i] / dx_next if dx_next != 0 else 0.0
        slopes[i] = (
            slope_prev * dx_next + slope_next * dx_prev
        ) / (dx_prev + dx_next) if (dx_prev + dx_next) != 0 else 0.0
    return slopes


def plot_smooth_curve(
    ax: plt.Axes, positions: list[float], counts: list[int], color: str
) -> float | None:
    if len(positions) < 2 or len(counts) < 2:
        return None
    pad = max(BAR_SPACING * CURVE_EXTENSION, BAR_WIDTH)
    padded_positions = [positions[0] - pad, *positions, positions[-1] + pad]
    padded_counts = [0.0, *counts, counts[-1]]
    xs = np.asarray(padded_positions, dtype=float)
    ys = np.asarray(padded_counts, dtype=float)
    dense_points = max(CURVE_POINTS, len(xs) * 8)
    dense_x = np.linspace(xs[0], xs[-1], dense_points)
    slopes = _compute_slopes(xs, ys)
    interval_idx = np.clip(np.searchsorted(xs, dense_x) - 1, 0, len(xs) - 2)
    x0 = xs[interval_idx]
    x1 = xs[interval_idx + 1]
    y0 = ys[interval_idx]
    y1 = ys[interval_idx + 1]
    m0 = slopes[interval_idx]
    m1 = slopes[interval_idx + 1]
    h = x1 - x0
    h[h == 0] = 1e-9
    t = (dense_x - x0) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    dense_y = h00 * y0 + h01 * y1 + h10 * h * m0 + h11 * h * m1
    dense_y = np.clip(dense_y, 0.0, 100.0)  # keep within percentage bounds
    ax.plot(dense_x, dense_y, color=color, linewidth=1.5)
    if dense_y.size == 0:
        return None
    return float(dense_y.max())


def main() -> None:
    args = parse_args()

    primary_series = load_numeric_series(
        args.input, args.column, args.min_value, args.max_value
    )

    comparison_series = load_numeric_series(
        args.compare_input, args.column, args.min_value, args.max_value
    )

    train_series = load_numeric_series(
        args.train_input, args.column, args.min_value, args.max_value
    )

    series_for_bins = [primary_series, comparison_series, train_series]

    if args.bin_edges:
        try:
            bins = [
                float(edge)
                for edge in args.bin_edges.replace(" ", "").split(",")
                if edge
            ]
        except ValueError as exc:
            raise ValueError("All custom bin edges must be numeric.") from exc
        if len(bins) < 2:
            raise ValueError("Provide at least two edges to form a bin range.")
        if any(bins[i] >= bins[i + 1] for i in range(len(bins) - 1)):
            raise ValueError("Bin edges must be strictly increasing.")
        bin_edges = np.asarray(bins, dtype=float)
    else:
        combined_array = np.concatenate([series.to_numpy() for series in series_for_bins])
        bin_edges = np.histogram_bin_edges(combined_array, bins=args.bins)

    counts_primary, edges = np.histogram(primary_series, bins=bin_edges)
    counts_compare, _ = np.histogram(comparison_series, bins=edges)
    counts_train, _ = np.histogram(train_series, bins=edges)

    cumulative_primary = to_cumulative_percentage(counts_primary)
    cumulative_compare = to_cumulative_percentage(counts_compare)
    cumulative_train = to_cumulative_percentage(counts_train)

    dataset_plot_data = []
    dataset_plot_data.append(
        {
            "label": args.label_compare,
            "counts": counts_compare.tolist(),
            "cumulative": cumulative_compare.tolist(),
            "color": BAR_COLOR_COMPARE,
            "edge": BAR_EDGE_COLOR_COMPARE,
            "curve_color": DENSITY_COLOR_COMPARE,
            "alpha": 0.55,
            "y_cap": args.ymax_compare,
        }
    )
    dataset_plot_data.append(
        {
            "label": args.label_train,
            "counts": counts_train.tolist(),
            "cumulative": cumulative_train.tolist(),
            "color": BAR_COLOR_TRAIN,
            "edge": BAR_EDGE_COLOR_TRAIN,
            "curve_color": DENSITY_COLOR_TRAIN,
            "alpha": 0.6,
            "y_cap": args.ymax_train,
        }
    )
    dataset_plot_data.append(
        {
            "label": args.label_primary,
            "counts": counts_primary.tolist(),
            "cumulative": cumulative_primary.tolist(),
            "color": BAR_COLOR,
            "edge": BAR_EDGE_COLOR,
            "curve_color": DENSITY_COLOR,
            "alpha": 0.7,
            "y_cap": args.ymax_primary,
        }
    )

    positions = [i * BAR_SPACING for i in range(len(edges) - 1)]
    tick_labels = [
        f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)
    ]

    n_plots = len(dataset_plot_data)
    fig_width = FIG_BASE_WIDTH * n_plots
    fig, axes = plt.subplots(1, n_plots, figsize=(fig_width, FIG_HEIGHT), sharey=False)
    axes_array = np.atleast_1d(axes)

    for index, ax, dataset in zip(range(len(axes_array)), axes_array, dataset_plot_data):
        style_axes(ax)
        ax.bar(
            positions,
            dataset["counts"],
            width=BAR_WIDTH,
            color=dataset["color"],
            edgecolor=dataset["edge"],
            linewidth=0.6,
            alpha=dataset["alpha"],
        )
        apply_xtick_density(ax, positions, tick_labels)
        label_for_axis = dataset["label"].replace("_", " ")
        if index == 0:
            ax.set_xlabel(f"Area range(km²) - All Cities", fontsize=28)
        elif index == 1:
            ax.set_xlabel(f"Area range(km²) - Training Cities", fontsize=28)
        else :
            ax.set_xlabel(f"Area range(km²) - Testing Cities", fontsize=28)

        # Left axis (counts)
        max_count = max(dataset["counts"]) if dataset["counts"] else 0.0
        if max_count > 0:
            margin = max(1, int(math.ceil(max_count * 0.1)))
            target_top = max_count + margin
            y_cap = dataset.get("y_cap")
            if y_cap is not None and y_cap >= max_count:
                target_top = min(target_top, y_cap)
            tick_span = max(MAX_MAJOR_TICKS - 1, 1)
            raw_step = max(1, int(math.ceil(target_top / tick_span)))
            if raw_step >= 100:
                tick_step = int(math.ceil(raw_step / 100) * 100)
            elif raw_step >= 10:
                tick_step = int(math.ceil(raw_step / 10) * 10)
            else:
                tick_step = raw_step
            y_top = tick_step * tick_span
            while y_top <= max_count:
                y_top += tick_step
            if y_cap is not None and y_cap >= max_count:
                y_top = min(y_top, y_cap)
            ax.set_ylim(0, y_top)
            ax.set_yticks(list(range(0, int(y_top) + 1, tick_step)))

        # Right axis (cumulative percentage)
        show_right_axis = index == len(axes_array) - 1
        ax_right = ax.twinx()
        peak = plot_smooth_curve(
            ax_right, positions, dataset["cumulative"], color=dataset["curve_color"]
        )
        max_value = max(dataset["cumulative"]) if dataset["cumulative"] else 0.0
        if peak is not None:
            max_value = max(max_value, peak)
        if max_value > 0:
            y_cap = 105.0  # add headroom so 100% is not flush with the top
            tick_values = np.linspace(0, 100.0, MAX_MAJOR_TICKS)
            y_tick_labels = [f"{int(round(val))}" for val in tick_values]
            ax_right.set_ylim(0, y_cap)
            ax_right.set_yticks(tick_values)
            ax_right.set_yticklabels(y_tick_labels, color="#2f2f2f")
            ax_right.spines["right"].set_color("#4a4a4a")
            ax_right.tick_params(axis="y", colors="#2f2f2f", labelsize=18)
            if show_right_axis:
                ax_right.set_ylabel(
                    "Cumulative Percentage (%)", fontsize=28, color="#2f2f2f"
                )
            else:
                ax_right.set_ylabel("")
                ax_right.set_yticklabels([])
                ax_right.tick_params(axis="y", length=0)

    axes_array[0].set_ylabel("Count of Cities", fontsize=28)
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    print(f"Histogram saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
