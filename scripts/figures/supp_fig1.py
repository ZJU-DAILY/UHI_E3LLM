#!/usr/bin/env python3
"""Reproduce Supplementary Fig. 1 (LLM backbone & scaling comparison) from data/figures/SuppFig1/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MODELS = [
    "Qwen-7B",
    "Llama-8B",
    "DeepSeek-R1-Distill-Llama-8B",
    "DeepSeek-R1-Distill-Qwen-7B",
    "DeepSeek-R1-Distill-Qwen-14B",
    "DeepSeek-R1-Distill-Qwen-32B",
]
SIZE_LABELS = ["Very Small", "Small", "Medium", "Large", "Very Large"]

SUPP1_COLORS = {
    "Qwen-7B": "#9BA5AE",
    "Llama-8B": "#5A636A",
    "DeepSeek-R1-Distill-Llama-8B": "#B2182B",
    "DeepSeek-R1-Distill-Qwen-7B": "#56B4E9",
    "DeepSeek-R1-Distill-Qwen-14B": "#2171B5",
    "DeepSeek-R1-Distill-Qwen-32B": "#0E3562",
}
MARKERS = {
    "Qwen-7B": "o",
    "Llama-8B": "s",
    "DeepSeek-R1-Distill-Llama-8B": "^",
    "DeepSeek-R1-Distill-Qwen-7B": "D",
    "DeepSeek-R1-Distill-Qwen-14B": "D",
    "DeepSeek-R1-Distill-Qwen-32B": "D",
}
LINESTYLES = {
    "Qwen-7B": ":",
    "Llama-8B": ":",
    "DeepSeek-R1-Distill-Llama-8B": "--",
    "DeepSeek-R1-Distill-Qwen-7B": "-",
    "DeepSeek-R1-Distill-Qwen-14B": "-",
    "DeepSeek-R1-Distill-Qwen-32B": "-",
}


def style_axis(ax):
    ax.grid(axis="y", color="#D7D7D7", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(labelsize=12, colors="#222222")


def supp_fig1():
    df_a = pd.read_csv(S.DATA / "SuppFig1/SuppFig1a_overall_MAE.csv").set_index("model")
    df_b = pd.read_csv(S.DATA / "SuppFig1/SuppFig1b_city_size_MAE.csv")

    overall_mae = {m: float(df_a.loc[m, "overall_mae"]) for m in MODELS}
    bin_mae = {
        m: df_b[df_b["model"].eq(m)].set_index("city_size").loc[SIZE_LABELS, "mae"].to_numpy(float)
        for m in MODELS
    }

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "axes.labelsize": 15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(16.5, 6.4),
        gridspec_kw={"width_ratios": [1.0, 1.38], "wspace": 0.25},
    )

    # Panel a: overall MAE bar chart
    x = np.arange(len(MODELS))
    ov = [overall_mae[m] for m in MODELS]
    bars = axes[0].bar(
        x, ov, color=[SUPP1_COLORS[m] for m in MODELS],
        width=0.70, edgecolor="white", linewidth=0.8, zorder=3,
    )
    axes[0].set_ylabel("Mean absolute error (°C)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [
            "Qwen-7B",
            "Llama-8B",
            "DeepSeek-R1-\nDistill-Llama-8B",
            "DeepSeek-R1-\nDistill-Qwen-7B",
            "DeepSeek-R1-\nDistill-Qwen-14B",
            "DeepSeek-R1-\nDistill-Qwen-32B",
        ],
        rotation=24, ha="right",
    )
    axes[0].set_ylim(0, 0.208)
    axes[0].set_yticks(np.arange(0, 0.201, 0.04))
    axes[0].bar_label(bars, labels=[f"{v:.3f}" for v in ov], padding=4, fontsize=11, fontweight="bold")
    style_axis(axes[0])
    axes[0].tick_params(axis="x", labelsize=10.5)

    # Panel b: city-size MAE curves
    xs = np.arange(len(SIZE_LABELS))
    for m in MODELS:
        main = m == "DeepSeek-R1-Distill-Llama-8B"
        axes[1].plot(
            xs, bin_mae[m],
            color=SUPP1_COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
            linewidth=2.8 if main else 2.3, markersize=8.5 if main else 7.5,
            zorder=5 if main else 3, label=m,
        )
    axes[1].set_ylabel("Mean absolute error (°C)")
    axes[1].set_xlabel("City size category (Area)")
    axes[1].set_xticks(xs, SIZE_LABELS)
    axes[1].set_ylim(0.12, 0.30)
    axes[1].set_yticks(np.arange(0.12, 0.301, 0.03))
    style_axis(axes[1])
    axes[1].legend(
        title="Model", loc="upper left", bbox_to_anchor=(1.01, 1.01),
        frameon=False, fontsize=11, title_fontsize=12, handlelength=2.6,
    )

    axes[0].text(-0.13, 1.03, "a", transform=axes[0].transAxes, fontsize=24, fontweight="bold")
    axes[1].text(-0.11, 1.03, "b", transform=axes[1].transAxes, fontsize=24, fontweight="bold")

    fig.subplots_adjust(left=0.075, right=0.825, bottom=0.25, top=0.93)
    out_dir = S.OUT / "SuppFig1"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "SuppFig1.pdf", dpi=300, facecolor="white")
    fig.savefig(out_dir / "SuppFig1.png", dpi=600, facecolor="white")
    plt.close(fig)
    print("saved", out_dir / "SuppFig1")


if __name__ == "__main__":
    supp_fig1()
