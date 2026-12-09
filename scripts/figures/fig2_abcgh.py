#!/usr/bin/env python3
"""Reproduce Fig. 2a-c, Fig. 2g, and Fig. 2h from data/Fig2/."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm, colors  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

D2 = S.DATA / "Fig2"
OUT = S.OUT / "Fig2"
FONT = {"font.family": "serif", "font.serif": ["Liberation Serif"], "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42}
ABC = {"all": ("#56B4E9", "#1B4965"), "train": ("#CC79A7", "#7A3B63"), "test": ("#E69F00", "#7A4E00")}
REGIONS = ["Africa", "East Asia & Oceania", "Europe", "Latin America", "North America", "West Asia"]
REGION_COLOURS = [S.REGION_COLORS[k] for k in
                  ("Africa", "EastAsiaOceania", "Europe", "LatinAmerica", "NorthAmerica", "SCWAsia")]
H_CMAP_RANGE = (0.18, 1.0)


def fig2abc():
    path = Path(__file__).resolve().parent / "_orig_fig2abc.py"
    spec = importlib.util.spec_from_file_location("fig1ac_original", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    matplotlib.rcParams.update(FONT)
    mod.BAR_COLOR_COMPARE, mod.BAR_EDGE_COLOR_COMPARE = ABC["all"][0], ABC["all"][1]
    mod.DENSITY_COLOR_COMPARE = ABC["all"][1]
    mod.BAR_COLOR_TRAIN, mod.BAR_EDGE_COLOR_TRAIN = ABC["train"][0], ABC["train"][1]
    mod.DENSITY_COLOR_TRAIN = ABC["train"][1]
    mod.BAR_COLOR, mod.BAR_EDGE_COLOR, mod.DENSITY_COLOR = ABC["test"][0], ABC["test"][1], ABC["test"][1]
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        sys.argv = ["Fig1a-c.py", "--input", str(D2 / "city_metrics_test.csv"),
                    "--compare-input", str(D2 / "city_metrics.csv"), "--train-input", str(D2 / "city_metrics_train.csv"),
                    "--output", str(OUT / f"Fig2a-c.{suffix}")]
        mod.main()
        plt.close("all")
    print("saved", OUT / "Fig2a-c")


def region_of(lon, lat):
    if lon < -30.0:
        return "North America" if lat >= 10.0 else "Latin America"
    if lon < 55.0 and lat < 35.0:
        return "Africa"
    if lon < 40.0 and lat >= 35.0:
        return "Europe"
    if lon >= 93.0:
        return "East Asia & Oceania"
    return "West Asia"


def fig2g():
    c = pd.read_csv(D2 / "city_metrics.csv").set_index("id")
    tr, te = set(pd.read_csv(D2 / "city_metrics_train.csv").id), set(pd.read_csv(D2 / "city_metrics_test.csv").id)
    c["region"] = [region_of(x, y) for x, y in zip(c.centroid_x, c.centroid_y)]
    counts = [int(c[c.index.isin(tr | te)].region.eq(r).sum()) for r in REGIONS]
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(17.0, 10.0), constrained_layout=True)
        bars = ax.bar(REGIONS, counts, color=REGION_COLOURS, width=0.72, linewidth=0)
        ax.bar_label(bars, labels=[str(v) for v in counts], padding=8, fontsize=43)
        ax.set_ylabel("Number of sampled cities", fontsize=48)
        ax.set_ylim(0, 190)
        ax.set_xlim(-0.8, len(REGIONS) - 0.2)
        ax.set_yticks(range(0, 191, 20))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#9AA3AD")
        ax.spines["bottom"].set_color("#9AA3AD")
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=41)
        handles = [Patch(facecolor=col, edgecolor="white", label=r) for r, col in zip(REGIONS, REGION_COLOURS)]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False,
                  fontsize=41, handlelength=1.0, handletextpad=0.45, columnspacing=0.8)
        S.save(fig, OUT, "Fig2g", dpi=300)


def fig2h():
    table = pd.read_csv(D2 / "Fig2h_factor_studies.csv").rename(columns={"number_of_studies": "studies"})
    base = matplotlib.colormaps["Oranges"]
    lo, hi = H_CMAP_RANGE
    cmap = colors.LinearSegmentedColormap.from_list("Oranges_trunc", base(np.linspace(lo, hi, 256)))
    norm = colors.PowerNorm(gamma=0.75, vmin=float(table.studies.min()), vmax=float(table.studies.max()))
    table["plotted_colour"] = [colors.to_hex(cmap(norm(v))) for v in table.studies]
    max_count = float(table.studies.max())
    with plt.rc_context({**FONT, "font.size": 9}):
        fig, axes = plt.subplots(1, 2, figsize=(18.0, 6.5), layout="constrained", gridspec_kw={"wspace": 0.08})
        for axis, (group, title) in zip(axes, [("structural", "Structural Factors"), ("liquidity", "Liquidity Factors")]):
            rows = table[table.group == group].sort_values("studies", ascending=False)
            pos = np.arange(len(rows))
            vals = rows.studies.astype(float).to_numpy()
            bars = axis.barh(pos, vals, color=rows.plotted_colour.tolist(), edgecolor="#e5e7eb", linewidth=0.8,
                             height=0.64, zorder=3)
            axis.set_yticks(pos, rows.factor.tolist(), fontsize=17.5, color="#111827")
            axis.invert_yaxis()
            axis.set_title(title, fontsize=20, fontweight="bold", color="#7c2d12", loc="left", pad=12)
            axis.set_xlabel("Number of studies", fontsize=16.5, color="#111827", labelpad=8)
            axis.set_xlim(0, max_count * 1.13)
            axis.grid(axis="x", linestyle="--", linewidth=0.6, color="#d1d5db", alpha=0.55, zorder=0)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["left"].set_visible(False)
            axis.spines["bottom"].set_color("#d1d5db")
            axis.tick_params(axis="x", labelsize=14.5, colors="#111827", length=3)
            axis.tick_params(axis="y", length=0)
            for bar, v in zip(bars, vals):
                axis.text(v + max_count * 0.012, bar.get_y() + bar.get_height() / 2, f"{int(v):,}",
                          va="center", ha="left", fontsize=14, color="#7c2d12")
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.024, pad=0.018, aspect=28)
        cbar.set_label("Number of studies", fontsize=15.5, color="#111827", labelpad=10)
        cbar.ax.tick_params(labelsize=13.5, colors="#111827")
        S.save(fig, OUT, "Fig2h", dpi=300)


if __name__ == "__main__":
    fig2abc()
    fig2g()
    fig2h()
