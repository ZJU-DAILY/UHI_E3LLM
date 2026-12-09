#!/usr/bin/env python3
"""Reproduce Fig. 3a and Fig. 3b from data/Fig3/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

D3 = S.DATA / "Fig3"
OUT = S.OUT / "Fig3"
ORDER = ["UHI-E3LLM", "ARMD", "FilterNet", "ST-MTM", "Random Forest", "XGBoost", "LightGBM", "MLP"]
AREA_LABELS = ["Very Small", "Small", "Medium", "Large", "Very Large"]
AREA_TITLES = {"Very Small": "100–150 km$^2$", "Small": "150–450 km$^2$", "Medium": "450–800 km$^2$",
               "Large": "800–1500 km$^2$", "Very Large": "1500–11000 km$^2$"}

S.setup(12)
plt.rcParams.update({
    "axes.edgecolor": "black", "axes.linewidth": 1.4,
    "xtick.color": "black", "ytick.color": "black",
    "xtick.major.width": 1.2, "ytick.major.width": 1.2,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.labelsize": 20, "ytick.labelsize": 20,
})


def compute_kde(values, grid_size=200):
    v = np.asarray(values, float)
    std = np.std(v, ddof=1)
    bw = 1.06 * std * v.size ** (-0.2) if std > 0 else 1.0
    pad = bw * 0.5
    grid = np.linspace(max(0.0, v.min() - pad), v.max() + pad, grid_size)
    diff = (grid[:, None] - v[None, :]) / bw
    dens = np.exp(-0.5 * diff ** 2).sum(axis=1) / (v.size * bw * np.sqrt(2 * np.pi))
    return grid, dens / dens.max() if dens.max() > 0 else dens


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.4)
    ax.spines["bottom"].set_linewidth(1.4)
    ax.grid(False)


def fig3a():
    city = pd.read_csv(D3 / "Fig3a_city_mae.csv")
    assert city.groupby("method").city_id.nunique().reindex(ORDER).eq(100).all()
    values = {m: city.loc[city.method.eq(m), "mae"].to_numpy() for m in ORDER}
    positions = list(range(1, len(ORDER) + 1))
    rng = np.random.default_rng(0)
    jitter = {m: p - 0.25 + rng.normal(0, 0.045, size=values[m].size) for p, m in zip(positions, ORDER)}

    fig, ax = plt.subplots(figsize=(8.5, max(4.2, 0.78 * len(ORDER))))
    for p, m in zip(positions, ORDER):
        v = values[m]
        lo, hi = np.quantile(v, [0.10, 0.90])
        grid, dens = compute_kde(v[(v >= lo) & (v <= hi)])
        c = S.FIG3_METHOD_COLORS[m]
        ax.fill_between(grid, p, p + dens * 0.34, color=c, alpha=0.55, linewidth=0)
        ax.plot(grid, p + dens * 0.34, color=c, linewidth=1.3)
        ax.scatter(v, jitter[m], color="#1F2933", alpha=0.45, s=10, linewidth=0, zorder=3)
        box = ax.boxplot(v, positions=[p - 0.25], vert=False, widths=0.18, patch_artist=True,
                         manage_ticks=False, showfliers=False)
        for patch in box["boxes"]:
            patch.set_facecolor("white"); patch.set_edgecolor("#1D3557"); patch.set_alpha(0.82)
        for key in ("whiskers", "caps", "medians"):
            for art in box[key]:
                art.set_color("#1D3557"); art.set_linewidth(1.0)
    style_axis(ax)
    ax.set_ylim(0.50, len(ORDER) + 0.65)
    ax.set_yticks(positions, [S.DISPLAY[m] for m in ORDER])
    split, comp, xmax = 2.0, 0.07, 12.0

    def fwd(x):
        x = np.asarray(x, float); return np.where(x <= split, x, split + (x - split) * comp)

    def inv(x):
        x = np.asarray(x, float); return np.where(x <= split, x, split + (x - split) / comp)

    ax.set_xscale("function", functions=(fwd, inv))
    xhi = xmax + 0.5
    ax.set_xlim(0, xhi)
    ticks = list(np.arange(0, split + 0.01, 0.25)) + [5, 10]
    ax.set_xticks(ticks, [f"{t:.2f}" if t <= split else f"{t:g}" for t in ticks])
    ax.axvline(split, color="#777777", linestyle=(0, (5, 4)), linewidth=1.0, alpha=0.6, zorder=0)
    frac = float(fwd(split) / fwd(xhi)) + 0.012
    for dx in (-0.006, 0.006):
        ax.plot([frac + dx - 0.006, frac + dx + 0.006], [-0.018, 0.018], transform=ax.transAxes,
                color="black", linewidth=1.2, clip_on=False, zorder=10)
    ax.axvline(float(np.median(values["UHI-E3LLM"])), color="black", linestyle=(0, (5, 4)),
               linewidth=1.4, alpha=0.30, zorder=0)
    ax.set_xlabel("Mean absolute error (°C)", fontsize=21, labelpad=10)
    fig.tight_layout()
    S.save(fig, OUT, "Fig3a")


def fig3b():
    cy = pd.read_csv(D3 / "Fig3b_city_year_metrics.csv")
    assert len(cy) == 8 * 100 * 17
    split, comp, y_max, y_min = 0.4, 0.2, 2.0, 0.0

    def fwd(x):
        x = np.asarray(x); return np.where(x <= split, x, split + (x - split) * comp)

    def inv(x):
        x = np.asarray(x); return np.where(x <= split, x, split + (x - split) / comp)

    g = cy.groupby(["city_size", "method", "year"]).mae
    summary = pd.DataFrame({"n_cities": g.size(), "mean_mae": g.mean(), "sd_mae": g.std(ddof=1)}).reset_index()
    summary["sem_mae"] = summary.sd_mae / np.sqrt(summary.n_cities)
    summary["lower_drawn"] = (summary.mean_mae - summary.sem_mae).clip(lower=0.0)
    summary["upper_drawn"] = (summary.mean_mae + summary.sem_mae).clip(upper=y_max)

    yt = [0.1, 0.2, 0.3, 0.4] + np.arange(0.8, y_max + 0.01, 0.4).tolist()
    fig, grid = plt.subplots(3, 2, figsize=(16.5, 17.0), sharex=True, sharey=True)
    axes, leg_ax = list(grid.flat[:5]), grid.flat[5]
    handles = {}
    for i, size in enumerate(AREA_LABELS):
        ax = axes[i]
        sub = summary[summary.city_size.eq(size)]
        for m in ORDER:
            d = sub[sub.method.eq(m)].sort_values("year")
            c = S.FIG3_METHOD_COLORS[m]
            main = m == "UHI-E3LLM"
            ax.fill_between(d.year, d.lower_drawn, d.upper_drawn, color=c, alpha=0.12, linewidth=0,
                            zorder=2 if main else 1)
            handles[m] = ax.plot(d.year, d.mean_mae, color=c, linewidth=3.1 if main else 2.4,
                                 zorder=4 if main else 3)[0]
        ax.set_title(AREA_TITLES[size], fontsize=36, pad=17)
        ax.set_xlim(2003.8, 2020.2)
        ax.set_xticks([2004, 2008, 2012, 2016, 2020])
        ax.set_xticks(np.arange(2004, 2021), minor=True)
        ax.set_yscale("function", functions=(fwd, inv))
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(yt)
        ax.axhline(split, color="#777777", linestyle=(0, (5, 4)), linewidth=1.2, alpha=0.7, zorder=1.5)
        ax.set_xlabel("Year", fontsize=34, labelpad=11)
        ax.tick_params(axis="both", which="major", labelsize=28)
        ax.tick_params(axis="x", which="minor", length=3, width=0.8)
        ax.tick_params(axis="x", which="major", labelbottom=True)
        style_axis(ax)
        if i in (0, 2, 4):
            ax.set_ylabel("Mean absolute error (°C)", fontsize=30, labelpad=12)
    leg_ax.axis("off")
    leg_ax.legend([handles[m] for m in ORDER], [S.DISPLAY[m] for m in ORDER], loc="center",
                  bbox_to_anchor=(0.48, 0.54), ncol=2, frameon=False, fontsize=28, handlelength=2.0,
                  handletextpad=0.6, columnspacing=1.2, labelspacing=1.0)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.07, top=0.975, wspace=0.26, hspace=0.52)
    S.save(fig, OUT, "Fig3b")


if __name__ == "__main__":
    fig3a()
    fig3b()
