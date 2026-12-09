#!/usr/bin/env python3
"""Reproduce Fig. 4b, 4c, 5a, 5c, and Supplementary Fig. 2a-e from data/figures/Fig4, Fig5, SuppFig2."""
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

CASES = [(864, "Norton Shores, United States"), (677, "Solna, Sweden"), (222, "Wenzhou, China"),
         (661, "Madrid, Spain"), (413, "Delhi, India")]
ORDER_SUPP2 = ["UHI-E3LLM", "LightGBM", "Random Forest", "XGBoost", "MLP", "FilterNet", "ARMD", "ST-MTM"]


def serif(size=12):
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": size, "pdf.fonttype": 42,
                         "ps.fonttype": 42})


# --------------------------------------------------------------------------- Fig 4b
def fig4b():
    serif(12)
    d = pd.read_csv(S.DATA / "Fig4/Fig4b_case_city_uhi.csv")
    assert d.groupby("city_idx").size().eq(216).all()
    series = [d.loc[d.city_idx.eq(cid), "uhi"].to_numpy() for cid, _ in CASES]
    edges = np.linspace(d.uhi.min(), d.uhi.max(), 41)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.hist(series, bins=edges, stacked=True, color=[S.CITY_COLORS[cid] for cid, _ in CASES],
            label=[n for _, n in CASES], edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Monthly UHI Intensity (°C)")
    ax.set_ylabel("Frequency")
    ax.set_ylim(0, 88)
    ax.set_yticks(range(0, 81, 10))
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, frameon=False, fontsize=8.5, loc="upper right", handlelength=1.4, columnspacing=1.0)
    fig.tight_layout()
    S.save(fig, S.OUT / "Fig4", "Fig4b")


# --------------------------------------------------------------------------- Fig 4c
FIG4C_CATEGORY = {"Climate Data": "#1F3A5F", "Built Surface Area": "#F4A582", "Population Density": "#B2182B",
                  "Urbanization Level": "#E08214", "Vegetation Cover": "#9970AB", "PM2.5 Concentration": "#A6CEE3"}
FIG4C_FACTOR = {
    "Average Wind Speed": "#4F7CAC", "Average Temperature": "#8C510A", "Average Cloud Cover": "#8C8C8C",
    "Precipitation Flux": "#1F3A5F", "Snow Thickness": "#A6CEE3", "Solar Radiation": "#E08214",
    "Average Vapour Pressure": "#555555", "NDVI": "#542788", "EVI": "#CC79A7"}


def fig4c():
    script = Path(__file__).resolve().parent / "_orig_fig4c.py"
    spec = importlib.util.spec_from_file_location("_orig_fig4c", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CATEGORY_COLORS.update(FIG4C_CATEGORY)
    mod.FACTOR_COLORS.update(FIG4C_FACTOR)
    for g in ("Built Surface Area", "Population Density", "Urbanization Level", "PM2.5 Concentration"):
        mod.FACTOR_COLORS[g] = matplotlib.colors.to_hex(S.mix(FIG4C_CATEGORY[g], 0.25))
    plt.rcParams.update({"font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
    source = S.DATA / "Fig4/Fig4c_factor_evolution_5cities.csv"
    out = S.OUT / "Fig4"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        mod.plot_fig4c(source, Path(tmp), Path(tmp), stem="Fig4c")
        for suffix in ("pdf", "png"):
            shutil.copy(Path(tmp) / f"Fig4c.{suffix}", out / f"Fig4c.{suffix}")
    print("saved", out / "Fig4c")


# --------------------------------------------------------------------------- Fig 5a
def fig5a():
    frame = pd.read_csv(S.DATA / "Fig5/Fig5a_city_predictions_204months.csv")
    frame["date"] = pd.to_datetime(frame["date"])
    names = {864: "Norton Shores", 677: "Solna", 222: "Wenzhou", 661: "Madrid", 413: "Delhi"}
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
                         "font.size": 14, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "legend.fontsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(5, 1, figsize=(4.0, 16.0), sharex=True, sharey=True,
                                 gridspec_kw={"hspace": 0.3})
        lo = min(frame.true_uhi.min(), frame.predicted_uhi.min())
        hi = max(frame.true_uhi.max(), frame.predicted_uhi.max())
        for ax, (cid, _) in zip(axes, CASES):
            r = frame[frame.city_idx.eq(cid)].sort_values("date")
            assert len(r) == 204
            ax.plot(r.date, r.true_uhi, color="#111111", linewidth=2, label="True UHI")
            ax.plot(r.date, r.predicted_uhi, color="#3A86FF", linewidth=2, linestyle="--", label="Predicted UHI")
            ax.set_title(names[cid])
            ax.set_ylabel("UHI intensity (°C)")
            ax.set_xlabel("Year")
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(MultipleLocator(0.25))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.2f}".replace("-", "\N{MINUS SIGN}")))
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower right", frameon=False, bbox_to_anchor=(0.98, 0.06))
        fig.autofmt_xdate(rotation=45)
        fig.subplots_adjust(bottom=0.15, right=0.92)
        fig.tight_layout()
        S.save(fig, S.OUT / "Fig5", "Fig5a")


# --------------------------------------------------------------------------- Fig 5c
def fig5c():
    serif(12)
    df = pd.read_csv(S.DATA / "Fig5/Fig5c_lime_importance.csv")
    fig, axes = plt.subplots(5, 1, figsize=(3.5, 10.0), sharex=True, constrained_layout=True)
    for panel, ax in enumerate(axes, 1):
        sub = df[df.panel_order.eq(panel)].sort_values("rank")
        v = sub.LIME_importance.to_numpy(float)
        pos = np.arange(len(sub), dtype=float)
        ax.barh(pos, v, height=0.72, color=np.where(v >= 0, "#d73027", "#4575b4"))
        ax.set_yticks(pos, sub.feature_label.tolist())
        ax.invert_yaxis()
        ax.axvline(0, color="#4c4c4c", linewidth=0.8)
        ax.set_xlim(-0.2, 0.2)
        ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=10)
    axes[-1].set_xlabel("LIME importance", fontsize=12)
    S.save(fig, S.OUT / "Fig5", "Fig5c")


# --------------------------------------------------------------------------- Supplementary Fig 2a
def supp_fig2a():
    serif(18)
    plt.rcParams.update({"mathtext.fontset": "stix"})
    smp = pd.read_csv(S.DATA / "SuppFig2/SuppFig2a_bootstrap_samples.csv")
    smp["method"] = smp.method.replace({"UHIE3LLM": "UHI-E3LLM"})
    arrays, means, lows, highs = [], [], [], []
    for m in ORDER_SUPP2:
        r = smp[smp.method.eq(m)].sort_values("bootstrap_id")
        v = r.mae.to_numpy(float)
        lo, hi = np.quantile(v, [0.05, 0.95])
        arrays.append(v); means.append(v.mean()); lows.append(lo); highs.append(hi)
    y = np.arange(len(ORDER_SUPP2))
    fig, ax = plt.subplots(figsize=(12.4, 7.2))
    vio = ax.violinplot(arrays, positions=y, vert=False, widths=0.72, showmeans=False, showmedians=False,
                        showextrema=False)
    for body, m in zip(vio["bodies"], ORDER_SUPP2):
        c = S.SUPP2_METHOD_COLORS[m]
        body.set_alpha(None)
        body.set_facecolor(matplotlib.colors.to_rgba(c, 0.68 if m == "UHI-E3LLM" else 0.60))
        body.set_edgecolor(matplotlib.colors.to_rgba(c, 1.0))
        body.set_linewidth(1.5 if m == "UHI-E3LLM" else 1.3)
    vr = np.array([float(b.get_paths()[0].vertices[:, 0].max()) for b in vio["bodies"]])
    bx = ax.boxplot(arrays, positions=y, vert=False, widths=0.16, patch_artist=True, showfliers=False,
                    medianprops={"color": "#111111", "linewidth": 1.1},
                    whiskerprops={"color": "#4D4D4D", "linewidth": 0.9},
                    capprops={"color": "#4D4D4D", "linewidth": 0.9})
    for p in bx["boxes"]:
        p.set_facecolor("white"); p.set_edgecolor("#4D4D4D"); p.set_alpha(0.9)
    means, lows, highs = np.array(means), np.array(lows), np.array(highs)
    ax.scatter(means, y, s=18, color="#111111", zorder=5)
    for yi, lo, hi in zip(y, lows, highs):
        ax.hlines(yi, lo, hi, color="#222222", linewidth=1.15, zorder=4)
        ax.vlines([lo, hi], yi - 0.10, yi + 0.10, color="#222222", linewidth=1.0, zorder=4)
    lx = np.maximum(highs, vr) + 0.035
    for i, (yi, lo, hi, tx) in enumerate(zip(y, lows, highs, lx)):
        last = i == len(ORDER_SUPP2) - 1
        ax.text(1.98 if last else tx, yi + 0.62 if last else yi, f"90% CI: [{lo:.3f}, {hi:.3f}]",
                ha="right" if last else "left", va="center", fontsize=20, color="#222222")
    ax.set_yticks(y, [S.DISPLAY[m] for m in ORDER_SUPP2])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_ylim(len(ORDER_SUPP2) + 0.25, -0.5)
    ax.set_xlabel("Mean absolute error (°C)", fontsize=28)
    ax.set_xlim(0.0, 2.0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.grid(axis="x", color="#D8D8D8", linewidth=0.8, linestyle=(0, (3, 3)))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=24)
    fig.tight_layout()
    S.save(fig, S.OUT / "SuppFig2", "SuppFig2a")


# --------------------------------------------------------------------------- Supplementary Fig 2b
def supp_fig2b():
    serif(18)
    err = pd.read_csv(S.DATA / "SuppFig2/SuppFig2b_calibration_errors.csv")
    err["method"] = err.method.replace({"UHIE3LLM": "UHI-E3LLM"})
    fig, ax = plt.subplots(figsize=(12.0, 7.5))
    xl = 3.0
    for m in ORDER_SUPP2:
        v = np.sort(err.loc[err.method.eq(m), "abs_error"].to_numpy())
        cdf = np.arange(1, v.size + 1) / v.size
        ax.plot(np.r_[0.0, v], np.r_[0.0, cdf], color=S.SUPP2_METHOD_COLORS[m],
                linewidth=3.0 if m == "UHI-E3LLM" else 2.2,
                zorder=5 if m == "UHI-E3LLM" else 3, label=S.DISPLAY[m])
    ax.axhline(0.9, color="#555555", linewidth=1.15, linestyle=(0, (4, 3)), alpha=0.8)
    ax.text(xl * 0.99, 0.895, "0.90", ha="right", va="top", color="#555555", fontsize=20)
    ax.set_xlim(-0.06, xl); ax.set_ylim(0, 1.01)
    ax.set_xlabel("Absolute error (°C)", fontsize=30)
    ax.set_ylabel("Empirical cumulative probability", fontsize=30)
    ax.set_xticks(np.arange(0, xl + 0.001, 0.25)); ax.set_yticks(np.arange(0, 1.001, 0.2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", direction="out", length=7, width=1.2, labelsize=24, pad=8)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.985, 0.035), borderaxespad=0,
              handlelength=2.4, fontsize=22)
    fig.tight_layout()
    S.save(fig, S.OUT / "SuppFig2", "SuppFig2b")


# --------------------------------------------------------------------------- Supplementary Fig 2c, 2d
def efficiency_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10))
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=tuple(range(2, 10))))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.spines[["top", "right"]].set_visible(False)


def supp_fig2cd():
    plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 22, "axes.labelsize": 26,
                         "xtick.labelsize": 22, "ytick.labelsize": 22, "axes.linewidth": 1.2,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavuserif"})
    tr = pd.read_csv(S.DATA / "SuppFig2/SuppFig2c_training_time.csv")
    inf = pd.read_csv(S.DATA / "SuppFig2/SuppFig2d_inference_time.csv")
    base = lambda n: "UHI-E3LLM" if n.startswith("UHI-E3LLM") else n
    lab = lambda n: n.replace("UHI-E3LLM", r"UHI-E$^3$LLM")
    for df, col, ylabel, ylim, stem, size in (
            (tr, "time_min", "Training time (min)", (1e-1, 1e5), "SuppFig2c", (12.8, 6.6)),
            (inf, "time_ms", "Inference time (ms)", (5e-5, 1e3), "SuppFig2d", (10.8, 6.2))):
        fig, ax = plt.subplots(figsize=size)
        ax.bar(range(len(df)), df[col], color=[S.METHOD_COLORS[base(n)] for n in df.method],
               edgecolor="black", linewidth=0.7, width=0.72)
        efficiency_axis(ax)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(df)), [lab(n) for n in df.method], rotation=30 if stem == "SuppFig2d" else 35,
                      ha="right")
        ax.set_ylim(*ylim)
        fig.tight_layout()
        S.save(fig, S.OUT / "SuppFig2", stem, dpi=300)


# --------------------------------------------------------------------------- Supplementary Fig 2e
def supp_fig2e():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman",
                         "Liberation Serif"], "mathtext.fontset": "stix", "font.size": 18,
                         "axes.labelsize": 24, "xtick.labelsize": 19, "ytick.labelsize": 19,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    v = pd.read_csv(S.DATA / "SuppFig2/SuppFig2e_lambda_mae.csv").sort_values("lambda")
    lam, mae = v["lambda"].to_numpy(), v.MAE.to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    ax.plot(lam, mae, color="#1F3A5F", linewidth=3.2, zorder=2)
    ax.scatter(lam, mae, s=150, color="#1F3A5F", zorder=3)
    best = mae == mae.min()
    ax.scatter(lam[best], mae[best], s=190, color="#B2182B", zorder=4)
    ax.set_xlabel(r"Penalty coefficient $\lambda$", labelpad=10)
    ax.set_ylabel("Mean absolute error (°C)", fontsize=22, labelpad=9)
    ax.set_xticks(lam); ax.set_xlim(-0.8, 20.8)
    ax.set_ylim(0.180, 0.190); ax.set_yticks(np.linspace(0.180, 0.190, 6))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", width=1.3, length=6)
    fig.tight_layout()
    S.save(fig, S.OUT / "SuppFig2", "SuppFig2e")


if __name__ == "__main__":
    for fn in (fig4b, fig4c, fig5a, fig5c, supp_fig2a, supp_fig2b, supp_fig2cd, supp_fig2e):
        fn()
