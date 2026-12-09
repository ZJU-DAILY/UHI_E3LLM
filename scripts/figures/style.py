"""Shared colours, paths, and helpers for figure reproduction."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("FIGURE_DATA_DIR", ROOT / "data" / "figures"))
RES = Path(os.environ.get("FIGURE_RESOURCES_DIR", ROOT / "resources"))
NE = RES / "natural_earth"
OUT = Path(os.environ.get("FIGURE_DIR", ROOT / "outputs" / "figures"))

# Method palette (Fig. 3a-b, Supplementary Fig. 2a-d)
METHOD_COLORS = {
    "UHI-E3LLM": "#B2182B",
    "LightGBM": "#0E3562",
    "Random Forest": "#2171B5",
    "XGBoost": "#56B4E9",
    "MLP": "#9B8579",
    "FilterNet": "#D95F02",
    "ARMD": "#F0945D",
    "ST-MTM": "#26292E",
}
FIG3_METHOD_COLORS = METHOD_COLORS
SUPP2_METHOD_COLORS = METHOD_COLORS
DISPLAY = {m: (r"UHI-E$^3$LLM" if m == "UHI-E3LLM" else m) for m in METHOD_COLORS}

# Case-study city palette (Fig. 4b)
CITY_COLORS = {
    864: "#22466b",
    677: "#6c5f75",
    222: "#ae6364",
    661: "#ea8d6b",
    413: "#eacda5",
}

# Regional palette (Fig. 2g, Fig. 6b-d)
REGION_COLORS = {
    "Africa": "#E08214",
    "EastAsiaOceania": "#1F3A5F",
    "Europe": "#9970AB",
    "LatinAmerica": "#F4A582",
    "NorthAmerica": "#B2182B",
    "SCWAsia": "#555555",
}

# Sequential green ramp (Fig. 3c-e)
SEQ_LIGHT = (198, 239, 206)
SEQ_DARK = (0, 100, 0)


def _srgb_to_lab(rgb):
    c = np.asarray(rgb, float) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = (m @ c) / np.array([0.95047, 1, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _lab_to_srgb(lab):
    L, a, b = lab
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    f = np.array([fx, fy, fz])
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1, 1.08883])
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    c = np.clip(m @ xyz, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return tuple(np.clip(c, 0, 1))


def green_lab(t):
    lo, hi = _srgb_to_lab(SEQ_LIGHT), _srgb_to_lab(SEQ_DARK)
    return _lab_to_srgb(lo + (hi - lo) * float(np.clip(t, 0, 1)))


def mix(color, white=0.5):
    c = np.array(matplotlib.colors.to_rgb(color))
    return tuple(c + (1 - c) * white)


def setup(font_size=12):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman"],
        "mathtext.fontset": "stix",
        "font.size": font_size,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    })


def save(fig, out_dir: Path, stem: str, dpi=600):
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out_dir / stem)


def deg_label(value, axis):
    v = int(round(float(value)))
    if axis == "lon":
        if abs(v) != 180:
            v = ((v + 180) % 360) - 180
        hemi = "" if abs(v) == 180 else ("E" if v > 0 else ("W" if v < 0 else ""))
    else:
        hemi = "N" if v > 0 else ("S" if v < 0 else "")
    return f"{abs(v):d}°{hemi}"
