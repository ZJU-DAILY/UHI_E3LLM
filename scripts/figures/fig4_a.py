#!/usr/bin/env python3
"""Reproduce Fig. 4a case-study city morphology maps over OpenStreetMap tiles."""
import io
import math
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GEOJSON = S.DATA / "Fig4/Selected_5Cities.geojson"
CACHE = Path.home() / ".cache/osm_tiles"
OSM_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
UA = "UHI-E3LLM-figures/1.0 (academic figure generation)"
R_EARTH = 6378137.0
PADDING_RATIO = 1.15

ORDERED = [
    (864, "Norton Shores, United States"),
    (677, "Solna, Sweden"),
    (222, "Wenzhou, China"),
    (661, "Madrid, Spain"),
    (413, "Delhi, India"),
]


def merc(lon, lat):
    lon = np.asarray(lon, float)
    lat = np.clip(np.asarray(lat, float), -85.05112878, 85.05112878)
    x = np.deg2rad(lon) * R_EARTH
    y = np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2)) * R_EARTH
    return x, y


def tile_xy(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    r = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(r)) / math.pi) / 2.0 * n
    return int(math.floor(x)), int(math.floor(y))


def tile_merc_bounds(z, x, y):
    n = 2 ** z
    lon0 = x / n * 360.0 - 180.0
    lon1 = (x + 1) / n * 360.0 - 180.0
    lat1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    lat0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    (mx0, mx1), (my0, my1) = merc([lon0, lon1], [lat0, lat1])
    return mx0, mx1, my0, my1


def get_tile(z, x, y):
    n = 2 ** z
    x = x % n
    p = CACHE / str(z) / str(x) / f"{y}.png"
    if p.exists() and p.stat().st_size > 100:
        return Image.open(p).convert("RGB")
    p.parent.mkdir(parents=True, exist_ok=True)
    url = OSM_URL.format(z=z, x=x, y=y)
    last_err = None
    for _ in range(12):
        res = subprocess.run(
            ["curl", "-fsSL", "--max-time", "20", "-A", UA, url],
            capture_output=True,
        )
        if res.returncode == 0 and len(res.stdout) > 100:
            img = Image.open(io.BytesIO(res.stdout)).convert("RGB")
            p.write_bytes(res.stdout)
            return img
        last_err = res.stderr.decode("utf-8", "replace")
    raise RuntimeError(f"Failed to download OSM tile {url}: {last_err}")


def osm_mosaic(lon0, lon1, lat0, lat1, z=10):
    x0, y1 = tile_xy(lon0, lat0, z)
    x1, y0 = tile_xy(lon1, lat1, z)
    cols = x1 - x0 + 1
    rows = y1 - y0 + 1
    canvas = Image.new("RGB", (cols * 256, rows * 256))
    for iy, ty in enumerate(range(y0, y1 + 1)):
        for ix, tx in enumerate(range(x0, x1 + 1)):
            canvas.paste(get_tile(z, tx, ty), (ix * 256, iy * 256))
    mx0, _, _, my1 = tile_merc_bounds(z, x0, y0)
    _, mx1, my0, _ = tile_merc_bounds(z, x1, y1)
    return np.asarray(canvas), (mx0, mx1, my0, my1)


def fig4a():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    })

    gdf = gpd.read_file(GEOJSON)
    assert len(gdf) == 5
    gdf = gdf.set_index("city_id")
    gdf_3857 = gdf.to_crs(epsg=3857)

    # Uniform physical square extent (ground metres) across all five cities
    max_ground_m = 0.0
    for cid, _ in ORDERED:
        minx, miny, maxx, maxy = gdf_3857.loc[cid].geometry.bounds
        _, cy = gdf.loc[cid].geometry.centroid.x, gdf.loc[cid].geometry.centroid.y
        cos_lat = math.cos(math.radians(cy))
        max_ground_m = max(max_ground_m, (maxx - minx) * cos_lat, (maxy - miny) * cos_lat)
    half_ground_m = (max_ground_m * PADDING_RATIO) / 2.0

    fig_w, fig_h = 10.8, 8.45
    fig = plt.figure(figsize=(fig_w, fig_h))
    box_w = 0.285
    box_h = box_w * fig_w / fig_h
    gap_x = 0.048
    left_row1 = (1.0 - (3 * box_w + 2 * gap_x)) / 2.0
    left_row2 = (1.0 - (2 * box_w + gap_x)) / 2.0
    top_y = 0.948 - box_h
    bot_y = 0.098

    positions = [
        (left_row1 + 0 * (box_w + gap_x), top_y),
        (left_row1 + 1 * (box_w + gap_x), top_y),
        (left_row1 + 2 * (box_w + gap_x), top_y),
        (left_row2 + 0 * (box_w + gap_x), bot_y),
        (left_row2 + 1 * (box_w + gap_x), bot_y),
    ]

    for (cid, label), (x0, y0) in zip(ORDERED, positions):
        pminx, pminy, pmaxx, pmaxy = gdf_3857.loc[cid].geometry.bounds
        mcx, mcy = (pminx + pmaxx) / 2.0, (pminy + pmaxy) / 2.0
        cy_deg = math.degrees(2 * math.atan(math.exp(mcy / R_EARTH)) - math.pi / 2)
        m_half = half_ground_m / math.cos(math.radians(cy_deg))
        ex0, ex1, ey0, ey1 = mcx - m_half, mcx + m_half, mcy - m_half, mcy + m_half

        clon0 = math.degrees(ex0 / R_EARTH)
        clon1 = math.degrees(ex1 / R_EARTH)
        clat0 = math.degrees(2 * math.atan(math.exp(ey0 / R_EARTH)) - math.pi / 2)
        clat1 = math.degrees(2 * math.atan(math.exp(ey1 / R_EARTH)) - math.pi / 2)

        img, (tx0, tx1, ty0, ty1) = osm_mosaic(clon0, clon1, clat0, clat1, z=10)
        ax = fig.add_axes([x0, y0, box_w, box_h])
        ax.imshow(img, extent=(tx0, tx1, ty0, ty1), origin="upper",
                  interpolation="lanczos", alpha=0.78, zorder=1)
        gdf_3857.loc[[cid]].plot(ax=ax, facecolor="none", edgecolor="#000000",
                                 linewidth=1.6, zorder=5)
        ax.set_xlim(ex0, ex1)
        ax.set_ylim(ey0, ey1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.9)
            sp.set_color("#222222")

        ckw = dict(transform=ax.transAxes, fontsize=9.2, color="#222222", clip_on=False)
        ax.text(0.0, 1.018, f"{S.deg_label(clat1, 'lat')}, {S.deg_label(clon0, 'lon')}",
                ha="left", va="bottom", **ckw)
        ax.text(1.0, 1.018, f"{S.deg_label(clat1, 'lat')}, {S.deg_label(clon1, 'lon')}",
                ha="right", va="bottom", **ckw)
        ax.text(0.0, -0.022, f"{S.deg_label(clat0, 'lat')}, {S.deg_label(clon0, 'lon')}",
                ha="left", va="top", **ckw)
        ax.text(1.0, -0.022, f"{S.deg_label(clat0, 'lat')}, {S.deg_label(clon1, 'lon')}",
                ha="right", va="top", **ckw)

        ax.text(0.5, -0.108, label, transform=ax.transAxes, ha="center", va="top",
                fontsize=14.5, fontweight="bold", color="#111111", clip_on=False)

    S.save(fig, S.OUT / "Fig4", "Fig4a", dpi=600)


if __name__ == "__main__":
    fig4a()
