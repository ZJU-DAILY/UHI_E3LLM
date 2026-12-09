#!/usr/bin/env python3
"""Reproduce Fig. 6b-d leave-one-region-out city MAE maps."""
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, Polygon
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import fig3_cde_carto as F3  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OCEAN, LAND_FILL, LAND_EDGE = "#d3ecf8", "#f5f0e8", "#bdb8ab"
NAMES = {"SCWAsia": "West Asia", "EastAsiaOceania": "East Asia & Oceania", "LatinAmerica": "Latin America",
         "NorthAmerica": "North America"}


class Camera:
    """Orthographic camera over plate-carree coordinates."""

    def __init__(self, lon, lat, pitch, bearing, width_deg, W, H):
        self.W, self.H = W, H
        self.F = 0.5 * H / math.tan(F3.FOVY / 2)
        self.s = width_deg / W
        self.D = self.F * self.s
        t, b = math.radians(pitch), math.radians(bearing)
        self.f = np.array([math.sin(t) * math.sin(b), math.sin(t) * math.cos(b), -math.cos(t)])
        self.r = np.array([math.cos(b), -math.sin(b), 0.0])
        self.u = np.cross(self.r, self.f)
        self.C = np.array([lon, lat, 0.0]) - self.D * self.f

    def project(self, X, Y, Z=0.0):
        P = np.stack(np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float), np.asarray(Z, float)), -1)
        v = P - self.C
        return self.W / 2 + (v @ self.r) / self.s, self.H / 2 + (v @ self.u) / self.s, v @ self.f

    def corners_lonlat(self):
        sx = np.array([0, self.W, self.W, 0.0]); sy = np.array([self.H, self.H, 0, 0.0])
        P0 = self.C[None] + ((sx - self.W / 2) * self.s)[:, None] * self.r[None] \
            + ((sy - self.H / 2) * self.s)[:, None] * self.u[None]
        t = -P0[:, 2] / self.f[2]
        P = P0 + t[:, None] * self.f[None]
        return P[:, 0], P[:, 1]


def draw_land(ax, cam, land, bb):
    for geom in land.clip(box(*bb)).geometry:
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type != "Polygon":
                continue
            xy = np.asarray(part.exterior.coords)
            sx, sy, d = cam.project(xy[:, 0], xy[:, 1])
            if (d > 0).all():
                ax.add_patch(Polygon(np.c_[sx, sy], closed=True, facecolor=LAND_FILL, edgecolor=LAND_EDGE,
                                     linewidth=0.35, zorder=1))


def draw_lines(ax, cam, gdf, bb, **kw):
    for geom in gdf.clip(box(*bb)).geometry:
        for part in getattr(geom, "geoms", [geom]):
            xy = np.asarray(part.coords)
            sx, sy, d = cam.project(xy[:, 0], xy[:, 1])
            if (d > 0).all():
                ax.plot(sx, sy, zorder=2, **kw)


def rgba(c, a):
    r, g, b = matplotlib_colors.to_rgb(c)
    return (r, g, b, a)


def bars(ax, cam, lon, lat, height, colours, radius, lw, flat):
    order = np.argsort(-cam.project(lon, lat)[1]) if flat else np.argsort(-cam.project(lon, lat)[2])
    th = np.linspace(0, 2 * np.pi, 25)
    for k, i in enumerate(order):
        c = colours[i]
        bx, by, _ = cam.project(lon[i], lat[i])
        if flat:
            tx, ty = bx, by + height[i]
            rx = radius / cam.s
            top = Ellipse((tx, ty), 2 * rx, 0.8 * rx, facecolor=c, edgecolor=S.mix(c, 0.5), linewidth=0.15)
            shadow = Ellipse((bx + 0.3 * rx, by - 0.1 * rx), 2.2 * rx, 0.9 * rx, facecolor=(0.09, 0.14, 0.17, 0.18),
                             edgecolor="none")
        else:
            tx, ty, _ = cam.project(lon[i], lat[i], height[i])
            ex, ey, _ = cam.project(lon[i] + radius * np.cos(th), lat[i] + radius * np.sin(th), height[i])
            gx, gy, _ = cam.project(lon[i] + 1.1 * radius * np.cos(th) + 0.3 * radius,
                                    lat[i] + 1.1 * radius * np.sin(th) - 0.3 * radius)
            top = Polygon(np.c_[ex, ey], closed=True, facecolor=c, edgecolor=S.mix(c, 0.5), linewidth=0.15)
            shadow = Polygon(np.c_[gx, gy], closed=True, facecolor=(0.09, 0.14, 0.17, 0.18), edgecolor="none")
        z = 3 + k * 1e-4
        shadow.set_zorder(z); ax.add_patch(shadow)
        ax.plot([bx, tx], [by, ty], color=S.mix(c, 0.12), alpha=0.85, linewidth=lw, solid_capstyle="butt",
                zorder=z + 1e-5)
        top.set_zorder(z + 2e-5); ax.add_patch(top)


import matplotlib.colors as matplotlib_colors  # noqa: E402

PANELS = {
    "b": dict(regions=None, extent=(-170.0, 180.0, -58.0, 80.0), W=4400, fig_w=7.2, radius=0.75, lw=0.9,
              hmax=0.115, name="global"),
    "c": dict(regions=["LatinAmerica"], centre=(-72.0, -12.0), width=76.0, px=(2400, 2400), fig_w=3.0,
              radius=0.5, lw=1.3, hmax=0.32, name="Latin_America"),
    "d": dict(regions=["NorthAmerica"], centre=(-95.0, 34.0), width=68.0, px=(2400, 2400), fig_w=3.0,
              radius=0.5, lw=1.3, hmax=0.32, name="North_America"),
}


def fig6():
    land = gpd.read_file(S.NE / "ne_110m_land/ne_110m_land.shp")
    r = pd.read_csv(S.DATA / "Fig6/Fig6_region_city_mae.csv")
    assert len(r) == 600 and (r.method == r.heldout_region).all()
    gmax = r.mae.max()
    for p, cfg in PANELS.items():
        d = r if cfg["regions"] is None else r[r.heldout_region.isin(cfg["regions"])]
        if "extent" in cfg:
            lon0, lon1, lat0, lat1 = cfg["extent"]
            W = cfg["W"]; H = int(round(W * (lat1 - lat0) / (lon1 - lon0)))
            cam = Camera((lon0 + lon1) / 2, (lat0 + lat1) / 2, 0.0, 0.0, lon1 - lon0, W, H)
            flat = True
        else:
            (W, H) = cfg["px"]
            cam = Camera(*cfg["centre"], F3.PITCH, F3.BEARING, cfg["width"], W, H)
            flat = False
        fig = plt.figure(figsize=(cfg["fig_w"], cfg["fig_w"] * H / W))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor(OCEAN)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6); sp.set_color("#333333")
        glon, glat = cam.corners_lonlat()
        bb = (max(glon.min() - 20, -180), max(glat.min() - 15, -90), min(glon.max() + 20, 180), min(glat.max() + 15, 90))
        draw_land(ax, cam, land, bb)
        h = d.mae.to_numpy() / gmax * cfg["hmax"] * (H if flat else cam.s * W)
        bars(ax, cam, d.longitude.to_numpy(), d.latitude.to_numpy(), h,
             [S.REGION_COLORS[g] for g in d.heldout_region], cfg["radius"], cfg["lw"] * (0.6 if flat else 1), flat)
        F3.corner_labels(ax, cam, size=6)
        S.save(fig, S.OUT / "Fig6", f"Fig6{p}")
        print(f"Fig6{p}: {len(d)} cities; corners (lat, lon) "
              + "; ".join(f"{a:.1f}, {b:.1f}" for a, b in zip(glat, glon)))


if __name__ == "__main__":
    S.setup(9)
    fig6()
