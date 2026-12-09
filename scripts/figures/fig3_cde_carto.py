#!/usr/bin/env python3
"""Reproduce Fig. 3c-e 3D city MAE maps over CARTO Positron tiles."""
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import Polygon
from PIL import Image
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
R = 6378137.0
STYLE = "light_nolabels"
CACHE = Path.home() / ".cache" / "carto_tiles"
CREDIT = "© OpenStreetMap contributors © CARTO"
LABEL = "#8a99a4"
OUTLINE = dict(color="#333333", linewidth=0.7)
OUT = Path(os.environ.get("FIG3_OUT", S.OUT / "Fig3"))
FOVY = 2 * math.atan(0.5 / 1.5)
PITCH, BEARING = 42.0, 6.0
_VECTORS = {}


def _load_vectors():
    if not _VECTORS:
        nine = gpd.read_file(
            S.NE / "ne_10m_admin_0_boundary_lines_maritime_indicator_chn/"
            "ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp"
        )
        countries = gpd.read_file(
            S.NE / "ne_10m_admin_0_countries_chn/ne_10m_admin_0_countries_chn.shp"
        )
        _VECTORS["NINE"] = nine
        _VECTORS["C"] = countries
        _VECTORS["CHINA"] = countries[
            countries.SOVEREIGNT.isin(["China", "Scarborough Reef"])
        ].dissolve()
        _VECTORS["USA"] = countries[
            countries.ADMIN == "United States of America"
        ].clip(box(-128, 23, -64, 50))
    return _VECTORS


# ----------------------------------------------------------------------------------------------- tiles
def key():
    k = os.environ.get("CARTO_BASEMAP_KEY") or (Path.home() / ".carto_basemap_key").read_text().strip()
    assert k, "no CARTO basemap key"
    return k


def merc(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return R * np.deg2rad(lon), R * np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2))


def inv_merc(x, y):
    return np.rad2deg(np.asarray(x) / R), np.rad2deg(2 * np.arctan(np.exp(np.asarray(y) / R)) - np.pi / 2)


def tile_xy(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def tile_lonlat(x, y, z):
    n = 2 ** z
    return x / n * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def get_tile(z, x, y, style=STYLE):
    f = CACHE / style / str(z) / str(x) / f"{y}@2x.png"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://basemaps.cartocdn.com/{style}/{z}/{x}/{y}@2x.png?key={key()}"
        tmp = f.with_suffix(".part")
        for attempt in range(12):
            r = subprocess.run(["curl", "-sf", "-m", "30", "-A", "UHI-E3LLM-figures/1.0", "-o", str(tmp), url])
            if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                break
            if attempt == 11:
                raise RuntimeError(f"tile {z}/{x}/{y} failed (curl {r.returncode})")
            time.sleep(1 + attempt)
        tmp.rename(f)
    return Image.open(f).convert("RGB")


def mosaic(extent, z, style=STYLE):
    lon0, lon1, lat0, lat1 = extent
    lat0, lat1 = max(lat0, -85.0), min(lat1, 85.0)
    tx0, ty0 = tile_xy(max(lon0, -180), lat1, z)
    tx1, ty1 = tile_xy(min(lon1, 180) - 1e-9, lat0, z)
    xs, ys = range(int(tx0), int(tx1) + 1), range(int(ty0), int(ty1) + 1)
    img = Image.new("RGB", (512 * len(xs), 512 * len(ys)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            img.paste(get_tile(z, x, y, style), (512 * i, 512 * j))
    w_lon, n_lat = tile_lonlat(xs[0], ys[0], z)
    e_lon, s_lat = tile_lonlat(xs[-1] + 1, ys[-1] + 1, z)
    (mx0, mx1), (my0, my1) = merc([w_lon, e_lon], [n_lat, s_lat])
    return img, [mx0, mx1, my1, my0]


# ----------------------------------------------------------------------------------------------- camera
class Camera:
    """Perspective camera over Web Mercator coordinates."""

    def __init__(self, lon, lat, pitch, bearing, width_deg, W, H):
        self.W, self.H = W, H
        self.F = 0.5 * H / math.tan(FOVY / 2)
        self.s = R * math.radians(width_deg) / W
        self.D = self.F * self.s
        t, b = math.radians(pitch), math.radians(bearing)
        self.f = np.array([math.sin(t) * math.sin(b), math.sin(t) * math.cos(b), -math.cos(t)])
        self.r = np.array([math.cos(b), -math.sin(b), 0.0])
        self.u = np.cross(self.r, self.f)
        tx, ty = merc(lon, lat)
        self.C = np.array([float(tx), float(ty), 0.0]) - self.D * self.f

    def project(self, X, Y, Z=0.0):
        P = np.stack(np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float), np.asarray(Z, float)), -1)
        v = P - self.C
        d = v @ self.f
        return self.W / 2 + self.F * (v @ self.r) / d, self.H / 2 + self.F * (v @ self.u) / d, d

    def unproject(self, sx, sy):
        sx, sy = np.asarray(sx, float), np.asarray(sy, float)
        dvec = self.f[None] + ((sx - self.W / 2) / self.F)[:, None] * self.r[None] \
            + ((sy - self.H / 2) / self.F)[:, None] * self.u[None]
        t = -self.C[2] / dvec[:, 2]
        P = self.C[None] + t[:, None] * dvec
        return P[:, 0], P[:, 1]

    def corners_lonlat(self):
        gx, gy = self.unproject([0, self.W, self.W, 0], [self.H, self.H, 0, 0])
        return inv_merc(gx, gy)


def homography(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def ground_image(cam, z, style=STYLE, margin=0.05):
    W, H = cam.W, cam.H
    cx, cy = np.array([0, W, W, 0], float), np.array([H, H, 0, 0], float)
    gx, gy = cam.unproject(cx, cy)
    lon, lat = inv_merc(gx, gy)
    dl, dp = (lon.max() - lon.min()) * margin, (lat.max() - lat.min()) * margin
    img, (mx0, mx1, my0, my1) = mosaic((lon.min() - dl, lon.max() + dl, lat.min() - dp, lat.max() + dp), z, style)
    Wm, Hm = img.size
    src_px = np.c_[(gx - mx0) / (mx1 - mx0) * Wm, (my1 - gy) / (my1 - my0) * Hm]
    dst_px = np.c_[cx, H - cy]
    Hinv = homography(dst_px, src_px)
    return img.transform((W, H), Image.PERSPECTIVE, tuple(Hinv.ravel()[:8]), resample=Image.BICUBIC)


# ----------------------------------------------------------------------------------------------- drawing
def lines(ax, cam, gdf, lonlat_box, **kw):
    for geom in gdf.clip(box(*lonlat_box)).geometry:
        if geom is None or geom.is_empty:
            continue
        for part in getattr(geom, "geoms", [geom]):
            rings = [part.exterior, *part.interiors] if part.geom_type == "Polygon" else [part]
            for ring in rings:
                xy = np.asarray(ring.coords)
                sx, sy, d = cam.project(*merc(xy[:, 0], xy[:, 1]))
                if (d > 0).all():
                    ax.plot(sx, sy, solid_joinstyle="round", solid_capstyle="round", **kw)


def names(ax, cam, items, size):
    for t, lon, lat in items:
        sx, sy, d = cam.project(*merc(lon, lat))
        if d > 0 and 0.04 * cam.W < sx < 0.96 * cam.W and 0.05 * cam.H < sy < 0.95 * cam.H:
            ax.text(sx, sy, t, ha="center", va="center", fontsize=size, color=LABEL, family="DejaVu Sans",
                    fontweight="semibold", linespacing=0.95, zorder=3,
                    path_effects=[pe.withStroke(linewidth=1.2, foreground="white")])


def ne_names(selection=None, max_min_label=2.0):
    countries = _load_vectors()["C"]
    c = countries[countries.NAME_EN.isin(selection)] if selection is not None else countries[countries.MIN_LABEL <= max_min_label]
    short = {"United States of America": "United States", "Democratic Republic of the Congo": "DR Congo",
             "People's Republic of China": "China"}
    out = []
    for en, x, y in zip(c.NAME_EN, c.LABEL_X, c.LABEL_Y):
        n = short.get(en, en).upper()
        if " " in n and len(n) > 9:
            n = n.replace(" ", "\n", 1)
        out.append((n, x, y))
    return out


def shade(rgb, k):
    rgb = np.asarray(rgb, float)
    return tuple(np.clip(rgb * k, 0, 1)) if k <= 1 else tuple(rgb + (1 - rgb) * (k - 1))


def columns(ax, cam, lon, lat, height, colours, radius):
    X, Y = merc(lon, lat)
    ang = np.deg2rad([0, 90, 180, 270])
    for i in np.argsort(-cam.project(X, Y, 0)[2]):
        vx, vy = X[i] + radius * np.cos(ang), Y[i] + radius * np.sin(ang)
        bx, by, _ = cam.project(vx, vy, 0)
        tx, ty, _ = cam.project(vx, vy, height[i])
        c = colours[i]
        for k in range(4):
            k2 = (k + 1) % 4
            nx, ny = math.cos(ang[k] + math.pi / 4), math.sin(ang[k] + math.pi / 4)
            mx, my = (vx[k] + vx[k2]) / 2, (vy[k] + vy[k2]) / 2
            if nx * (cam.C[0] - mx) + ny * (cam.C[1] - my) <= 0:
                continue
            lit = -(nx * cam.r[0] + ny * cam.r[1])
            col = shade(c, 1.0 + 0.25 * lit if lit > 0 else 1.0 + 0.30 * lit)
            ax.add_patch(Polygon([(bx[k], by[k]), (bx[k2], by[k2]), (tx[k2], ty[k2]), (tx[k], ty[k])],
                                 closed=True, facecolor=col, edgecolor=col, linewidth=0.15, zorder=5))
        ax.add_patch(Polygon(np.c_[tx, ty], closed=True, facecolor=shade(c, 1.2), edgecolor=shade(c, 0.85),
                             linewidth=0.15, zorder=5))


def columns_flat(ax, cam, lon, lat, height_px, colours, radius, lean=0.9):
    X, Y = merc(lon, lat)
    ang = np.deg2rad([0, 90, 180, 270])
    bx0, by0, _ = cam.project(X, Y, 0)
    for i in np.argsort(-by0):
        vx, vy = X[i] + radius * np.cos(ang), Y[i] + radius * np.sin(ang)
        bx, by, _ = cam.project(vx, vy, 0)
        dx, dy = lean * (bx0[i] - cam.W / 2) / (cam.W / 2) * height_px[i] * 0.5, height_px[i]
        tx, ty = bx + dx, by + dy
        c = colours[i]
        for k in range(4):
            k2 = (k + 1) % 4
            nx, ny = math.cos(ang[k] + math.pi / 4), math.sin(ang[k] + math.pi / 4)
            if nx * dx + ny * dy >= 0:
                continue
            col = shade(c, 1.0 + 0.25 * -nx if nx < 0 else 1.0 - 0.30 * nx)
            ax.add_patch(Polygon([(bx[k], by[k]), (bx[k2], by[k2]), (tx[k2], ty[k2]), (tx[k], ty[k])],
                                 closed=True, facecolor=col, edgecolor=col, linewidth=0.1, zorder=5))
        ax.add_patch(Polygon(np.c_[tx, ty], closed=True, facecolor=shade(c, 1.2), edgecolor=shade(c, 0.85),
                             linewidth=0.1, zorder=5))


def corner_labels(ax, cam, size=6):
    lon, lat = cam.corners_lonlat()
    pos = [(0, 1, "left", "bottom"), (1, 1, "right", "bottom"), (1, 0, "right", "top"), (0, 0, "left", "top")]
    for (fx, fy, ha, va), lo, la in zip(pos, lon, lat):
        ax.annotate(f"{S.deg_label(la, 'lat')}, {S.deg_label(lo, 'lon')}", (fx, fy), xycoords="axes fraction",
                    xytext=(0, 2.5 if fy else -2.5), textcoords="offset points", ha=ha, va=va, fontsize=size,
                    color="#222222")
    return lon, lat


def credit(ax, size=4.5):
    ax.text(0.006, 0.012, CREDIT, transform=ax.transAxes, ha="left", va="bottom", fontsize=size, color="#333333",
            zorder=50, bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))


def scs_inset(ax, frac_w=0.19, ext=(106.0, 124.0, 2.0, 24.0)):
    (x0, x1), (y0, y1) = merc(ext[:2], ext[2:])
    bb = ax.get_position()
    fig_w, fig_h = ax.figure.get_size_inches()
    frac_h = frac_w * (bb.width * fig_w) * (y1 - y0) / (x1 - x0) / (bb.height * fig_h)
    ins = ax.inset_axes([1 - frac_w, 0, frac_w, frac_h], zorder=40)
    img, e = mosaic(ext, 4)
    ins.imshow(np.asarray(img), extent=e, origin="upper", interpolation="lanczos")
    vecs = _load_vectors()
    vecs["NINE"].to_crs(3857).plot(ax=ins, color="#333333", linewidth=0.6)
    vecs["CHINA"].boundary.to_frame("geometry").to_crs(3857).plot(ax=ins, color="#333333", linewidth=0.4)
    ins.set_xlim(x0, x1); ins.set_ylim(y0, y1)
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_linewidth(0.6); sp.set_color("#333333")
    kw = dict(fontsize=5, color="#222222", zorder=60, transform=ax.transAxes,
              bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"))
    g = 0.010
    ax.text(1 - frac_w, frac_h + g, f"{ext[0]:g}°E", ha="left", va="bottom", **kw)
    ax.text(1, frac_h + g, f"{ext[1]:g}°E", ha="right", va="bottom", **kw)
    ax.text(1 - frac_w + g * 0.6, frac_h - g, f"{ext[3]:g}°N", ha="left", va="top", **kw)
    ax.text(1 - frac_w + g * 0.6, g, f"{ext[2]:g}°N", ha="left", va="bottom", **kw)


# ----------------------------------------------------------------------------------------------- panels
def _build_panels():
    return {
        "c": dict(extent=(-180.0, 180.0, -50.0, 72.0), pitch=0.0, bearing=0.0, width=360.0, W=4400, z=4, fig_w=7.2,
                  radius=0.0016, hmax=0.068, names=ne_names(), name_size=3.4),
        "d": dict(centre=(-96.5, 37.0), pitch=PITCH, bearing=BEARING, width=60.0, px=(3000, 1850), z=5, fig_w=3.6,
                  radius=0.011, hmax=0.20, name_size=4.6,
                  names=ne_names(["United States of America", "Mexico", "Cuba", "The Bahamas", "Guatemala", "Canada"])),
        "e": dict(centre=(106.0, 32.6), pitch=PITCH, bearing=BEARING, width=69.0, px=(3000, 1850), z=5, fig_w=3.6,
                  radius=0.011, hmax=0.33, name_size=4.6,
                  names=ne_names(["People's Republic of China", "Mongolia", "Kyrgyzstan", "Kazakhstan", "Nepal",
                                  "Bhutan", "Bangladesh", "India", "Laos", "Myanmar", "Vietnam", "North Korea",
                                  "South Korea", "Japan"])),
    }


def fig3(only=None):
    vecs = _load_vectors()
    panels = _build_panels()
    m = pd.read_csv(S.DATA / "Fig3/Fig3cde_city_mae_map.csv")
    subsets = {"d": m.loc[m.in_us, "city_id"].tolist(), "e": m.loc[m.in_china, "city_id"].tolist()}
    lo, hi = m.mae.min(), m.mae.max()
    colour = lambda v: S.green_lab((v - lo) / (hi - lo))
    ids = {"c": m.city_id.tolist(), "d": subsets["d"], "e": subsets["e"]}
    for p, cfg in panels.items():
        if only and p not in only:
            continue
        d = m.set_index("city_id").loc[ids[p]].reset_index()
        if "extent" in cfg:
            lon0, lon1, lat0, lat1 = cfg["extent"]
            (x0, x1), (y0, y1) = merc([lon0, lon1], [lat0, lat1])
            W = cfg["W"]
            H = int(round(W * (y1 - y0) / (x1 - x0)))
            centre = ((lon0 + lon1) / 2, float(inv_merc(0, (y0 + y1) / 2)[1]))
        else:
            (W, H), centre = cfg["px"], cfg["centre"]
        cam = Camera(*centre, cfg["pitch"], cfg["bearing"], cfg["width"], W, H)
        fig = plt.figure(figsize=(cfg["fig_w"], cfg["fig_w"] * H / W))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(np.asarray(ground_image(cam, cfg["z"])), extent=(0, W, 0, H), origin="upper",
                  interpolation="lanczos", zorder=0)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6); sp.set_color("#333333")
        glon, glat = cam.corners_lonlat()
        bb = (max(glon.min() - 15, -180), max(glat.min() - 10, -85), min(glon.max() + 15, 180),
              min(glat.max() + 10, 85))
        if p == "d":
            lines(ax, cam, vecs["USA"].boundary.to_frame("geometry"), bb, zorder=2, **OUTLINE)
        if p == "e":
            lines(ax, cam, vecs["CHINA"].boundary.to_frame("geometry"), bb, zorder=2, **OUTLINE)
            lines(ax, cam, vecs["NINE"], bb, color="#333333", linewidth=0.6, zorder=2)
        names(ax, cam, cfg["names"], cfg["name_size"])
        cols = [colour(v) for v in d.mae]
        if p == "c":
            columns_flat(ax, cam, d.longitude.to_numpy(), d.latitude.to_numpy(), d.mae.to_numpy() / hi * cfg["hmax"] * H,
                         cols, cfg["radius"] * cam.s * W)
        else:
            columns(ax, cam, d.longitude.to_numpy(), d.latitude.to_numpy(), d.mae.to_numpy() / hi * cfg["hmax"] * cam.D,
                    cols, cfg["radius"] * cam.s * W)
        lon_c, lat_c = corner_labels(ax, cam)
        if p == "e":
            scs_inset(ax)
        S.save(fig, OUT, f"Fig3{p}")
        print(f"Fig3{p}: {len(d)} cities; pitch {cfg['pitch']}, bearing {cfg['bearing']}; corners (lat, lon) "
              + "; ".join(f"{a:.1f}, {b:.1f}" for a, b in zip(lat_c, lon_c)))


if __name__ == "__main__":
    S.setup(9)
    fig3(sys.argv[1:] or None)
