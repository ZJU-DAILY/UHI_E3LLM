#!/usr/bin/env python3
"""Reproduce Fig. 2d-f headlessly via PyQGIS."""
import csv
import os
import sys
import tempfile
from pathlib import Path

from qgis.core import (Qgis, QgsApplication, QgsColorRampShader, QgsFeature, QgsField, QgsFillSymbol, QgsGeometry,
                       QgsLayoutExporter, QgsLayoutItemLabel, QgsLayoutItemMap, QgsLayoutItemPicture,
                       QgsLayoutItemShape, QgsLayoutPoint, QgsLayoutSize, QgsMarkerSymbol, QgsPalLayerSettings,
                       QgsPointXY, QgsPrintLayout, QgsProject, QgsRasterBandStats, QgsRasterLayer, QgsRasterShader,
                       QgsRectangle, QgsRuleBasedRenderer, QgsSingleBandPseudoColorRenderer, QgsSingleSymbolRenderer,
                       QgsSymbol, QgsTextBufferSettings, QgsTextFormat, QgsUnitTypes, QgsVectorLayer,
                       QgsVectorLayerSimpleLabeling, QgsGradientColorRamp, QgsLayoutRenderContext)
from qgis.PyQt.QtCore import QVariant, Qt
from qgis.PyQt.QtGui import QColor, QFont, QImage, QPainter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("FIGURE_DATA_DIR", ROOT / "data" / "figures"))
RES = Path(os.environ.get("FIGURE_RESOURCES_DIR", ROOT / "resources"))
D2 = DATA / "Fig2"
NE = RES / "natural_earth"
OUT = Path(os.environ.get("FIGURE_DIR", ROOT / "outputs" / "figures")) / "Fig2"
OUT.mkdir(parents=True, exist_ok=True)

KOPPEN = RES / "koppen_geiger" / "koppen_geiger_0p00833333.tif"
CITY_CSV, TRAIN_CSV, TEST_CSV = D2 / "city_metrics_with_uhi.csv", D2 / "city_metrics_train.csv", D2 / "city_metrics_test.csv"
COUNTRIES = NE / "ne_10m_admin_0_countries" / "ne_10m_admin_0_countries.shp"
COUNTRIES_CHN = NE / "ne_10m_admin_0_countries_chn" / "ne_10m_admin_0_countries_chn.shp"
CHINA_FEATURES = ("SOVEREIGNT", ["China", "Scarborough Reef"])
NINE_DASH = NE / "ne_10m_admin_0_boundary_lines_maritime_indicator_chn" / \
    "ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp"
SCS = QgsRectangle(106.0, 2.0, 124.0, 24.0)
SCS_SCALE = 0.7
REGIONS = D2 / "six_macro_regions.geojson"

COAST_TOL = 0.02
SERIF, SANS = "Liberation Serif", "Nimbus Sans"
WORLD = QgsRectangle(-180.0, -60.0, 180.0, 90.0)
US = QgsRectangle(-130.0, 20.0, -60.0, 60.0)
CHINA = QgsRectangle(70.0, 15.0, 140.0, 55.0)

BREAKS = [-1.7, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.5, 3.0]
CLASS_COLOURS = ["#15508d", "#337eb8", "#68abd0", "#acd2e5", "#f8bb9e", "#eb9172", "#d6604d", "#bd2d35", "#930e26"]
BELOW_COLOUR = CLASS_COLOURS[0]
ABOVE_COLOUR = CLASS_COLOURS[-1]
SIZE_CLASSES = [(0, 100, 0.8), (100, 150, 1.0), (150, 450, 1.2), (450, 800, 1.45), (800, 1500, 1.7), (1500, 11000, 2.0)]
SIZE_LEGEND = ["100-150 km²", "150-450 km²", "450-800 km²", "800-1500 km²", "1500-11000 km²"]

# Layout geometry (mm)
K, OX, OY = 1.479, 128.241, 194.691
mm = lambda x_pt, y_pt: ((x_pt - OX) * K, (y_pt - OY) * K)
PAGE_W, PAGE_H = 972 * 25.4 / 72, 660 * 25.4 / 72
MAP_D = (*mm(133.65, 200.10), 313.96, 313.96 / 2.4)
MAP_E = (*mm(183.21, 297.12), 112.0, 64.0)
MAP_F = (*mm(276.92, 297.12), 112.0, 64.0)
CBAR = (*mm(345.26, 233.93), 3.6, 36.0)
TEXT = {
    "uhii_title": ("UHII (°C)", SANS, 20, True, (333.36, 228.85)),
    "cb_max": ("3.00", SANS, 16, False, (337.41, 234.60)),
    "cb_min": ("-1.70", SANS, 16, False, (336.87, 255.32)),
    "ds_title": ("Dataset Split", SANS, 20, True, (137.00, 256.78)),
    "ds_train": ("Training Cities", SANS, 16, False, (142.22, 265.47)),
    "ds_test": ("Testing Cities", SANS, 16, False, (142.22, 271.56)),
    "ds_other": ("Unselected Cities", SANS, 16, False, (142.39, 277.64)),
    "us_title": ("United States", SANS, 15, True, (210.26, 291.67)),
    "cn_title": ("China", SANS, 15, True, (307.79, 292.35)),
    "size_title": ("Urban Size", SANS, 20, True, (135.30, 294.84)),
}
for i, (lab, y) in enumerate(zip(SIZE_LEGEND, (303.39, 310.49, 317.59, 324.69, 331.79))):
    TEXT[f"size_{i}"] = (lab, SANS, 16, False, ((138.25, 138.45, 138.66, 138.94, 139.26)[i], y))
DS_SYMBOLS = [("square", (136.72, 265.36)), ("triangle", (136.72, 271.45)), ("circle", (136.72, 277.53))]
SIZE_CIRCLES = [(135.02, 304.10), (135.02, 311.20), (135.02, 318.30), (135.02, 325.40), (135.02, 332.50)]
CALIB = {}


def init_qgis():
    QgsApplication.setPrefixPath(sys.prefix, True)
    app = QgsApplication([], False)
    app.initQgis()
    return app


def ids_from(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {int(float(r["id"])) for r in csv.DictReader(f) if r.get("id")}


def koppen_layer():
    lyr = QgsRasterLayer(str(KOPPEN), "Climate Zones")
    assert lyr.isValid(), KOPPEN
    prov = lyr.dataProvider()
    st = prov.bandStatistics(1, QgsRasterBandStats.All)
    lo, hi = int(st.minimumValue), int(st.maximumValue)
    ramp = QgsGradientColorRamp(QColor(240, 240, 240), QColor(150, 150, 150))
    sh = QgsColorRampShader()
    sh.setColorRampType(QgsColorRampShader.Discrete)
    tot = max(1, hi - lo)
    sh.setColorRampItemList([QgsColorRampShader.ColorRampItem(v, ramp.color(i / tot), str(v))
                             for i, v in enumerate(range(lo, hi + 1))])
    rs = QgsRasterShader()
    rs.setRasterShaderFunction(sh)
    lyr.setRenderer(QgsSingleBandPseudoColorRenderer(prov, 1, rs))
    print("Koppen codes", lo, hi, "nodata", prov.sourceNoDataValue(1) if prov.sourceHasNoDataValue(1) else None)
    return lyr


def colour_for(lo, hi):
    if hi <= BREAKS[0]:
        return BELOW_COLOUR
    if lo >= BREAKS[-1]:
        return ABOVE_COLOUR
    return CLASS_COLOURS[BREAKS.index(lo)]


def city_renderer(train, test, all_ids, vmin, vmax):
    cats = [("train", train & all_ids, "square"), ("test", test & all_ids, "triangle"),
            ("others", all_ids - train - test, "circle")]
    ranges = []
    if vmin < BREAKS[0]:
        ranges.append((vmin, BREAKS[0]))
    ranges += [(a, b) for a, b in zip(BREAKS[:-1], BREAKS[1:])]
    if vmax > BREAKS[-1]:
        ranges.append((BREAKS[-1], vmax))
    r = QgsRuleBasedRenderer(QgsSymbol.defaultSymbol(Qgis.GeometryType.Point))
    root = r.rootRule()
    root.removeChildAt(0)
    for _, ids, shape in cats:
        idexp = '"id" IN ({})'.format(", ".join(map(str, sorted(ids))))
        for s_lo, s_hi, size in SIZE_CLASSES:
            for c_lo, c_hi in ranges:
                lo_op = ">=" if c_lo > vmin else ">="
                hi_op = "<" if c_hi < vmax else "<="
                exp = (f'"Area" >= {s_lo} AND "Area" < {s_hi} AND "Amod2" {lo_op} {c_lo} AND "Amod2" {hi_op} {c_hi}'
                       f' AND ({idexp})')
                sym = QgsMarkerSymbol.createSimple({"name": shape, "size": str(size), "color": colour_for(c_lo, c_hi),
                                                    "outline_color": "48,52,59,235", "outline_style": "solid",
                                                    "outline_width": "0.18"})
                root.appendChild(QgsRuleBasedRenderer.Rule(sym, filterExp=exp))
    return r


def region_layers():
    reg = QgsVectorLayer(str(REGIONS), "Six Macro Regions Boundary", "ogr")
    assert reg.isValid()
    reg.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple(
        {"color": "255,255,255,0", "outline_color": "65,76,88,85", "outline_width": "0.22", "outline_style": "dash"})))
    lab = QgsVectorLayer("Point?crs=EPSG:4326", "Six Macro Region Labels", "memory")
    pr = lab.dataProvider()
    pr.addAttributes([QgsField("label", QVariant.String)])
    lab.updateFields()
    feats = []
    for text, lon, lat in [("North America", -108.0, 52.0), ("Latin America", -62.0, -20.0), ("Africa", 18.0, 4.0),
                           ("Europe", 16.0, 58.0), ("East Asia & Oceania", 140.0, -18.0), ("West Asia", 72.0, 31.0)]:
        f = QgsFeature(lab.fields())
        f.setAttribute("label", text)
        f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(lon, lat)))
        feats.append(f)
    pr.addFeatures(feats)
    lab.setRenderer(QgsSingleSymbolRenderer(QgsMarkerSymbol.createSimple(
        {"name": "circle", "size": "0", "color": "255,255,255,0", "outline_style": "no"})))
    tf = QgsTextFormat()
    tf.setFont(QFont(SERIF, 16, QFont.Bold))
    tf.setSize(16)
    tf.setColor(QColor(38, 44, 50, 190))
    buf = QgsTextBufferSettings()
    buf.setEnabled(True)
    buf.setSize(1.1)
    buf.setColor(QColor(255, 255, 255, 205))
    tf.setBuffer(buf)
    ls = QgsPalLayerSettings()
    ls.fieldName = "label"
    ls.displayAll = True
    ls.placement = Qgis.LabelPlacement.OverPoint
    ls.setFormat(tf)
    lab.setLabeling(QgsVectorLayerSimpleLabeling(ls))
    lab.setLabelsEnabled(True)
    return reg, lab


def country_subset(name, path, field, values, extent, points):
    src = QgsVectorLayer(str(path), name + " src", "ogr")
    assert src.isValid()
    bnd = QgsVectorLayer(f"Polygon?crs={src.crs().authid()}", name, "memory")
    parts = [f.geometry() for f in src.getFeatures() if f[field] in values]
    assert parts, (name, values)
    g = QgsGeometry.unaryUnion(parts).intersection(QgsGeometry.fromRect(extent))
    nf = QgsFeature(bnd.fields())
    nf.setGeometry(g)
    bnd.dataProvider().addFeatures([nf])
    sym = QgsSymbol.defaultSymbol(bnd.geometryType())
    sym.setColor(QColor(255, 255, 255, 0))
    sym.symbolLayer(0).setStrokeColor(QColor(20, 20, 20))
    sym.symbolLayer(0).setStrokeWidth(0.6)
    bnd.setRenderer(QgsSingleSymbolRenderer(sym))
    geoms = [f.geometry() for f in bnd.getFeatures()]
    pts = QgsVectorLayer(f"Point?crs={points.crs().authid()}", name + " cities", "memory")
    pts.dataProvider().addAttributes(points.fields())
    pts.updateFields()
    keep = [QgsFeature(f) for f in points.getFeatures()
            if extent.contains(f.geometry().asPoint()) and any(f.geometry().distance(g) <= COAST_TOL for g in geoms)]
    pts.dataProvider().addFeatures(keep)
    pts.setRenderer(points.renderer().clone())
    return bnd, pts, sorted(int(f["id"]) for f in keep)


def label(layout, key, text, family, size, bold, left_top_pt):
    it = QgsLayoutItemLabel(layout)
    it.setText(text)
    tf = QgsTextFormat()
    tf.setFont(QFont(family, size, QFont.Bold if bold else QFont.Normal))
    tf.setSize(size)
    tf.setColor(QColor(0, 0, 0))
    it.setTextFormat(tf)
    it.setMarginX(0)
    it.setMarginY(0)
    it.adjustSizeToText()
    x, y = mm(*left_top_pt)
    dx, dy = CALIB.get(key, (0.0, 0.0))
    it.attemptMove(QgsLayoutPoint(x + dx, y + dy, QgsUnitTypes.LayoutMillimeters))
    it.setId(key)
    layout.addLayoutItem(it)
    return it


def shape(layout, kind, x, y, w, h, fill, stroke=None, stroke_w=0.0):
    it = QgsLayoutItemShape(layout)
    it.setShapeType(kind)
    it.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
    it.attemptResize(QgsLayoutSize(w, h, QgsUnitTypes.LayoutMillimeters))
    sym = it.symbol().clone()
    sym.setColor(fill)
    sym.symbolLayer(0).setStrokeColor(stroke or QColor(0, 0, 0, 0))
    sym.symbolLayer(0).setStrokeWidth(stroke_w)
    if stroke is None:
        sym.symbolLayer(0).setStrokeStyle(0)
    it.setSymbol(sym)
    it.setFrameEnabled(False)
    layout.addLayoutItem(it)
    return it


def map_item(layout, geom, extent, layers):
    m = QgsLayoutItemMap(layout)
    m.attemptMove(QgsLayoutPoint(geom[0], geom[1], QgsUnitTypes.LayoutMillimeters))
    m.attemptResize(QgsLayoutSize(geom[2], geom[3], QgsUnitTypes.LayoutMillimeters))
    m.setFrameEnabled(False)
    m.setLayers([l for l in layers if l is not None])
    m.setExtent(extent)
    layout.addLayoutItem(m)
    e = m.extent()
    assert all(abs(u - v) < 1e-6 for u, v in zip((e.xMinimum(), e.yMinimum(), e.xMaximum(), e.yMaximum()), (extent.xMinimum(), extent.yMinimum(), extent.xMaximum(), extent.yMaximum()))), \
        ("map aspect does not match extent", e.toString())
    return m


def axes(layout, geom, extent, xticks, yticks, fmt_x, fmt_y):
    x0, y0, w, h = geom
    t = 0.3
    shape(layout, QgsLayoutItemShape.Rectangle, x0, y0 + h, w, 0.4, QColor(0, 0, 0))
    shape(layout, QgsLayoutItemShape.Rectangle, x0 - 0.4, y0, 0.4, h + 0.4, QColor(0, 0, 0))
    tick_font = QFont(SANS, 11)
    for v in xticks:
        x = x0 + (v - extent.xMinimum()) / extent.width() * w
        shape(layout, QgsLayoutItemShape.Rectangle, x - t / 2, y0 + h - 1.5, t, 1.5, QColor(0, 0, 0))
        lb = QgsLayoutItemLabel(layout)
        lb.setText(fmt_x(v))
        lb.setFont(tick_font)
        lb.setMarginX(0)
        lb.setMarginY(0)
        lb.adjustSizeToText()
        lb.attemptMove(QgsLayoutPoint(x - lb.rect().width() / 2, y0 + h + 1.2, QgsUnitTypes.LayoutMillimeters))
        layout.addLayoutItem(lb)
    for v in yticks:
        y = y0 + h - (v - extent.yMinimum()) / extent.height() * h
        shape(layout, QgsLayoutItemShape.Rectangle, x0, y - t / 2, 1.5, t, QColor(0, 0, 0))
        lb = QgsLayoutItemLabel(layout)
        lb.setText(fmt_y(v))
        lb.setFont(tick_font)
        lb.setMarginX(0)
        lb.setMarginY(0)
        lb.adjustSizeToText()
        lb.attemptMove(QgsLayoutPoint(x0 - lb.rect().width() - 1.6, y - lb.rect().height() / 2,
                                      QgsUnitTypes.LayoutMillimeters))
        layout.addLayoutItem(lb)
    body = QFont(SANS, 12)
    xl = QgsLayoutItemLabel(layout)
    xl.setText("Longitude")
    xl.setFont(body)
    xl.setMarginX(0)
    xl.setMarginY(0)
    xl.adjustSizeToText()
    xl.attemptMove(QgsLayoutPoint(x0 + w / 2 - xl.rect().width() / 2, y0 + h + 6.0, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(xl)
    yl = QgsLayoutItemLabel(layout)
    yl.setText("Latitude")
    yl.setFont(body)
    yl.setMarginX(0)
    yl.setMarginY(0)
    yl.adjustSizeToText()
    yl.setItemRotation(-90)
    yl.attemptMove(QgsLayoutPoint(x0 - 18.6, y0 + h / 2 + yl.rect().width() / 2, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(yl)


def _num(v):
    return f"{abs(v):.1f}".rstrip("0").rstrip(".")


def lon_label(v):
    return f"{_num(v)}°" + ("" if v == 0 else ("W" if v < 0 else "E"))


def lat_label(v):
    return f"{_num(v)}°" + ("" if v == 0 else ("S" if v < 0 else "N"))


def corner_labels(layout, geom):
    x0, y0, w, h = geom
    tf = QgsTextFormat()
    tf.setFont(QFont(SANS, 10))
    tf.setSize(10)
    tf.setColor(QColor(30, 30, 30))
    buf = QgsTextBufferSettings()
    buf.setEnabled(True)
    buf.setSize(0.8)
    buf.setColor(QColor(255, 255, 255, 230))
    tf.setBuffer(buf)
    top = y0 + (90 - 85) / 150 * h
    for text, ax, ay in [("85°N, 180°W", 0, 0), ("85°N, 180°E", 1, 0), ("60°S, 180°W", 0, 1), ("60°S, 180°E", 1, 1)]:
        lb = QgsLayoutItemLabel(layout)
        lb.setText(text)
        lb.setTextFormat(tf)
        lb.setMarginX(0)
        lb.setMarginY(0)
        lb.adjustSizeToText()
        r = lb.rect()
        x = x0 + 1.2 if ax == 0 else x0 + w - r.width() - 1.2
        y = top + 0.9 if ay == 0 else y0 + h - r.height() - 0.9
        lb.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
        layout.addLayoutItem(lb)


def colourbar(layout, tmp_dir: Path):
    w_px, h_px = 60, 600
    img = QImage(w_px, h_px, QImage.Format_ARGB32)
    img.fill(QColor(255, 255, 255, 0))
    p = QPainter(img)
    span = BREAKS[-1] - BREAKS[0]
    for (lo, hi), col in zip(zip(BREAKS[:-1], BREAKS[1:]), CLASS_COLOURS):
        y1 = int(round((1 - (hi - BREAKS[0]) / span) * (h_px - 1)))
        y2 = int(round((1 - (lo - BREAKS[0]) / span) * (h_px - 1)))
        for y in range(y1, y2 + 1):
            p.setPen(QColor(col))
            p.drawLine(0, y, w_px, y)
    p.end()
    path = tmp_dir / "Fig2d-f_colourbar.png"
    img.save(str(path))
    pic = QgsLayoutItemPicture(layout)
    pic.setPicturePath(str(path))
    pic.setResizeMode(QgsLayoutItemPicture.Stretch)
    pic.attemptMove(QgsLayoutPoint(CBAR[0], CBAR[1], QgsUnitTypes.LayoutMillimeters))
    pic.attemptResize(QgsLayoutSize(CBAR[2], CBAR[3], QgsUnitTypes.LayoutMillimeters))
    pic.setFrameEnabled(False)
    layout.addLayoutItem(pic)


def line_layer(path, name, colour, width):
    src = QgsVectorLayer(str(path), name, "ogr")
    assert src.isValid()
    sym = QgsSymbol.defaultSymbol(src.geometryType())
    if src.geometryType() == 2:
        sym.setColor(QColor(255, 255, 255, 0))
        sym.symbolLayer(0).setStrokeColor(colour)
        sym.symbolLayer(0).setStrokeWidth(width)
    else:
        sym.setColor(colour)
        sym.setWidth(width)
    src.setRenderer(QgsSingleSymbolRenderer(sym))
    return src


def scs_inset(layout, project, pts):
    w = SCS.width() * 112.0 / 70.0 * SCS_SCALE
    h = SCS.height() * 64.0 / 40.0 * SCS_SCALE
    x0, y0 = MAP_F[0] + MAP_F[2] - w, MAP_F[1] + MAP_F[3] - h
    lands = line_layer(COUNTRIES_CHN, "SCS countries", QColor(130, 130, 130), 0.15)
    dashes = line_layer(NINE_DASH, "SCS nine-dash line", QColor(20, 20, 20), 0.35)
    china, _, _ = country_subset("SCS China", COUNTRIES_CHN, *CHINA_FEATURES, SCS, pts)
    china.renderer().symbol().symbolLayer(0).setStrokeWidth(0.3)
    for l in (lands, dashes, china):
        project.addMapLayer(l)
    shape(layout, QgsLayoutItemShape.Rectangle, x0, y0, w, h, QColor(255, 255, 255), QColor(40, 40, 40), 0.3)
    map_item(layout, (x0, y0, w, h), SCS, [dashes, china, lands])
    tf = QgsTextFormat()
    f = QFont(SANS)
    f.setPointSizeF(7.5)
    tf.setFont(f)
    tf.setSize(7.5)
    tf.setColor(QColor(30, 30, 30))
    buf = QgsTextBufferSettings()
    buf.setEnabled(True)
    buf.setSize(0.6)
    buf.setColor(QColor(255, 255, 255, 230))
    tf.setBuffer(buf)
    E0, E1, N0, N1 = SCS.xMinimum(), SCS.xMaximum(), SCS.yMinimum(), SCS.yMaximum()
    for text, kind in [(f"{E0:g}°E", "top-left"), (f"{E1:g}°E", "top-right"),
                       (f"{N1:g}°N", "left-top"), (f"{N0:g}°N", "left-bottom")]:
        lb = QgsLayoutItemLabel(layout)
        lb.setText(text)
        lb.setTextFormat(tf)
        lb.setMarginX(0)
        lb.setMarginY(0)
        lb.adjustSizeToText()
        r = lb.rect()
        if kind == "top-left":
            x, y = x0, y0 - r.height() - 0.3
        elif kind == "top-right":
            x, y = x0 + w - r.width(), y0 - r.height() - 0.3
        elif kind == "left-top":
            x, y = x0 - r.width() - 0.6, y0
        else:
            x, y = x0 - r.width() - 0.6, y0 + h - r.height()
        lb.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
        layout.addLayoutItem(lb)


def build(text_as_paths):
    project = QgsProject.instance()
    project.clear()
    bg = koppen_layer()
    pts = QgsVectorLayer(f"file://{CITY_CSV}?delimiter=,&xField=centroid_x&yField=centroid_y&crs=epsg:4326",
                         "City UHI Data", "delimitedtext")
    assert pts.isValid()
    all_ids = {int(f["id"]) for f in pts.getFeatures()}
    idx = pts.fields().indexFromName("Amod2")
    vmin, vmax = pts.minimumValue(idx), pts.maximumValue(idx)
    pts.setRenderer(city_renderer(ids_from(TRAIN_CSV), ids_from(TEST_CSV), all_ids, vmin, vmax))
    reg, reg_lab = region_layers()
    us_b, us_p, us_ids = country_subset("United States Boundary", COUNTRIES, "ADMIN", ["United States of America"], US, pts)
    cn_b, cn_p, cn_ids = country_subset("China Boundary", COUNTRIES_CHN, *CHINA_FEATURES, CHINA, pts)
    for l in (bg, pts, reg, reg_lab, us_b, us_p, cn_b, cn_p):
        project.addMapLayer(l)

    layout = QgsPrintLayout(project)
    layout.initializeDefaults()
    layout.pageCollection().page(0).setPageSize(QgsLayoutSize(PAGE_W, PAGE_H, QgsUnitTypes.LayoutMillimeters))
    map_item(layout, MAP_D, WORLD, [reg_lab, pts, reg, bg])
    map_item(layout, MAP_E, US, [us_b, us_p, bg])
    dashes_main = line_layer(NINE_DASH, "nine-dash line (main)", QColor(20, 20, 20), 0.35)
    project.addMapLayer(dashes_main)
    map_item(layout, MAP_F, CHINA, [cn_b, cn_p, dashes_main, bg])
    scs_inset(layout, project, pts)
    axes(layout, MAP_E, US, [-130, -112.5, -95, -77.5, -60], [20, 30, 40, 50, 60], lon_label, lat_label)
    axes(layout, MAP_F, CHINA, [70, 87.5, 105, 122.5, 140], [15, 25, 35, 45, 55], lon_label, lat_label)
    corner_labels(layout, MAP_D)
    with tempfile.TemporaryDirectory() as tmp:
        colourbar(layout, Path(tmp))
        for key, (text, fam, size, bold, pos) in TEXT.items():
            label(layout, key, text, fam, size, bold, pos)
        kinds = {"square": QgsLayoutItemShape.Rectangle, "circle": QgsLayoutItemShape.Ellipse,
                 "triangle": QgsLayoutItemShape.Triangle}
        for kind, pos in DS_SYMBOLS:
            x, y = mm(*pos)
            shape(layout, kinds[kind], x, y, 5.0, 5.0, QColor(150, 150, 150), QColor(50, 50, 50), 0.2)
        for (_, _, size), pos in zip(SIZE_CLASSES[1:], SIZE_CIRCLES):
            x, y = mm(*pos)
            d = size * 1.5
            shape(layout, QgsLayoutItemShape.Ellipse, x, y, d, d, QColor(255, 255, 255, 0), QColor(0, 0, 0), 0.2)

        exp = QgsLayoutExporter(layout)
        pdf = QgsLayoutExporter.PdfExportSettings()
        pdf.dpi = 600
        pdf.rasterizeWholeImage = False
        pdf.forceVectorOutput = True
        pdf.textRenderFormat = (Qgis.TextRenderFormat.AlwaysOutlines if text_as_paths else Qgis.TextRenderFormat.AlwaysText)
        stem = "Fig2d-f"
        name = stem + ".pdf"
        target = (OUT / "Fig2d-f_calibration.pdf") if text_as_paths else OUT / name
        assert exp.exportToPdf(str(target), pdf) == QgsLayoutExporter.Success
        if not text_as_paths:
            img = QgsLayoutExporter.ImageExportSettings()
            img.dpi = 600
            assert exp.exportToImage(str(OUT / (stem + ".png")), img) == QgsLayoutExporter.Success
    print("drawn cities: world", len(all_ids), "US", len(us_ids), "China", len(cn_ids))
    return us_ids, cn_ids


if __name__ == "__main__":
    import json
    cal = RES / "fig2def_calibration.json"
    if cal.exists():
        CALIB.update(json.loads(cal.read_text()))
    app = init_qgis()
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    build(text_as_paths=(mode == "calibrate"))
    app.exitQgis()
