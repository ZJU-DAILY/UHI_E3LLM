# External Base-Map Resources

Before running `bash scripts/run_figures.sh` to reproduce the geographical map panels (**Figs. 2d–f, 3c–e, 4a, and 6b–d**), download the public base-map resources below and place them at the paths listed relative to the repository root.

All other panels (**Figs. 2a–c, 2g, 2h, 3a–b, 4b–c, 5a, 5c, and Supplementary Figs. 1a–b and 2a–e**) use only the files in `data/figures/`.

## 1. Köppen–Geiger Climate Classification (1991–2020, 1 km) — used in Fig. 2(d–f)

- **Source**: Beck, H. E. et al. High-resolution (1 km) Köppen–Geiger maps for 1901–2099 based on constrained CMIP6 projections. *Sci. Data* **10**, 724 (2023) — <https://doi.org/10.6084/m9.figshare.21789074> (CC BY 4.0)
- **Download**: `koppen_geiger_tif.zip` → extract `1991_2020/koppen_geiger_0p00833333.tif`
- **Target path**:
  ```text
  resources/koppen_geiger/koppen_geiger_0p00833333.tif
  ```

## 2. Natural Earth Vector Map Data (Public Domain) — used in Figs. 2(d–f), 3(c–e), and 6(b–d)

Download from <https://www.naturalearthdata.com/downloads/> (v5.1.x, Public Domain) and extract each shapefile bundle (`.shp`, `.dbf`, `.shx`, `.prj`, `.cpg`) into the corresponding directory:

| Dataset | Download URL | Target path (relative to repository root) | Used in |
|---|---|---|---|
| Admin 0 – Countries (1:10m, default worldview) | <https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip> | `resources/natural_earth/ne_10m_admin_0_countries/ne_10m_admin_0_countries.shp` | Fig. 2(e) |
| Admin 0 – Countries (1:10m, China point-of-view) | <https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries_chn.zip> | `resources/natural_earth/ne_10m_admin_0_countries_chn/ne_10m_admin_0_countries_chn.shp` | Figs. 2(f), 3(c–e) |
| Admin 0 – Maritime Indicators (1:10m, China point-of-view) | <https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_boundary_lines_maritime_indicator_chn.zip> | `resources/natural_earth/ne_10m_admin_0_boundary_lines_maritime_indicator_chn/ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp` | Figs. 2(f), 3(e) |
| Land Polygons (1:110m) | <https://naciscdn.org/naturalearth/110m/physical/ne_110m_land.zip> | `resources/natural_earth/ne_110m_land/ne_110m_land.shp` | Fig. 6(b–d) |

## 3. Online Map Tiles 

- **Fig. 3(c–e) — CARTO Positron (`light_nolabels`)**:
  - Obtain a free non-commercial CARTO Basemaps API key at <https://carto.com/basemaps/apikey> (CARTO Basemaps Terms: <https://carto.com/legal/basemap-terms>; attribution: `© OpenStreetMap contributors © CARTO`).
  - Provide the key via the `CARTO_BASEMAP_KEY` environment variable or save it in `~/.carto_basemap_key`.
  - Tiles are cached locally in `~/.cache/carto_tiles`.
- **Fig. 4(a) — OpenStreetMap Standard tiles**:
  - Fetched automatically from `https://tile.openstreetmap.org/{z}/{x}/{y}.png` (`© OpenStreetMap contributors`, ODbL) and cached locally in `~/.cache/osm_tiles`.

## 4. Headless QGIS Environment — used in Fig. 2(d–f)

`scripts/figures/fig2_def_qgis.py` renders Fig. 2(d–f) headlessly via PyQGIS (`QT_QPA_PLATFORM=offscreen`). Install QGIS in a dedicated conda environment (for example, `conda create -n qgis -c conda-forge qgis`) and pass its prefix when invoking `scripts/run_figures.sh`:

```bash
QGIS_ENV=/path/to/conda/envs/qgis bash scripts/run_figures.sh
```
