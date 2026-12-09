#!/usr/bin/env bash
# Reproduce Figs. 2-6 and Supplementary Figs. 1-2 from data/figures/.
# External base-map resources for Figs. 2d-f, 3c-e, 4a, and 6b-d are listed in resources/RESOURCES.md.
#
# Usage:
#   bash scripts/run_figures.sh
#
# Optional environment overrides:
#   PYTHON=/path/to/python                 # Python with numpy, pandas, matplotlib, geopandas, Pillow
#   QGIS_ENV=/path/to/qgis_conda_env       # Conda environment prefix containing PyQGIS (for Fig. 2d-f)
#   FIGURE_DATA_DIR=/path/to/data/figures  # Defaults to <repo>/data/figures
#   FIGURE_RESOURCES_DIR=/path/to/resources# Defaults to <repo>/resources
#   FIGURE_DIR=/path/to/outputs/figures    # Defaults to <repo>/outputs/figures
#   CARTO_BASEMAP_KEY=...                  # Or save key in ~/.carto_basemap_key (for Fig. 3c-e)
#   STRICT_FIGURES=1                       # Fail instead of skipping if external map resources are absent

source "$(dirname "$0")/_common.sh"
cd "${ROOT}"

FIGURE_DATA_DIR="${FIGURE_DATA_DIR:-${ROOT}/data/figures}"
FIGURE_RESOURCES_DIR="${FIGURE_RESOURCES_DIR:-${ROOT}/resources}"
FIGURE_DIR="${FIGURE_DIR:-${OUTPUT_ROOT}/figures}"
STRICT_FIGURES="${STRICT_FIGURES:-0}"
QGIS_ENV="${QGIS_ENV:-}"

export FIGURE_DATA_DIR FIGURE_RESOURCES_DIR FIGURE_DIR
mkdir -p "${FIGURE_DIR}"

FIG_SCRIPTS="${ROOT}/scripts/figures"
NE_DIR="${FIGURE_RESOURCES_DIR}/natural_earth"
KOPPEN_TIF="${FIGURE_RESOURCES_DIR}/koppen_geiger/koppen_geiger_0p00833333.tif"

handle_missing_external() {
  local label="$1"
  local reason="$2"
  echo "[skip] ${label}: ${reason} (see resources/RESOURCES.md)" >&2
  if [[ "${STRICT_FIGURES}" == "1" ]]; then
    exit 1
  fi
}

resolve_qgis_python() {
  if [[ -n "${QGIS_ENV}" && -x "${QGIS_ENV}/bin/python" ]]; then
    printf '%s\n' "${QGIS_ENV}"
    return 0
  fi
  if command -v conda >/dev/null 2>&1; then
    local conda_base
    conda_base="$(conda info --base 2>/dev/null || true)"
    if [[ -n "${conda_base}" && -x "${conda_base}/envs/qgis/bin/python" ]]; then
      printf '%s\n' "${conda_base}/envs/qgis"
      return 0
    fi
  fi
  return 1
}

echo "=== Reproducing manuscript figures into: ${FIGURE_DIR} ==="

echo "[1/7] Fig. 2(a-c, g, h) ..."
run_logged figures_fig2_abcgh "${PYTHON}" -W ignore "${FIG_SCRIPTS}/fig2_abcgh.py"

echo "[2/7] Fig. 2(d-f) (headless QGIS) ..."
fig2def_missing=()
for required_file in \
  "${KOPPEN_TIF}" \
  "${NE_DIR}/ne_10m_admin_0_countries/ne_10m_admin_0_countries.shp" \
  "${NE_DIR}/ne_10m_admin_0_countries_chn/ne_10m_admin_0_countries_chn.shp" \
  "${NE_DIR}/ne_10m_admin_0_boundary_lines_maritime_indicator_chn/ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp"; do
  if [[ ! -f "${required_file}" ]]; then
    fig2def_missing+=("${required_file}")
  fi
done
if (( ${#fig2def_missing[@]} > 0 )); then
  handle_missing_external "Fig. 2(d-f)" "missing external map resource(s): ${fig2def_missing[0]}"
elif qgis_prefix="$(resolve_qgis_python)"; then
  run_logged figures_fig2_def_qgis env \
    PYTHONPATH="${qgis_prefix}/share/qgis/python" \
    QT_QPA_PLATFORM=offscreen \
    QGIS_PREFIX_PATH="${qgis_prefix}" \
    "${qgis_prefix}/bin/python" -W ignore "${FIG_SCRIPTS}/fig2_def_qgis.py" final
else
  handle_missing_external "Fig. 2(d-f)" "QGIS environment not found; set QGIS_ENV=/path/to/qgis_env"
fi

echo "[3/7] Fig. 3(a, b) ..."
run_logged figures_fig3_ab "${PYTHON}" -W ignore "${FIG_SCRIPTS}/fig3_ab.py"

echo "[4/7] Fig. 3(c-e) (CARTO Positron) ..."
fig3cde_missing=()
for required_file in \
  "${NE_DIR}/ne_10m_admin_0_countries_chn/ne_10m_admin_0_countries_chn.shp" \
  "${NE_DIR}/ne_10m_admin_0_boundary_lines_maritime_indicator_chn/ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp"; do
  if [[ ! -f "${required_file}" ]]; then
    fig3cde_missing+=("${required_file}")
  fi
done
if (( ${#fig3cde_missing[@]} > 0 )); then
  handle_missing_external "Fig. 3(c-e)" "missing Natural Earth resource: ${fig3cde_missing[0]}"
elif [[ -z "${CARTO_BASEMAP_KEY:-}" && ! -s "${HOME}/.carto_basemap_key" && ! -d "${HOME}/.cache/carto_tiles/light_nolabels" ]]; then
  handle_missing_external "Fig. 3(c-e)" "CARTO_BASEMAP_KEY or ~/.carto_basemap_key not set"
else
  run_logged figures_fig3_cde_carto "${PYTHON}" -W ignore "${FIG_SCRIPTS}/fig3_cde_carto.py"
fi

echo "[5/7] Fig. 4(a-c), Fig. 5(a, c), and Supplementary Fig. 2(a-e) ..."
if ! run_logged figures_fig4_a "${PYTHON}" -W ignore "${FIG_SCRIPTS}/fig4_a.py"; then
  handle_missing_external "Fig. 4(a)" "OpenStreetMap tile download failed (network access or ~/.cache/osm_tiles required)"
fi
run_logged figures_fig4_5_supp2 "${PYTHON}" -W ignore "${FIG_SCRIPTS}/fig4_5_supp2.py"

echo "[6/7] Fig. 6(b-d) ..."
if [[ ! -f "${NE_DIR}/ne_110m_land/ne_110m_land.shp" ]]; then
  handle_missing_external "Fig. 6(b-d)" "missing Natural Earth 1:110m land shapefile"
else
  run_logged figures_fig6_bcd "${PYTHON}" -W ignore "${FIG_SCRIPTS}/fig6_bcd.py"
fi

echo "[7/7] Supplementary Fig. 1(a, b) ..."
run_logged figures_supp_fig1 "${PYTHON}" -W ignore "${FIG_SCRIPTS}/supp_fig1.py"

echo "=== Figure reproduction finished. Outputs saved under: ${FIGURE_DIR} ==="
