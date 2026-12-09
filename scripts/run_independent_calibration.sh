#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
cd "${ROOT}"

MODEL="${MODEL:-deepseek-8b_merged__Global500}"
DISTILLED_ADAPTER_ROOT="${DISTILLED_ADAPTER_ROOT:-${ROOT}/model_adapters/explanation_distilled/${MODEL}}"
CALIBRATION_EXPECTED_CITIES="${CALIBRATION_EXPECTED_CITIES:-100}"
INVALID_POLICY="${INVALID_POLICY:-error}"
CALIBRATION_DATASET="${OUTPUT_ROOT}/calibration/dataset"

run_logged prepare_calibration_dataset "${PYTHON}" scripts/prepare_calibration_dataset.py \
  --data_dir "${DATA_DIR}" \
  --output_dir "${CALIBRATION_DATASET}" \
  --expected_cities "${CALIBRATION_EXPECTED_CITIES}"

DATA_DIR="${CALIBRATION_DATASET}" GPU_ID="${GPU_ID}" \
BASE_MODEL="${MODEL}" DISTILLED_ADAPTER_ROOT="${DISTILLED_ADAPTER_ROOT}" \
DISTILLED_OUTPUT_DIR="${OUTPUT_ROOT}/calibration/distilled_epochs" \
DISTILLED_ENSEMBLE_OUTPUT="${OUTPUT_ROOT}/calibration/ensemble" \
DISTILLED_EPOCHS="0 1" DISTILLED_MODE=test \
DISTILLED_EXPECTED_CITIES="${CALIBRATION_EXPECTED_CITIES}" \
DISTILLED_EXPECTED_SAMPLES_PER_CITY=36 \
DISTILLED_INVALID_POLICY="${INVALID_POLICY}" \
DISTILLED_LOG_PREFIX=calibration \
  bash "${ROOT}/scripts/run_distilled_ensemble_inference.sh"

cal_path="${OUTPUT_ROOT}/calibration/ensemble/city_results"
test_path="${OUTPUT_ROOT}/main_ensemble/ensemble/city_results"
if [[ ! -e "${cal_path}" || ! -e "${test_path}" ]]; then
  echo "Missing predictions for UHI-E3LLM: calibration=${cal_path}, test=${test_path}" >&2
  exit 1
fi

run_logged independent_calibration_UHI_E3LLM \
  "${PYTHON}" scripts/calibrate_prediction_intervals.py \
  --calibration_predictions "${cal_path}" \
  --test_predictions "${test_path}" \
  --output_dir "${OUTPUT_ROOT}/uncertainty/calibration/UHI_E3LLM" \
  --quantile 0.90 \
  --expected_calibration_cities "${CALIBRATION_EXPECTED_CITIES}" \
  --expected_test_cities 100 \
  --expected_samples_per_city 36 \
  --calibration_city_manifest "${DATA_DIR}/city_metrics/calibration_cities.csv" \
  --test_city_manifest "${DATA_DIR}/city_metrics/city_metrics_test.csv"
