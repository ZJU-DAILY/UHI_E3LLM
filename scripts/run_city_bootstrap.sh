#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
cd "${ROOT}"

predictions="${OUTPUT_ROOT}/main_ensemble/ensemble/city_results"
if [[ ! -e "${predictions}" ]]; then
  echo "Missing predictions for UHI-E3LLM: ${predictions}" >&2
  exit 1
fi

run_logged city_bootstrap_UHI_E3LLM "${PYTHON}" scripts/city_bootstrap.py \
  --predictions "${predictions}" \
  --output_dir "${OUTPUT_ROOT}/uncertainty/bootstrap/UHI_E3LLM" \
  --replicates 1000 \
  --seed 20260720 \
  --expected_cities 100 \
  --expected_samples_per_city 36
