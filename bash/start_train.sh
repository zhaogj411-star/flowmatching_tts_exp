#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

VENV="${VENV:-/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/py_env}"
export PATH="${VENV}/bin:${PATH}"

ACCELERATE="${VENV}/bin/accelerate"
if [[ ! -x "${ACCELERATE}" ]]; then
  ACCELERATE="accelerate"
fi

NUM_PROCESSES="${NUM_PROCESSES:-8}"
EXPERIMENT="${EXPERIMENT:-f5_tts_chartextencoder_melvocos}"

exec "${ACCELERATE}" launch \
  --num_processes "${NUM_PROCESSES}" \
  --num_machines 1 \
  --dynamo_backend no \
  -m scripts.train \
  "experiment=${EXPERIMENT}" \
  "trainer.devices=${NUM_PROCESSES}" \
  "$@"
