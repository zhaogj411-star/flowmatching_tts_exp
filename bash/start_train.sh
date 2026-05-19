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
if [[ -z "${EXPERIMENT:-}" && $# -gt 0 && "$1" != *=* ]]; then
  EXPERIMENT="$1"
  shift
fi

if [[ -z "${EXPERIMENT:-}" ]]; then
  echo "ERROR: experiment name is required." >&2
  echo "Usage: EXPERIMENT=<experiment_name> bash/start_train.sh [hydra_overrides...]" >&2
  echo "   or: bash/start_train.sh <experiment_name> [hydra_overrides...]" >&2
  exit 2
fi

exec "${ACCELERATE}" launch \
  --num_processes "${NUM_PROCESSES}" \
  --num_machines 1 \
  --dynamo_backend no \
  -m scripts.train \
  "experiment=${EXPERIMENT}" \
  "$@"
