#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

VENV="${VENV:-/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/py_env}"
export PATH="${VENV}/bin:${PATH}"

TORCHRUN="${VENV}/bin/torchrun"
if [[ -z "${EXPERIMENT:-}" && $# -gt 0 && "$1" != *=* ]]; then
  EXPERIMENT="$1"
  shift
fi

if [[ -z "${EXPERIMENT:-}" ]]; then
  echo "ERROR: experiment name is required." >&2
  echo "Usage: EXPERIMENT=<experiment_name> bash/start_train_multinode.sh [hydra_overrides...]" >&2
  echo "   or: bash/start_train_multinode.sh <experiment_name> [hydra_overrides...]" >&2
  exit 2
fi

if [[ ! -x "${TORCHRUN}" ]]; then
  echo "ERROR: torchrun not found in ${VENV}" >&2
  exit 1
fi

NPROC_PER_NODE="${PET_NPROC_PER_NODE:-${NUM_PROCESSES:-8}}"

# No scheduler-provided multi-node metadata: run a single-node job.
if [[ -z "${PET_NNODES:-}" && -z "${PET_NODE_RANK:-}" && -z "${PET_MASTER_ADDR:-}" && -z "${PET_MASTER_PORT:-}" ]]; then
  exec "${TORCHRUN}" \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NPROC_PER_NODE}" \
    -m scripts.train \
    "experiment=${EXPERIMENT}" \
    "$@"
fi

NNODES="${PET_NNODES:?PET_NNODES is required for multi-node training}"
NODE_RANK="${PET_NODE_RANK:?PET_NODE_RANK is required for multi-node training}"
MASTER_ADDR="${PET_MASTER_ADDR:-${MASTER_ADDR:?PET_MASTER_ADDR or MASTER_ADDR is required for multi-node training}}"
MASTER_PORT="${PET_MASTER_PORT:-${MASTER_PORT:-29500}}"

exec "${TORCHRUN}" \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m scripts.train \
  "experiment=${EXPERIMENT}" \
  "$@"
