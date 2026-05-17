#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

VENV="${VENV:-/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/py_env}"
export PATH="${VENV}/bin:${PATH}"

TORCHRUN="${VENV}/bin/torchrun"
PYTHON_BIN="${VENV}/bin/python"

if [[ ! -x "${TORCHRUN}" || ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: invalid venv binaries: torchrun or python not found in ${VENV}" >&2
  exit 1
fi

# 无分布式环境变量 → 本机多卡 torchrun 启动
if [[ -z "${PET_NNODES:-}" && -z "${PET_NODE_RANK:-}" && -z "${PET_MASTER_ADDR:-}" && -z "${PET_MASTER_PORT:-}" && -z "${WORLD_SIZE:-}" && -z "${RANK:-}" && -z "${LOCAL_RANK:-}" ]]; then
  NPROC_PER_NODE="${PET_NPROC_PER_NODE:-8}"
  exec "${TORCHRUN}" \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NPROC_PER_NODE}" \
    -m scripts.train \
    experiment=moss_audio_tokenizer_flow \
    "trainer.devices=${NPROC_PER_NODE}" \
    "$@"
fi

NNODES="${PET_NNODES:-1}"
NODE_RANK="${PET_NODE_RANK:-0}"
NPROC_PER_NODE="${PET_NPROC_PER_NODE:-8}"
WORLD_SIZE_DETECTED="${WORLD_SIZE:-}"

# 当 PET_NNODES 未显式给出时，优先使用 WORLD_SIZE 推断；如果 WORLD_SIZE 对不上按 1:1 兜底。
if [[ "${PET_NNODES:-}" == "" && -n "${WORLD_SIZE_DETECTED}" && "${WORLD_SIZE_DETECTED}" -gt 1 ]]; then
  if [[ "${NPROC_PER_NODE}" -gt 0 ]]; then
    guess_nodes=$((WORLD_SIZE_DETECTED / NPROC_PER_NODE))
    if [[ $((WORLD_SIZE_DETECTED % NPROC_PER_NODE)) -eq 0 ]]; then
      NNODES="${guess_nodes}"
    else
      NNODES="${WORLD_SIZE_DETECTED}"
      NPROC_PER_NODE=1
    fi
  else
    NNODES=1
    NPROC_PER_NODE="${WORLD_SIZE_DETECTED}"
  fi
fi

# 如果平台注入了 WORLD_SIZE，但和我们推断到的 nnodes * nproc 不一致，忽略 WORLD_SIZE；继续用已确定的 nnodes/nproc。
if [[ -n "${WORLD_SIZE_DETECTED}" && "${WORLD_SIZE_DETECTED}" -ne $((NNODES * NPROC_PER_NODE)) ]]; then
  echo "WARN: WORLD_SIZE=${WORLD_SIZE_DETECTED} 与推断训练规模 (${NNODES} * ${NPROC_PER_NODE} = $((NNODES * NPROC_PER_NODE))) 不一致，已忽略 WORLD_SIZE." >&2
fi

MASTER_ADDR="${PET_MASTER_ADDR:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${PET_MASTER_PORT:-${MASTER_PORT:-29500}}"

exec "${TORCHRUN}" \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m scripts.train \
  experiment=moss_audio_tokenizer_flow \
  "trainer.num_nodes=${NNODES}" \
  "trainer.devices=${NPROC_PER_NODE}" \
  "$@"
