#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-/cpfs01/lcx_workspace/envs/lcx-ctrl-world}"
SOURCE_SUMMARY="${SOURCE_SUMMARY:-/cpfs01/lcx_workspace/data/ctrl_world/welding_index_320hw/summary.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/cpfs01/lcx_workspace/data/ctrl_world/welding_rollout_index_320hw}"

ROLLOUT_NUM_FRAMES="${ROLLOUT_NUM_FRAMES:-120}"
ROLLOUT_START_FRAME_INTERVAL="${ROLLOUT_START_FRAME_INTERVAL:-60}"
MAX_SEQUENCES_PER_SESSION="${MAX_SEQUENCES_PER_SESSION:-0}"
VERIFY_IMAGES="${VERIFY_IMAGES:-0}"

VERIFY_IMAGE_ARGS=()
if [[ "${VERIFY_IMAGES}" == "1" ]]; then
  VERIFY_IMAGE_ARGS+=(--verify-images)
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

cd "${PROJECT_ROOT}"

python scripts/build_welding_rollout_index.py \
  --source-summary "${SOURCE_SUMMARY}" \
  --output-root "${OUTPUT_ROOT}" \
  --rollout-num-frames "${ROLLOUT_NUM_FRAMES}" \
  --rollout-start-frame-interval "${ROLLOUT_START_FRAME_INTERVAL}" \
  --max-sequences-per-session "${MAX_SEQUENCES_PER_SESSION}" \
  "${VERIFY_IMAGE_ARGS[@]}"
