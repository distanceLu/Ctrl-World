#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="/cpfs01/lcx_workspace/envs/lcx-ctrl-world"
DATA_ROOT="/cpfs01/shiye_workspace/data/raw/welding_tri"
OUTPUT_DIR="/cpfs01/lcx_workspace/Ctrl-World/debug/welding_online_random_clips4"

CAMERAS=(
  "camera_044030420130"
  "camera_044030420182"
)

VIEW_BBOXES=(
  "600,250,640,640"
  "390,170,640,640"
)

NUM_SESSIONS="${NUM_SESSIONS:-12}"
SEED="${SEED:-2026}"
VERIFY_IMAGES="${VERIFY_IMAGES:-0}"

VERIFY_IMAGE_ARGS=()
if [[ "${VERIFY_IMAGES}" == "1" ]]; then
  VERIFY_IMAGE_ARGS+=(--verify-images)
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

python "${PROJECT_ROOT}/scripts/debug_welding_online_random_clips.py" \
  --data-root "${DATA_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --top-level-dirs RL teleoperation VLA \
  --camera-dirs "${CAMERAS[@]}" \
  --view-bboxes "${VIEW_BBOXES[@]}" \
  --video-size 320,320 \
  --manual-arc-buffer-us 17000000 \
  --num-sessions "${NUM_SESSIONS}" \
  --seed "${SEED}" \
  "${VERIFY_IMAGE_ARGS[@]}"
