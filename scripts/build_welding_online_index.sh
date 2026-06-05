#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="/cpfs01/lcx_workspace/envs/lcx-ctrl-world"
DATA_ROOT="/cpfs01/shiye_workspace/data/raw/welding_tri"
OUTPUT_ROOT="/cpfs01/lcx_workspace/data/ctrl_world/welding_index_320hw"

CAMERAS=(
  "camera_044030420130"
  "camera_044030420182"
)

VIEW_BBOXES=(
  "600,250,640,640"
  "390,170,640,640"
)

# Anchor density per split. Train anchors are dense (every frame by default);
# val anchors are sparser to keep validation cheap.
TRAIN_START_FRAME_INTERVAL="${TRAIN_START_FRAME_INTERVAL:-1}"
VAL_START_FRAME_INTERVAL="${VAL_START_FRAME_INTERVAL:-10}"
VERIFY_IMAGES="${VERIFY_IMAGES:-0}"

VERIFY_IMAGE_ARGS=()
if [[ "${VERIFY_IMAGES}" == "1" ]]; then
  VERIFY_IMAGE_ARGS+=(--verify-images)
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

python "${PROJECT_ROOT}/scripts/build_welding_online_index.py" \
  --data-root "${DATA_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --top-level-dirs RL teleoperation VLA \
  --camera-dirs "${CAMERAS[@]}" \
  --view-bboxes "${VIEW_BBOXES[@]}" \
  --video-size 320,320 \
  --train-start-frame-interval "${TRAIN_START_FRAME_INTERVAL}" \
  --val-start-frame-interval "${VAL_START_FRAME_INTERVAL}" \
  --manual-arc-buffer-us 17000000 \
  --val-session-count 15 \
  "${VERIFY_IMAGE_ARGS[@]}"
