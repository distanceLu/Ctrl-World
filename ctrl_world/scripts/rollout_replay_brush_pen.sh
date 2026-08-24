#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

CONDA_ENV="${CONDA_ENV:-/mnt/data/lcx/envs/lcx-ctrl-world}"
CKPT_PATH="${CKPT_PATH:-/mnt/data/lcx/Ctrl-World/model_ckpt/brush_pen/2026-07-24T19-52-22_brush_pen/checkpoint-20000.pt}"
SVD_MODEL_PATH="${SVD_MODEL_PATH:-/mnt/data/lcx/models/stabilityai/stable-video-diffusion-img2vid}"
CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-/mnt/data/lcx/models/openai/clip-vit-base-patch32}"
DATASET_ROOT_PATH="${DATASET_ROOT_PATH:-/mnt/data/lcx/data/brush/cut-copybook/ctrlworld_dataset}"
DATASET_META_INFO_PATH="${DATASET_META_INFO_PATH:-/mnt/data/lcx/data/brush/cut-copybook/ctrlworld_meta}"
SAVE_DIR="${SAVE_DIR:-/mnt/data/lcx/Ctrl-World/synthetic_traj/cut-copybook}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
DATASET_NAMES="${DATASET_NAMES:-brush_pen}"
DATASET_CFGS="${DATASET_CFGS:-brush_pen}"
# Validation episodes selected from the 15 cut-copybook sessions with split seed 2026.
VAL_IDS="${VAL_IDS:-0,2,9,11}"
VAL_START_IDXS="${VAL_START_IDXS:-100,100,100,100}"

NUM_CAMS="${NUM_CAMS:-2}"
HEIGHT="${HEIGHT:-192}"
WIDTH="${WIDTH:-320}"
FPS="${FPS:-20}"
NUM_HISTORY="${NUM_HISTORY:-6}"
NUM_FRAMES="${NUM_FRAMES:-5}"
ACTION_DIM="${ACTION_DIM:-7}"
SKIP_STEP="${SKIP_STEP:-1}"
PRED_STEP="${PRED_STEP:-5}"
INTERACT_NUM="${INTERACT_NUM:-35}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" python -m ctrl_world.scripts.rollout_replay_traj \
  --ckpt_path "${CKPT_PATH}" \
  --svd_model_path "${SVD_MODEL_PATH}" \
  --clip_model_path "${CLIP_MODEL_PATH}" \
  --dataset_root_path "${DATASET_ROOT_PATH}" \
  --dataset_meta_info_path "${DATASET_META_INFO_PATH}" \
  --dataset_names "${DATASET_NAMES}" \
  --dataset_cfgs "${DATASET_CFGS}" \
  --val_ids "${VAL_IDS}" \
  --val_start_idxs "${VAL_START_IDXS}" \
  --num_cams "${NUM_CAMS}" \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  --fps "${FPS}" \
  --num_history "${NUM_HISTORY}" \
  --num_frames "${NUM_FRAMES}" \
  --action_dim "${ACTION_DIM}" \
  --skip_step "${SKIP_STEP}" \
  --pred_step "${PRED_STEP}" \
  --interact_num "${INTERACT_NUM}" \
  --num_inference_steps "${NUM_INFERENCE_STEPS}" \
  --save_dir "${SAVE_DIR}"
