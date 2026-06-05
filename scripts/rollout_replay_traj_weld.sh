#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-/cpfs01/lcx_workspace/envs/lcx-ctrl-world}"
CKPT_PATH="${CKPT_PATH:-/cpfs01/lcx_workspace/Ctrl-World/model_ckpt/welding_online/2026-05-25T11-37-26_welding_online_320hw/checkpoint-100000.pt}"
SVD_MODEL_PATH="${SVD_MODEL_PATH:-/cpfs01/lcx_workspace/models/stabilityai/stable-video-diffusion-img2vid}"
CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-/cpfs01/lcx_workspace/models/openai/clip-vit-base-patch32}"
ROLLOUT_INDEX_JSONL="${ROLLOUT_INDEX_JSONL:-/cpfs01/lcx_workspace/data/ctrl_world/welding_rollout_index_320hw/rollout_index_val.jsonl}"
DATA_STAT_PATH="${DATA_STAT_PATH:-/cpfs01/lcx_workspace/data/ctrl_world/welding_index_320hw/stat.json}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
DATASET_TYPE="${DATASET_TYPE:-welding_online_rollout}"
DATASET_NAMES="${DATASET_NAMES:-welding_online}"
DATASET_CFGS="${DATASET_CFGS:-welding_online}"
NUM_CAMS="${NUM_CAMS:-2}"
IMG_HEIGHT="${IMG_HEIGHT:-320}"
IMG_WIDTH="${IMG_WIDTH:-320}"
VAL_IDS="${VAL_IDS:-3,6,10,12,14}"
VAL_START_IDXS="${VAL_START_IDXS:-0,10,20,30,40}"
INTERACT_NUM="${INTERACT_NUM:-12}"
PRED_STEP="${PRED_STEP:-5}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

cd "${PROJECT_ROOT}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" python scripts/rollout_replay_traj.py \
  --dataset_type "${DATASET_TYPE}" \
  --ckpt_path "${CKPT_PATH}" \
  --svd_model_path "${SVD_MODEL_PATH}" \
  --clip_model_path "${CLIP_MODEL_PATH}" \
  --rollout_index_jsonl "${ROLLOUT_INDEX_JSONL}" \
  --data_stat_path "${DATA_STAT_PATH}" \
  --dataset_names "${DATASET_NAMES}" \
  --dataset_cfgs "${DATASET_CFGS}" \
  --num_cams "${NUM_CAMS}" \
  --height "${IMG_HEIGHT}" \
  --width "${IMG_WIDTH}" \
  --interact_num "${INTERACT_NUM}" \
  --pred_step "${PRED_STEP}" \
  --label_video_rows 1 \
  --val_ids "${VAL_IDS}" \
  --val_start_idxs "${VAL_START_IDXS}"
