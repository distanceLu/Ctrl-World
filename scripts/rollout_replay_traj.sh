#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-/cpfs01/lcx_workspace/envs/lcx-ctrl-world}"
CKPT_PATH="${CKPT_PATH:-/cpfs01/lcx_workspace/Ctrl-World/model_ckpt/libero2/checkpoint-140000.pt}"
SVD_MODEL_PATH="${SVD_MODEL_PATH:-/cpfs01/lcx_workspace/models/stabilityai/stable-video-diffusion-img2vid}"
CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-/cpfs01/lcx_workspace/models/openai/clip-vit-base-patch32}"
DATASET_ROOT_PATH="${DATASET_ROOT_PATH:-/cpfs01/lcx_workspace/Ctrl-World/dataset_example}"
DATASET_META_INFO_PATH="${DATASET_META_INFO_PATH:-/cpfs01/lcx_workspace/Ctrl-World/dataset_meta_info}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
DATASET_NAMES="${DATASET_NAMES:-libero_spatial2}"
DATASET_CFGS="${DATASET_CFGS:-libero_spatial2}"
VAL_IDS="${VAL_IDS:-45,95,145}"
VAL_START_IDXS="${VAL_START_IDXS:-10,20,30}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

cd "${PROJECT_ROOT}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" python scripts/rollout_replay_traj.py \
  --ckpt_path "${CKPT_PATH}" \
  --svd_model_path "${SVD_MODEL_PATH}" \
  --clip_model_path "${CLIP_MODEL_PATH}" \
  --dataset_root_path "${DATASET_ROOT_PATH}" \
  --dataset_names "${DATASET_NAMES}" \
  --dataset_meta_info_path "${DATASET_META_INFO_PATH}" \
  --dataset_cfgs "${DATASET_CFGS}" \
  --val_ids "${VAL_IDS}" \
  --val_start_idxs "${VAL_START_IDXS}"
