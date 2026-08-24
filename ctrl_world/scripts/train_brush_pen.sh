#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ENV="${CONDA_ENV:-/mnt/data/lcx/envs/lcx-ctrl-world}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/data/lcx/data/brush/cut-copybook/ctrlworld_dataset}"
META_ROOT="${META_ROOT:-/mnt/data/lcx/data/brush/cut-copybook/ctrlworld_meta}"
DATASET_NAME="${DATASET_NAME:-brush_pen}"

SVD_MODEL_PATH="${SVD_MODEL_PATH:-/mnt/data/lcx/models/stabilityai/stable-video-diffusion-img2vid}"
CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-/mnt/data/lcx/models/openai/clip-vit-base-patch32}"
# Fine-tune from the previous brush-pen checkpoint by default. Set
# CKPT_PATH=none to train from scratch.
CKPT_PATH="${CKPT_PATH:-/mnt/data/lcx/Ctrl-World/model_ckpt/brush_pen/2026-07-23T14-14-46_brush_pen/checkpoint-20000.pt}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NUM_CAMS="${NUM_CAMS:-2}" # camera_pool, then camera_paper_aruco
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-200000}"
VALIDATION_STEPS="${VALIDATION_STEPS:-200}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-10000}"
FPS="${FPS:-20}"
TAG="${TAG:-brush_pen}"
EXP_NAME="${EXP_NAME:-$(date +"%Y-%m-%dT%H-%M-%S")_${TAG}}"
LOG_BACKEND="${LOG_BACKEND:-tensorboard}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29521}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

IFS=',' read -ra CUDA_DEVICE_LIST <<< "${CUDA_VISIBLE_DEVICES}"
NUM_PROCESSES="${#CUDA_DEVICE_LIST[@]}"
ACCELERATE_GPU_ARGS=()
if (( NUM_PROCESSES > 1 )); then
  ACCELERATE_GPU_ARGS+=(--multi_gpu)
fi

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" accelerate launch \
  "${ACCELERATE_GPU_ARGS[@]}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  --num_processes "${NUM_PROCESSES}" \
  --mixed_precision "${MIXED_PRECISION}" \
  --module ctrl_world.scripts.train_wm \
  --dataset_type latent \
  --dataset_root_path "${DATASET_ROOT}" \
  --dataset_meta_info_path "${META_ROOT}" \
  --dataset_names "${DATASET_NAME}" \
  --dataset_cfgs "${DATASET_NAME}" \
  --svd_model_path "${SVD_MODEL_PATH}" \
  --clip_model_path "${CLIP_MODEL_PATH}" \
  --ckpt_path "${CKPT_PATH}" \
  --num_cams "${NUM_CAMS}" \
  --num_history 6 \
  --num_frames 5 \
  --action_dim 7 \
  --down_sample 1 \
  --height 192 \
  --width 320 \
  --fps "${FPS}" \
  --train_batch_size "${TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --num_workers "${NUM_WORKERS}" \
  --max_train_steps "${MAX_TRAIN_STEPS}" \
  --validation_steps "${VALIDATION_STEPS}" \
  --checkpointing_steps "${CHECKPOINTING_STEPS}" \
  --tag "${TAG}" \
  --exp_name "${EXP_NAME}" \
  --log_backend "${LOG_BACKEND}"
