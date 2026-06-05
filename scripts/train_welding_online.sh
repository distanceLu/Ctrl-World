#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="/cpfs01/lcx_workspace/envs/lcx-ctrl-world"
INDEX_ROOT="/cpfs01/lcx_workspace/data/ctrl_world/welding_index_320hw"

TRAIN_INDEX="${TRAIN_INDEX:-${INDEX_ROOT}/online_index_train.jsonl}"
VAL_INDEX="${VAL_INDEX:-${INDEX_ROOT}/online_index_val.jsonl}"
DATA_STAT_PATH="${DATA_STAT_PATH:-${INDEX_ROOT}/stat.json}"
SVD_MODEL_PATH="${SVD_MODEL_PATH:-/cpfs01/lcx_workspace/models/stabilityai/stable-video-diffusion-img2vid}"
CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-/cpfs01/lcx_workspace/models/openai/clip-vit-base-patch32}"

TAG="${TAG:-welding_online}"
EXP_NAME="${EXP_NAME:-$(date +"%Y-%m-%dT%H-%M-%S")_${TAG}_320hw}"
NUM_CAMS="${NUM_CAMS:-2}"
IMG_HEIGHT="${IMG_HEIGHT:-320}"
IMG_WIDTH="${IMG_WIDTH:-320}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
VALIDATION_STEPS="${VALIDATION_STEPS:-400}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-20000}"
VALIDATION_LOSS_BATCHES="${VALIDATION_LOSS_BATCHES:-64}"
EVAL_METRICS="${EVAL_METRICS:-ssim,lpips,psnr,fid}"
FID_MAX_FRAMES="${FID_MAX_FRAMES:-256}"
VAE_ENCODE_BATCH_SIZE="${VAE_ENCODE_BATCH_SIZE:-16}"
MAX_BAD_SAMPLE_RETRIES="${MAX_BAD_SAMPLE_RETRIES:-16}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29511}"
LOG_BACKEND="${LOG_BACKEND:-tensorboard}"
CKPT_PATH="${CKPT_PATH:-/cpfs01/lcx_workspace/Ctrl-World/model_ckpt/welding_online/2026-05-20T17-04-22_welding_online_320hw/checkpoint-60000.pt}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
IFS=',' read -ra CUDA_DEVICE_LIST <<< "${CUDA_VISIBLE_DEVICES}"
NUM_PROCESSES="${#CUDA_DEVICE_LIST[@]}"

ACCELERATE_GPU_ARGS=()
if (( NUM_PROCESSES > 1 )); then
  ACCELERATE_GPU_ARGS+=(--multi_gpu)
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

cd "${PROJECT_ROOT}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" accelerate launch \
  "${ACCELERATE_GPU_ARGS[@]}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  --num_processes "${NUM_PROCESSES}" \
  --mixed_precision "${MIXED_PRECISION}" \
  scripts/train_wm.py \
  --dataset_type welding_online \
  --ckpt_path "${CKPT_PATH}" \
  --svd_model_path "${SVD_MODEL_PATH}" \
  --clip_model_path "${CLIP_MODEL_PATH}" \
  --train_index_jsonl "${TRAIN_INDEX}" \
  --val_index_jsonl "${VAL_INDEX}" \
  --data_stat_path "${DATA_STAT_PATH}" \
  --dataset_names welding_online \
  --dataset_cfgs welding_online \
  --num_cams "${NUM_CAMS}" \
  --height "${IMG_HEIGHT}" \
  --width "${IMG_WIDTH}" \
  --train_batch_size "${TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --num_workers "${NUM_WORKERS}" \
  --max_train_steps "${MAX_TRAIN_STEPS}" \
  --validation_steps "${VALIDATION_STEPS}" \
  --checkpointing_steps "${CHECKPOINTING_STEPS}" \
  --validation_loss_batches "${VALIDATION_LOSS_BATCHES}" \
  --eval_metrics "${EVAL_METRICS}" \
  --fid_max_frames "${FID_MAX_FRAMES}" \
  --save_best_val_checkpoint \
  --label_video_rows 1 \
  --vae_encode_batch_size "${VAE_ENCODE_BATCH_SIZE}" \
  --max_bad_sample_retries "${MAX_BAD_SAMPLE_RETRIES}" \
  --tag "${TAG}" \
  --exp_name "${EXP_NAME}" \
  --log_backend "${LOG_BACKEND}"
