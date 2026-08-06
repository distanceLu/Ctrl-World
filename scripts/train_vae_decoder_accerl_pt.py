#!/usr/bin/env python3
import sys
from pathlib import Path
from runpy import run_module
'''
MPLCONFIGDIR=/tmp/ctrlworld-matplotlib \
  CUDA_VISIBLE_DEVICES=2,3 \
  accelerate launch \
    --num_processes 2 \
    --main_process_port 29519 \
    scripts/train_vae_decoder_accerl_pt.py \
    --dataset_dir /mnt/data/lcx3/AcceRL/tests_dsj/dataset_episode \
    --vae_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model \
    --output_dir /mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/deterministic_full \
    --decoder_checkpoint /mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/deterministic_full/best_decoder.pt \
    --height 192 \
    --width 320 \
    --num_cams 2 \
    --clip_length 5 \
    --frame_stride 1 \
    --clip_stride 5 \
    --val_ratio 0.1 \
    --split_seed 7 \
    --train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_workers 2 \
    --mixed_precision bf16 \
    --latent_mode mode \
    --train_scope full \
    --learning_rate 1e-5 \
    --head_learning_rate 5e-5 \
    --weight_decay 1e-4 \
    --max_train_steps 15000 \
    --warmup_steps 500 \
    --validation_steps 500 \
    --validation_batches 20 \
    --checkpointing_steps 2500 \
    --l1_weight 1.0 \
    --ssim_weight 0.5 \
    --lpips_weight 0.05 \
    --temporal_weight 0.1
'''

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run_module("ctrl_world.scripts.train_vae_decoder_accerl_pt", run_name="__main__")
