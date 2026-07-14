#!/usr/bin/env python3
"""
使用纯假数据验证 Ctrl-World 训练 forward / backward 是否可跑。
不依赖真实数据集、真实环境，也不加载 ckpt。
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch

from config import wm_args
from models.ctrl_world import CrtlWorld


def make_fake_batch(B, num_history, num_frames, num_cams, latent_h, latent_w, action_dim):
    """
    Ctrl-World 训练时真正的输入是 latent，而不是像素。
    latent 形状: [B, num_history+num_frames, 4, latent_h*num_cams, latent_w]
    - 4 是 SVD-VAE 的 latent channel 数
    - latent_h*num_cams 是多个相机在高度方向堆叠后的高
    """
    total_frames = num_history + num_frames
    return {
        "latent": torch.randn(B, total_frames, 4, latent_h * num_cams, latent_w),
        "text": ["pick up the black bowl and place it on the plate"] * B,
        "action": torch.randn(B, total_frames, action_dim),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--svd-model-path", type=str, default=None,
                        help="覆盖 config.py 里的 svd_model_path")
    parser.add_argument("--clip-model-path", type=str, default=None,
                        help="覆盖 config.py 里的 clip_model_path")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-cams", type=int, default=2)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num-history", type=int, default=6)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    cfg = wm_args()
    if args.svd_model_path:
        cfg.svd_model_path = args.svd_model_path
    if args.clip_model_path:
        cfg.clip_model_path = args.clip_model_path
    cfg.num_cams = args.num_cams
    cfg.height = args.height
    cfg.width = args.width
    cfg.num_history = args.num_history
    cfg.num_frames = args.num_frames
    cfg.action_dim = args.action_dim

    print("Loading CrtlWorld (this may take a while)...")
    model = CrtlWorld(cfg).to(args.device)
    model.train()

    latent_h = args.height // 8
    latent_w = args.width // 8
    batch = make_fake_batch(
        args.batch_size, args.num_history, args.num_frames,
        args.num_cams, latent_h, latent_w, args.action_dim
    )

    print("Forward...")
    loss, _ = model(batch)
    print(f"loss = {loss.item():.4f}")

    print("Backward...")
    loss.backward()
    print("Backward OK. Training smoke test passed.")


if __name__ == "__main__":
    main()
