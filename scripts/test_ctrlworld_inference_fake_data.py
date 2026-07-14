#!/usr/bin/env python3
"""
使用纯假数据验证 Ctrl-World 推理 pipeline 是否可跑。
输入是 latent / action / text embedding，输出可以是 latent、np 或 pil。
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch

from config import wm_args
from models.ctrl_world import CrtlWorld
from models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--svd-model-path", type=str, default=None)
    parser.add_argument("--clip-model-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-cams", type=int, default=2)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num-history", type=int, default=6)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--num-inference-steps", type=int, default=4,
                        help="推理去噪步数，测试时设小一点即可")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-type", type=str, default="latent",
                        choices=["np", "pil", "latent"])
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
    cfg.num_inference_steps = args.num_inference_steps

    print("Loading CrtlWorld...")
    model = CrtlWorld(cfg).to(args.device).to(torch.bfloat16)
    model.eval()

    latent_h = args.height // 8
    latent_w = args.width // 8
    B = args.batch_size

    # 当前帧 latent: [B, 4, latent_h*num_cams, latent_w]
    image_cond = torch.randn(B, 4, latent_h * args.num_cams, latent_w,
                             device=args.device, dtype=torch.bfloat16)

    # 历史 latent: [B, num_history, 4, latent_h*num_cams, latent_w]
    history = torch.randn(B, args.num_history, 4, latent_h * args.num_cams, latent_w,
                          device=args.device, dtype=torch.bfloat16)

    # 动作条件: [B, num_history+num_frames, action_dim]
    action_cond = torch.randn(B, args.num_history + args.num_frames, args.action_dim,
                              device=args.device, dtype=torch.bfloat16)

    texts = ["pick up the black bowl and place it on the plate"] * B

    print("Encoding action + text...")
    with torch.no_grad():
        text_token = model.action_encoder(
            action_cond, texts, model.tokenizer, model.text_encoder
        )

        print("Running CtrlWorldDiffusionPipeline...")
        pipeline = model.pipeline
        out, latents = CtrlWorldDiffusionPipeline.__call__(
            pipeline,
            image=image_cond,
            text=text_token,
            width=args.width,
            height=int(args.height * args.num_cams),
            num_frames=args.num_frames,
            history=history,
            num_inference_steps=args.num_inference_steps,
            decode_chunk_size=args.num_frames,
            max_guidance_scale=cfg.guidance_scale,
            fps=cfg.fps,
            motion_bucket_id=cfg.motion_bucket_id,
            output_type=args.output_type,
            return_dict=False,
            frame_level_cond=True,
        )

    print(f"Returned latents shape: {latents.shape}")
    # latents: [B, num_frames, 4, latent_h*num_cams, latent_w]

    if args.output_type == "np":
        print(f"Output: {len(out)} videos, first video length = {len(out[0])}")
    elif args.output_type == "pil":
        print(f"Output: {len(out)} videos, first frame size = {out[0][0].size}")
    else:
        print(f"Output latent tensor shape: {out.shape}")

    print("Inference smoke test passed.")


if __name__ == "__main__":
    main()
