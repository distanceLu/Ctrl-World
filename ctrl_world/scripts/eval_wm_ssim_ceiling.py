#!/usr/bin/env python3
"""Evaluate Ctrl-World VAE reconstruction ceiling and per-horizon SSIM.

Reports:
  1) VAE encode->decode SSIM/PSNR/LPIPS on GT pixels (codec reference)
  2) Chunk generation metrics over future frames (current train_wm protocol)
  3) Per-horizon metrics, with agentview-only and all-cams averages
  4) Optional teacher-forced single-step (num_frames=1) metrics

Uses the same TorchMetrics FP32 SSIM implementation as train_wm.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import einops
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

# Allow `python scripts/eval_wm_ssim_ceiling.py` from ctrl_world/
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ctrl_world.config import wm_args
from ctrl_world.models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline
from ctrl_world.scripts.train_wm_accerl_pt import (
    AcceRLCtrlWorld,
    AcceRLWindowDataset,
    _decode_latents,
    _load_checkpoint_flexible,
    _load_metadata_entries,
    _load_norm_stats,
    _none_if_requested,
    _episode_key,
    _split_by_episode,
)


def batch_ssim(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Training-identical TorchMetrics SSIM in forced FP32; returns [N]."""
    from torchmetrics.functional.image import structural_similarity_index_measure

    # train_wm validation is nested inside Accelerator.autocast(). Disable it
    # here too so the local-moment convolutions are always evaluated in FP32.
    with torch.autocast(device_type=predictions.device.type, enabled=False):
        return structural_similarity_index_measure(
            predictions.float(),
            targets.float(),
            data_range=1.0,
            reduction="none",
        )


def _to_01(x: torch.Tensor) -> torch.Tensor:
    return (x / 2.0 + 0.5).clamp(0.0, 1.0)


@torch.no_grad()
def _decode_latents_imagewise(
    pipeline: Any,
    latents: torch.Tensor,
    decode_chunk_size: int,
) -> torch.Tensor:
    """Decode [N,T,C,H,W] with each frame as an independent one-frame video."""
    sequence_count, frame_num = latents.shape[:2]
    flat = latents.flatten(0, 1)
    decoded = []
    for i in range(0, flat.shape[0], max(1, int(decode_chunk_size))):
        chunk = flat[i : i + max(1, int(decode_chunk_size))]
        chunk = chunk / pipeline.vae.config.scaling_factor
        decoded.append(pipeline.vae.decode(chunk, num_frames=1).sample)
    decoded_flat = torch.cat(decoded, dim=0)
    return decoded_flat.reshape(
        sequence_count,
        frame_num,
        *decoded_flat.shape[1:],
    )


class MetricAccumulator:
    def __init__(self) -> None:
        self.sums: Dict[str, float] = defaultdict(float)
        self.counts: Dict[str, int] = defaultdict(int)

    def update(self, key: str, value: float, count: int = 1) -> None:
        self.sums[key] += float(value) * count
        self.counts[key] += count

    def mean(self, key: str) -> Optional[float]:
        if self.counts[key] == 0:
            return None
        return self.sums[key] / self.counts[key]

    def as_dict(self) -> Dict[str, float]:
        return {k: self.sums[k] / self.counts[k] for k in sorted(self.sums) if self.counts[k] > 0}


def _vae_eval_indices(
    dataset: AcceRLWindowDataset,
    args: Any,
    max_batches: int,
) -> List[int]:
    num_items = min(len(dataset), max_batches * int(args.eval_batch_size))
    if num_items <= 0:
        return []
    strategy = str(getattr(args, "vae_sample_strategy", "uniform"))
    if strategy == "sequential":
        return list(range(num_items))
    if strategy == "uniform":
        return np.linspace(0, len(dataset) - 1, num=num_items, dtype=np.int64).tolist()
    raise ValueError(f"Unknown VAE sample strategy: {strategy}")


def image_metrics(
    pred_01: torch.Tensor,
    gt_01: torch.Tensor,
    lpips_model: Optional[torch.nn.Module] = None,
) -> Dict[str, float]:
    """pred/gt: [N, 3, H, W] in [0, 1]."""
    mse = F.mse_loss(pred_01, gt_01, reduction="none").flatten(1).mean(dim=1)
    psnr = (-10.0 * torch.log10(mse.clamp_min(1e-12))).mean()
    ssim = batch_ssim(pred_01, gt_01).mean()
    out = {
        "mse": float(mse.mean().item()),
        "psnr": float(psnr.item()),
        "ssim": float(ssim.item()),
    }
    if lpips_model is not None:
        with torch.no_grad():
            lp = lpips_model(pred_01 * 2.0 - 1.0, gt_01 * 2.0 - 1.0).mean()
        out["lpips"] = float(lp.item())
    return out


def _maybe_lpips(device: torch.device, enable: bool):
    if not enable:
        return None
    try:
        import lpips

        model = lpips.LPIPS(net="alex").to(device)
        model.eval()
        return model
    except Exception as exc:
        print(f"[warn] LPIPS unavailable, skip: {exc}")
        return None


def build_args(cli: argparse.Namespace) -> Any:
    args = wm_args()
    defaults = dict(
        dataset_type="accerl_pt",
        shuffle=False,
        num_cams=2,
        height=192,
        width=320,
        num_history=6,
        num_frames=5,
        down_sample=1,
        train_batch_size=2,
        skip_choices=(1,),
        skip_his_multiplier=1,
        skip_his_zero_prob=0.0,
        condition_mode="action",
        normalize_condition="bounds",
        action_dim=7,
        episode_cache_size=2,
        max_samples=None,
    )
    for k, v in defaults.items():
        setattr(args, k, v)

    for key, value in vars(cli).items():
        if value is not None:
            setattr(args, key, value)

    args.svd_model_path = _none_if_requested(args.svd_model_path)
    args.clip_model_path = _none_if_requested(args.clip_model_path)
    args.ckpt_path = _none_if_requested(args.ckpt_path)
    if args.svd_model_path is None:
        raise ValueError("--svd_model_path is required")
    if args.clip_model_path is None:
        raise ValueError("--clip_model_path is required")
    if args.ckpt_path is None:
        raise ValueError("--ckpt_path is required")

    if args.condition_mode == "action":
        args.action_dim = 7
    elif args.condition_mode == "proprio":
        args.action_dim = 8
    else:
        args.action_dim = 15

    if isinstance(args.skip_choices, str):
        args.skip_choices = tuple(int(x) for x in args.skip_choices.split(",") if x.strip())
    else:
        args.skip_choices = tuple(int(x) for x in args.skip_choices)
    if not args.skip_choices:
        raise ValueError("--skip_choices must contain at least one positive integer")
    return args


def make_val_dataset(args: Any) -> AcceRLWindowDataset:
    dataset_dir = Path(args.accerl_dataset_dir)
    entries = _load_metadata_entries(dataset_dir)
    train_entries, val_entries = _split_by_episode(entries, args.val_ratio, args.split_seed)
    if not val_entries:
        raise ValueError("No validation episodes after split.")

    if args.normalize_condition == "bounds":
        if not args.stat_output_path or not Path(args.stat_output_path).exists():
            # Compute from train split on the fly.
            stats_ds = AcceRLWindowDataset(args, mode="train", entries=train_entries)
            if args.stat_output_path:
                stats_ds.save_norm_stats(args.stat_output_path)
            norm_stats = stats_ds.norm_stats
            del stats_ds
        else:
            norm_stats = _load_norm_stats(args.stat_output_path, args.condition_mode)
    else:
        norm_stats = None

    return AcceRLWindowDataset(
        args,
        mode="val",
        entries=val_entries,
        norm_stats=norm_stats,
    )


@torch.no_grad()
def eval_vae_ceiling(
    model: AcceRLCtrlWorld,
    dataset: AcceRLWindowDataset,
    args: Any,
    device: torch.device,
    lpips_model,
    max_batches: int,
) -> Dict[str, float]:
    """Encode/decode GT pixels and measure image metrics."""
    eval_indices = _vae_eval_indices(dataset, args, max_batches)
    eval_dataset = torch.utils.data.Subset(dataset, eval_indices)
    loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    acc = MetricAccumulator()
    num_cams = int(args.num_cams)
    pbar = tqdm(loader, total=len(loader), desc="VAE ceiling")
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        pixels = batch["pixel"].to(device)  # [B, F, M, C, H, W]
        bsz, n_frames, n_cams = pixels.shape[:3]
        assert n_cams == num_cams

        latents = model.encode_pixels_to_latents(pixels)  # [B, F, C, M*H, W]
        latents_views = einops.rearrange(latents, "b f c (m h) w -> (b m) f c h w", m=num_cams)
        recon = _decode_latents(model.pipeline, latents_views, args.decode_chunk_size)
        recon_imagewise = _decode_latents_imagewise(
            model.pipeline,
            latents_views,
            args.decode_chunk_size,
        )
        recon_01 = _to_01(recon)  # [B*M, F, C, H, W]
        recon_imagewise_01 = _to_01(recon_imagewise)
        gt_01 = _to_01(
            einops.rearrange(pixels, "b f m c h w -> (b m) f c h w")
        )

        # all cams / all frames
        flat_pred = recon_01.flatten(0, 1)
        flat_gt = gt_01.flatten(0, 1)
        m = image_metrics(flat_pred, flat_gt, lpips_model)
        for k, v in m.items():
            acc.update(f"vae/{k}", v, count=flat_pred.shape[0])

        # agentview only (cam 0)
        agent_pred = recon_01.reshape(bsz, num_cams, n_frames, *recon_01.shape[2:])[:, 0].flatten(0, 1)
        agent_gt = gt_01.reshape(bsz, num_cams, n_frames, *gt_01.shape[2:])[:, 0].flatten(0, 1)
        m_agent = image_metrics(agent_pred, agent_gt, lpips_model)
        for k, v in m_agent.items():
            acc.update(f"vae_agentview/{k}", v, count=agent_pred.shape[0])

        # Literal single-image encode/decode: no temporal neighbors are visible
        # to the temporal decoder because every frame uses num_frames=1.
        imagewise_pred = recon_imagewise_01.flatten(0, 1)
        imagewise_metrics = image_metrics(imagewise_pred, flat_gt, lpips_model)
        for k, v in imagewise_metrics.items():
            acc.update(f"vae_image/{k}", v, count=imagewise_pred.shape[0])
        imagewise_agent = recon_imagewise_01.reshape(
            bsz,
            num_cams,
            n_frames,
            *recon_imagewise_01.shape[2:],
        )[:, 0].flatten(0, 1)
        imagewise_agent_metrics = image_metrics(imagewise_agent, agent_gt, lpips_model)
        for k, v in imagewise_agent_metrics.items():
            acc.update(
                f"vae_image_agentview/{k}",
                v,
                count=imagewise_agent.shape[0],
            )

        # Match the training-validation target layout exactly:
        # index num_history is current, followed by true h1 ... h4.
        recon_bm = recon_01.reshape(bsz, num_cams, n_frames, *recon_01.shape[2:])
        gt_bm = gt_01.reshape(bsz, num_cams, n_frames, *gt_01.shape[2:])
        target_start = int(args.num_history)
        target_stop = target_start + int(args.num_frames)
        target_pred = recon_bm[:, :, target_start:target_stop]
        target_gt = gt_bm[:, :, target_start:target_stop]
        if target_pred.shape[2] != int(args.num_frames):
            raise ValueError(
                f"Expected {args.num_frames} target frames, got {target_pred.shape[2]}"
            )

        target_metrics = image_metrics(
            target_pred.flatten(0, 2), target_gt.flatten(0, 2), lpips_model
        )
        for k, v in target_metrics.items():
            acc.update(
                f"vae_target/{k}",
                v,
                count=target_pred.shape[0] * target_pred.shape[1] * target_pred.shape[2],
            )

        for local_idx in range(target_pred.shape[2]):
            horizon = "current" if local_idx == 0 else f"h{local_idx}"
            horizon_pred = target_pred[:, :, local_idx].flatten(0, 1)
            horizon_gt = target_gt[:, :, local_idx].flatten(0, 1)
            horizon_metrics = image_metrics(horizon_pred, horizon_gt, lpips_model)
            for k, v in horizon_metrics.items():
                acc.update(f"vae_{horizon}/{k}", v, count=horizon_pred.shape[0])

            agent_horizon_metrics = image_metrics(
                target_pred[:, 0, local_idx], target_gt[:, 0, local_idx], lpips_model
            )
            for k, v in agent_horizon_metrics.items():
                acc.update(
                    f"vae_{horizon}_agentview/{k}",
                    v,
                    count=target_pred.shape[0],
                )

        pbar.update(1)
        pbar.set_postfix({"ssim": f"{m['ssim']:.4f}", "agent": f"{m_agent['ssim']:.4f}"})
    pbar.close()
    return acc.as_dict()


@torch.no_grad()
def generate_chunk(
    model: AcceRLCtrlWorld,
    pixels: torch.Tensor,
    actions: torch.Tensor,
    texts: List[str],
    args: Any,
    num_frames: int,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a prediction chunk.

    Window layout (matches AcceRLWindowDataset):
      [history..., current=frame_now, future1, ..., future_{num_frames-1}]
    So pred[:, 0] is current-frame reconstruction; pred[:, 1:] are true futures.

    Returns:
      gt_dec:   [B*M, num_frames, C, H, W] decoded GT latents in [-1, 1]
      pred_dec: [B*M, num_frames, C, H, W] decoded predictions in [-1, 1]
      raw_gt:   [B*M, num_frames, C, H, W] raw pixel GT in [-1, 1]
    """
    num_cams = int(args.num_cams)
    need_t = int(args.num_history + num_frames)
    if actions.shape[1] < need_t:
        raise ValueError(f"Action length {actions.shape[1]} < required {need_t}")
    actions = actions[:, :need_t]

    # Raw pixels for Diamond-style comparison against real images.
    raw_future = pixels[:, args.num_history : args.num_history + num_frames]  # [B,F,M,C,H,W]
    raw_gt = einops.rearrange(raw_future, "b f m c h w -> (b m) f c h w")

    video_gt = model.encode_pixels_to_latents(pixels)
    his_latent_gt = video_gt[:, : args.num_history]
    future_latent_gt = video_gt[:, args.num_history : args.num_history + num_frames]
    current_latent = future_latent_gt[:, 0]

    action_latent = model.action_encoder(
        actions,
        texts,
        model.tokenizer,
        model.text_encoder,
        args.frame_level_cond,
    )
    _, pred_latents = CtrlWorldDiffusionPipeline.__call__(
        model.pipeline,
        image=current_latent,
        text=action_latent,
        width=args.width,
        height=int(num_cams * args.height),
        num_frames=num_frames,
        history=his_latent_gt,
        num_inference_steps=args.num_inference_steps,
        decode_chunk_size=args.decode_chunk_size,
        max_guidance_scale=args.guidance_scale,
        fps=args.fps,
        motion_bucket_id=args.motion_bucket_id,
        mask=None,
        output_type="latent",
        return_dict=False,
        frame_level_cond=args.frame_level_cond,
        his_cond_zero=args.his_cond_zero,
        generator=generator,
    )

    pred_views = einops.rearrange(pred_latents, "b f c (m h) w -> (b m) f c h w", m=num_cams)
    gt_views = einops.rearrange(future_latent_gt, "b f c (m h) w -> (b m) f c h w", m=num_cams)
    pred_dec = _decode_latents(model.pipeline, pred_views, args.decode_chunk_size)
    gt_dec = _decode_latents(model.pipeline, gt_views, args.decode_chunk_size)
    return gt_dec, pred_dec, raw_gt


def _accumulate_view_metrics(
    acc: MetricAccumulator,
    gt_dec: torch.Tensor,
    pred_dec: torch.Tensor,
    raw_gt: torch.Tensor,
    num_cams: int,
    prefix: str,
    lpips_model,
) -> None:
    """Accumulate metrics with explicit current vs future semantics.

    Frame index 0 = current-frame reconstruction.
    Frame index k>=1 = true +k step future (Diamond next-frame == k=1).
    """
    b_m, t = gt_dec.shape[:2]
    assert b_m % num_cams == 0
    bsz = b_m // num_cams
    gt_01 = _to_01(gt_dec)
    pred_01 = _to_01(pred_dec)
    raw_01 = _to_01(raw_gt)

    gt_bm = gt_01.reshape(bsz, num_cams, t, *gt_01.shape[2:])
    pred_bm = pred_01.reshape(bsz, num_cams, t, *pred_01.shape[2:])
    raw_bm = raw_01.reshape(bsz, num_cams, t, *raw_01.shape[2:])

    def _add(name: str, pred: torch.Tensor, gt: torch.Tensor) -> None:
        m = image_metrics(pred, gt, lpips_model)
        for k, v in m.items():
            acc.update(f"{name}/{k}", v, count=pred.shape[0])

    # Current-frame reconstruction (easy; not a dynamics metric).
    _add(f"{prefix}_current_vs_vae", pred_bm[:, :, 0].flatten(0, 1), gt_bm[:, :, 0].flatten(0, 1))
    _add(f"{prefix}_current_vs_raw", pred_bm[:, :, 0].flatten(0, 1), raw_bm[:, :, 0].flatten(0, 1))
    _add(f"{prefix}_current_agentview_vs_vae", pred_bm[:, 0, 0], gt_bm[:, 0, 0])
    _add(f"{prefix}_current_agentview_vs_raw", pred_bm[:, 0, 0], raw_bm[:, 0, 0])

    # True future frames only (exclude current).
    if t >= 2:
        fut_pred = pred_bm[:, :, 1:].flatten(0, 2)
        fut_vae = gt_bm[:, :, 1:].flatten(0, 2)
        fut_raw = raw_bm[:, :, 1:].flatten(0, 2)
        _add(f"{prefix}_future_vs_vae", fut_pred, fut_vae)
        _add(f"{prefix}_future_vs_raw", fut_pred, fut_raw)
        _add(
            f"{prefix}_future_agentview_vs_vae",
            pred_bm[:, 0, 1:].flatten(0, 1),
            gt_bm[:, 0, 1:].flatten(0, 1),
        )
        _add(
            f"{prefix}_future_agentview_vs_raw",
            pred_bm[:, 0, 1:].flatten(0, 1),
            raw_bm[:, 0, 1:].flatten(0, 1),
        )

    # Per true horizon: h1 = next frame, h2 = +2, ...
    for local_idx in range(t):
        if local_idx == 0:
            horizon_name = "current"
        else:
            horizon_name = f"h{local_idx}"  # true +local_idx step
        _add(
            f"{prefix}_{horizon_name}_vs_vae",
            pred_bm[:, :, local_idx].flatten(0, 1),
            gt_bm[:, :, local_idx].flatten(0, 1),
        )
        _add(
            f"{prefix}_{horizon_name}_vs_raw",
            pred_bm[:, :, local_idx].flatten(0, 1),
            raw_bm[:, :, local_idx].flatten(0, 1),
        )
        _add(
            f"{prefix}_{horizon_name}_agentview_vs_vae",
            pred_bm[:, 0, local_idx],
            gt_bm[:, 0, local_idx],
        )
        _add(
            f"{prefix}_{horizon_name}_agentview_vs_raw",
            pred_bm[:, 0, local_idx],
            raw_bm[:, 0, local_idx],
        )

    # Legacy-compatible overall (includes current), matching train_wm val protocol vs VAE-decoded GT.
    _add(f"{prefix}_all_vs_vae", pred_01.flatten(0, 1), gt_01.flatten(0, 1))
    _add(f"{prefix}_all_vs_raw", pred_01.flatten(0, 1), raw_01.flatten(0, 1))
    _add(f"{prefix}_all_agentview_vs_vae", pred_bm[:, 0].flatten(0, 1), gt_bm[:, 0].flatten(0, 1))
    _add(f"{prefix}_all_agentview_vs_raw", pred_bm[:, 0].flatten(0, 1), raw_bm[:, 0].flatten(0, 1))


@torch.no_grad()
def eval_generation(
    model: AcceRLCtrlWorld,
    dataset: AcceRLWindowDataset,
    args: Any,
    device: torch.device,
    lpips_model,
    max_batches: int,
    num_frames: int,
    prefix: str,
) -> Dict[str, float]:
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    acc = MetricAccumulator()
    total = min(max_batches, math.ceil(len(dataset) / args.eval_batch_size))
    pbar = tqdm(loader, total=total, desc=prefix)
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        pixels = batch["pixel"].to(device)
        actions = batch["action"].to(device)
        texts = list(batch["text"])
        gt_dec, pred_dec, raw_gt = generate_chunk(
            model, pixels, actions, texts, args, num_frames=num_frames
        )
        _accumulate_view_metrics(
            acc, gt_dec, pred_dec, raw_gt, int(args.num_cams), prefix, lpips_model
        )
        fut = acc.mean(f"{prefix}_future_vs_raw/ssim")
        nxt = acc.mean(f"{prefix}_h1_vs_raw/ssim")
        pbar.update(1)
        pbar.set_postfix(
            {
                "fut_raw": f"{fut:.4f}" if fut is not None else "n/a",
                "h1_raw": f"{nxt:.4f}" if nxt is not None else "n/a",
            }
        )
    pbar.close()
    return acc.as_dict()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accerl_dataset_dir", type=str, required=True)
    p.add_argument("--svd_model_path", type=str, required=True)
    p.add_argument("--clip_model_path", type=str, required=True)
    p.add_argument("--ckpt_path", type=str, required=True)
    p.add_argument("--stat_output_path", type=str, default=None)
    p.add_argument("--condition_mode", type=str, choices=["action", "proprio", "action_proprio"], default="action")
    p.add_argument("--normalize_condition", type=str, choices=["bounds", "none"], default="bounds")
    p.add_argument("--skip_choices", type=str, default="1")
    p.add_argument("--skip_his_multiplier", type=int, default=1)
    p.add_argument("--skip_his_zero_prob", type=float, default=0.0)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=7)
    p.add_argument("--num_cams", type=int, default=2)
    p.add_argument("--height", type=int, default=192)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--num_history", type=int, default=6)
    p.add_argument("--num_frames", type=int, default=5)
    p.add_argument("--down_sample", type=int, default=1)
    p.add_argument("--eval_batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_batches", type=int, default=32, help="Max val batches for each eval stage.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=1.0)
    p.add_argument("--keep_action_encoder", action="store_true", default=True)
    p.add_argument("--drop_action_encoder", action="store_true", default=False)
    p.add_argument("--allow_partial_checkpoint", action="store_true")
    p.add_argument("--eval_lpips", action="store_true", default=True)
    p.add_argument("--no_eval_lpips", action="store_true")
    p.add_argument("--skip_vae_ceiling", action="store_true")
    p.add_argument("--skip_chunk", action="store_true")
    p.add_argument("--skip_onestep", action="store_true")
    p.add_argument(
        "--output_json",
        type=str,
        default="model_ckpt/eval_ssim_ceiling/results.json",
    )
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--episode_cache_size", type=int, default=2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--vae_sample_strategy",
        choices=["uniform", "sequential"],
        default="uniform",
        help="Select VAE-ceiling windows uniformly across validation or from its beginning.",
    )
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    args = build_args(cli)
    torch.manual_seed(cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cli.seed)
    if cli.no_eval_lpips:
        cli.eval_lpips = False
    drop_action_encoder = bool(cli.drop_action_encoder)
    if cli.keep_action_encoder:
        drop_action_encoder = False

    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.ckpt_path}")
    print(f"Dataset: {args.accerl_dataset_dir}")

    if args.stat_output_path is None:
        # Prefer stats next to checkpoint if present.
        ckpt_dir = Path(args.ckpt_path).parent
        candidate = ckpt_dir / "condition_stat.json"
        if candidate.exists():
            args.stat_output_path = str(candidate)
            print(f"Using condition stats: {args.stat_output_path}")

    # Eval does not need gradient checkpointing; some diffusers versions break
    # enable_gradient_checkpointing() during CtrlWorld init.
    from ctrl_world.models.unet_spatio_temporal_condition import (
        UNetSpatioTemporalConditionModel as LocalUNet,
    )

    _orig_ckpt = LocalUNet.enable_gradient_checkpointing
    LocalUNet.enable_gradient_checkpointing = lambda self: None  # type: ignore[method-assign]
    try:
        model = AcceRLCtrlWorld(args)
    finally:
        LocalUNet.enable_gradient_checkpointing = _orig_ckpt  # type: ignore[method-assign]

    _load_checkpoint_flexible(
        model,
        args.ckpt_path,
        drop_action_encoder=drop_action_encoder,
        allow_partial_checkpoint=bool(getattr(args, "allow_partial_checkpoint", False)),
    )
    model.to(device)
    model.eval()

    dataset = make_val_dataset(args)
    print(f"Val samples: {len(dataset)}")
    vae_indices = _vae_eval_indices(dataset, args, cli.max_batches)
    vae_episodes = sorted({_episode_key(dataset.entries[index]) for index in vae_indices})
    print(
        f"VAE eval selection: strategy={cli.vae_sample_strategy}, "
        f"windows={len(vae_indices)}, episodes={len(vae_episodes)}"
    )

    lpips_model = _maybe_lpips(device, cli.eval_lpips)
    results: Dict[str, Any] = {
        "ckpt_path": args.ckpt_path,
        "dataset": args.accerl_dataset_dir,
        "val_samples": len(dataset),
        "max_batches": cli.max_batches,
        "eval_batch_size": cli.eval_batch_size,
        "num_frames": args.num_frames,
        "num_history": args.num_history,
        "num_cams": args.num_cams,
        "num_inference_steps": args.num_inference_steps,
        "drop_action_encoder": drop_action_encoder,
        "device": str(device),
        "seed": cli.seed,
        "ssim_impl": "torchmetrics_fp32_same_as_train_wm",
        "vae_latent_mode": "posterior_mode_deterministic",
        "vae_sample_strategy": cli.vae_sample_strategy,
        "vae_selected_windows": len(vae_indices),
        "vae_selected_episode_count": len(vae_episodes),
        "vae_selected_episodes": vae_episodes,
        "metrics": {},
    }

    t0 = time.time()
    if not cli.skip_vae_ceiling:
        print("\n=== Stage 1: VAE reconstruction ceiling ===")
        results["metrics"].update(
            eval_vae_ceiling(model, dataset, args, device, lpips_model, cli.max_batches)
        )

    if not cli.skip_chunk:
        print(f"\n=== Stage 2: Chunk generation (num_frames={args.num_frames}) ===")
        print(
            "Note: pred[:,0]=current recon; pred[:,1]=true next-frame (Diamond-aligned h1); "
            "vs_vae compares to VAE-decoded GT (train_wm protocol); vs_raw compares to pixels."
        )
        results["metrics"].update(
            eval_generation(
                model,
                dataset,
                args,
                device,
                lpips_model,
                cli.max_batches,
                num_frames=int(args.num_frames),
                prefix="chunk",
            )
        )

    if not cli.skip_onestep:
        # Need at least 2 predicted slots so index 1 is a true next frame.
        print("\n=== Stage 3: Short chunk for next-frame (num_frames=2 -> evaluate h1) ===")
        results["metrics"].update(
            eval_generation(
                model,
                dataset,
                args,
                device,
                lpips_model,
                cli.max_batches,
                num_frames=2,
                prefix="nextstep",
            )
        )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    results["notes"] = {
        "window": "[history..., current, future1, ..., future_{F-1}]",
        "h1": "true next frame (Diamond-aligned teacher-forced one-step)",
        "vs_vae": "pred decode vs GT latent decode (same as train_wm val)",
        "vs_raw": "pred decode vs original pixels (Diamond-style)",
        "vae_ceiling": (
            "encode(raw)->posterior mode->decode vs raw pixels; practical codec "
            "reference, not a strict bound for pred-decode vs GT-decode training SSIM"
        ),
    }

    # Pretty summary
    print("\n========== SUMMARY ==========")
    keys_of_interest = [
        "vae/ssim",
        "vae_agentview/ssim",
        "vae/psnr",
        "vae/lpips",
        "chunk_current_vs_vae/ssim",
        "chunk_current_vs_raw/ssim",
        "chunk_h1_vs_vae/ssim",
        "chunk_h1_vs_raw/ssim",
        "chunk_h1_agentview_vs_vae/ssim",
        "chunk_h1_agentview_vs_raw/ssim",
        "chunk_future_vs_vae/ssim",
        "chunk_future_vs_raw/ssim",
        "chunk_future_agentview_vs_vae/ssim",
        "chunk_future_agentview_vs_raw/ssim",
        "chunk_all_vs_vae/ssim",
        "chunk_all_vs_raw/ssim",
        "nextstep_h1_vs_vae/ssim",
        "nextstep_h1_vs_raw/ssim",
        "nextstep_h1_agentview_vs_vae/ssim",
        "nextstep_h1_agentview_vs_raw/ssim",
    ]
    for h in range(2, int(args.num_frames)):
        keys_of_interest.extend(
            [
                f"chunk_h{h}_vs_raw/ssim",
                f"chunk_h{h}_agentview_vs_raw/ssim",
            ]
        )
    for k in keys_of_interest:
        if k in results["metrics"]:
            print(f"  {k:44s} {results['metrics'][k]:.6f}")

    out_path = Path(cli.output_json)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
