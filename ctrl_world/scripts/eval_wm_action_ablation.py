#!/usr/bin/env python3
"""Evaluate whether a delta-action Ctrl-World checkpoint uses its action input.

The evaluation keeps pixels/history and diffusion randomness fixed while changing
only the true-future action slots:

* correct: recorded frame-aligned actions
* zero: raw 7D future actions set to zero
* time_shuffled: h1..h4 actions reversed in time
* opposite: xyz/rotation deltas negated, absolute gripper preserved

It reports GT metrics for every variant, per-horizon h1..h4 metrics, paired
prediction differences against the correct-action output, and comparison videos.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import einops
import mediapy
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ctrl_world.scripts.eval_wm_ssim_ceiling import (
    MetricAccumulator,
    _accumulate_view_metrics,
    _maybe_lpips,
    _to_01,
    build_args,
    generate_chunk,
    image_metrics,
    make_val_dataset,
)
from ctrl_world.scripts.train_wm_accerl_pt import (
    AcceRLCtrlWorld,
    _load_checkpoint_flexible,
)


VARIANTS = ("correct", "zero", "time_shuffled", "opposite")


def _normalize_tensor(data: torch.Tensor, p01: torch.Tensor, p99: torch.Tensor) -> torch.Tensor:
    return (2.0 * (data - p01) / (p99 - p01 + 1e-8) - 1.0).clamp(-1.0, 1.0)


def _denormalize_tensor(data: torch.Tensor, p01: torch.Tensor, p99: torch.Tensor) -> torch.Tensor:
    return (data.clamp(-1.0, 1.0) + 1.0) * 0.5 * (p99 - p01) + p01


def build_action_variants(
    normalized_actions: torch.Tensor,
    args: Any,
    norm_stats: Optional[Dict[str, np.ndarray]],
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Change only executable future slots; preserve history and current action."""
    if norm_stats is None:
        raw = normalized_actions.clone()
        p01 = torch.full((normalized_actions.shape[-1],), -1.0, device=raw.device, dtype=raw.dtype)
        p99 = torch.full((normalized_actions.shape[-1],), 1.0, device=raw.device, dtype=raw.dtype)
    else:
        p01 = torch.as_tensor(norm_stats["p01"], device=normalized_actions.device, dtype=normalized_actions.dtype)
        p99 = torch.as_tensor(norm_stats["p99"], device=normalized_actions.device, dtype=normalized_actions.dtype)
        raw = _denormalize_tensor(normalized_actions, p01, p99)

    # Target slot 0 is the already-observed current frame. h1 starts at +1.
    future_start = int(args.num_history) + 1
    future_end = min(normalized_actions.shape[1], int(args.num_history + args.num_frames))
    if future_end - future_start < 1:
        raise ValueError("No true-future action slots are available for ablation.")

    raw_variants: Dict[str, torch.Tensor] = {"correct": raw.clone()}

    zero = raw.clone()
    zero[:, future_start:future_end] = 0.0
    raw_variants["zero"] = zero

    shuffled = raw.clone()
    order = torch.arange(future_end - 1, future_start - 1, -1, device=raw.device)
    shuffled[:, future_start:future_end] = raw.index_select(1, order)
    raw_variants["time_shuffled"] = shuffled

    opposite = raw.clone()
    opposite[:, future_start:future_end, :6] = -opposite[:, future_start:future_end, :6]
    # Column 6 is an absolute gripper command and must not be sign-flipped.
    raw_variants["opposite"] = opposite

    if norm_stats is None:
        normalized = {name: value.clamp(-1.0, 1.0) for name, value in raw_variants.items()}
    else:
        normalized = {name: _normalize_tensor(value, p01, p99) for name, value in raw_variants.items()}
    return normalized, raw_variants


def _reset_generation_seed(seed: int, device: torch.device) -> torch.Generator:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        return torch.Generator(device=device).manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def _accumulate_sensitivity(
    acc: MetricAccumulator,
    correct: torch.Tensor,
    changed: torch.Tensor,
    num_cams: int,
    variant: str,
    lpips_model: Optional[torch.nn.Module],
) -> None:
    b_m, frames = correct.shape[:2]
    if b_m % num_cams:
        raise ValueError(f"Batch-view size {b_m} is not divisible by num_cams={num_cams}")
    batch_size = b_m // num_cams
    correct_01 = _to_01(correct).reshape(batch_size, num_cams, frames, *correct.shape[2:])
    changed_01 = _to_01(changed).reshape(batch_size, num_cams, frames, *changed.shape[2:])

    for horizon in range(1, frames):
        ref = correct_01[:, :, horizon].flatten(0, 1)
        alt = changed_01[:, :, horizon].flatten(0, 1)
        values = image_metrics(alt, ref, lpips_model)
        l1 = (alt - ref).abs().flatten(1).mean(dim=1).mean()
        acc.update(f"sensitivity/{variant}/h{horizon}/l1", float(l1.item()), count=ref.shape[0])
        for metric, value in values.items():
            acc.update(
                f"sensitivity/{variant}/h{horizon}/{metric}",
                value,
                count=ref.shape[0],
            )


def _view_row(video: torch.Tensor, num_cams: int) -> np.ndarray:
    """Convert [B*M,T,C,H,W] to first-sample [T,H,M*W,C] uint8."""
    b_m, frames = video.shape[:2]
    batch_size = b_m // num_cams
    first = _to_01(video).reshape(batch_size, num_cams, frames, *video.shape[2:])[0]
    first = einops.rearrange(first, "m t c h w -> t h (m w) c")
    return (first * 255.0).round().byte().cpu().numpy()


def _label_video_row(row: np.ndarray, label: str) -> np.ndarray:
    labeled = row.copy()
    for index in range(len(labeled)):
        image = Image.fromarray(labeled[index])
        draw = ImageDraw.Draw(image)
        position = (8, 8)
        bbox = draw.textbbox(position, label)
        draw.rectangle((bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2), fill=(0, 0, 0))
        draw.text(position, label, fill=(255, 255, 0))
        labeled[index] = np.asarray(image)
    return labeled


def _save_comparison_video(
    output_path: Path,
    raw_gt: torch.Tensor,
    predictions: Dict[str, torch.Tensor],
    num_cams: int,
) -> Path:
    rows = [_label_video_row(_view_row(raw_gt, num_cams), "TARGET")]
    for name in VARIANTS:
        rows.append(_label_video_row(_view_row(predictions[name], num_cams), name.upper()))
    video = np.concatenate(rows, axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mediapy.write_video(str(output_path), video, fps=2)
        return output_path
    except RuntimeError as exc:
        if "ffmpeg" not in str(exc).lower():
            raise
        gif_path = output_path.with_suffix(".gif")
        frames = [Image.fromarray(frame) for frame in video]
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=500,
            loop=0,
        )
        print(f"[warn] ffmpeg unavailable; wrote GIF instead: {gif_path}")
        return gif_path


@torch.no_grad()
def evaluate(
    model: AcceRLCtrlWorld,
    dataset: Any,
    args: Any,
    cli: argparse.Namespace,
    device: torch.device,
    lpips_model: Optional[torch.nn.Module],
) -> Dict[str, Any]:
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(cli.eval_batch_size),
        shuffle=False,
        num_workers=int(cli.num_workers),
        pin_memory=True,
    )
    max_batches = min(int(cli.max_batches), math.ceil(len(dataset) / int(cli.eval_batch_size)))
    accumulators = {name: MetricAccumulator() for name in VARIANTS}
    sensitivity = MetricAccumulator()
    action_examples: List[Dict[str, Any]] = []
    output_dir = Path(cli.output_dir)

    pbar = tqdm(loader, total=max_batches, desc="action ablation")
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        pixels = batch["pixel"].to(device, non_blocking=True)
        actions = batch["action"].to(device, non_blocking=True)
        texts = list(batch["text"])
        variants, raw_variants = build_action_variants(actions, args, dataset.norm_stats)

        predictions: Dict[str, torch.Tensor] = {}
        raw_gt_for_video: Optional[torch.Tensor] = None
        for name in VARIANTS:
            # Reusing this seed also makes stochastic VAE encoding identical.
            generation_seed = int(cli.seed) + batch_index
            generator = _reset_generation_seed(generation_seed, device)
            gt_dec, pred_dec, raw_gt = generate_chunk(
                model,
                pixels,
                variants[name],
                texts,
                args,
                num_frames=int(args.num_frames),
                generator=generator,
            )
            predictions[name] = pred_dec
            raw_gt_for_video = raw_gt
            _accumulate_view_metrics(
                accumulators[name],
                gt_dec,
                pred_dec,
                raw_gt,
                int(args.num_cams),
                name,
                lpips_model,
            )

        for name in VARIANTS[1:]:
            _accumulate_sensitivity(
                sensitivity,
                predictions["correct"],
                predictions[name],
                int(args.num_cams),
                name,
                lpips_model,
            )

        if batch_index < int(cli.save_visualizations):
            assert raw_gt_for_video is not None
            _save_comparison_video(
                output_dir / "videos" / f"ablation_batch_{batch_index:03d}.mp4",
                raw_gt_for_video,
                predictions,
                int(args.num_cams),
            )
            future_start = int(args.num_history) + 1
            action_examples.append(
                {
                    "batch_index": batch_index,
                    "path": list(batch.get("path", [])),
                    "instruction": texts,
                    "future_raw_actions": {
                        name: raw_variants[name][0, future_start:].detach().cpu().tolist()
                        for name in VARIANTS
                    },
                }
            )

        correct_h1 = accumulators["correct"].mean("correct_h1_vs_raw/ssim")
        opposite_l1 = sensitivity.mean("sensitivity/opposite/h1/l1")
        pbar.update(1)
        pbar.set_postfix(
            {
                "correct_h1": f"{correct_h1:.4f}" if correct_h1 is not None else "n/a",
                "opp_l1": f"{opposite_l1:.4f}" if opposite_l1 is not None else "n/a",
            }
        )
    pbar.close()

    metrics: Dict[str, float] = {}
    for accumulator in accumulators.values():
        metrics.update(accumulator.as_dict())
    metrics.update(sensitivity.as_dict())
    return {"metrics": metrics, "action_examples": action_examples}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accerl_dataset_dir", type=str, required=True)
    parser.add_argument("--svd_model_path", type=str, required=True)
    parser.add_argument("--clip_model_path", type=str, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--stat_output_path", type=str, default=None)
    parser.add_argument("--condition_mode", type=str, default="action")
    parser.add_argument("--normalize_condition", type=str, default="bounds")
    parser.add_argument("--skip_choices", type=str, default="1")
    parser.add_argument("--skip_his_multiplier", type=int, default=1)
    parser.add_argument("--skip_his_zero_prob", type=float, default=0.0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--split_seed", type=int, default=7)
    parser.add_argument("--num_cams", type=int, default=2)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_history", type=int, default=6)
    parser.add_argument("--num_frames", type=int, default=5)
    parser.add_argument("--down_sample", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_batches", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--eval_lpips", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--save_visualizations", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="model_ckpt/action_ablation")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--episode_cache_size", type=int, default=2)
    parser.add_argument("--allow_partial_checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    args = build_args(cli)
    if args.condition_mode != "action" or int(args.action_dim) != 7:
        raise ValueError("Action ablation requires --condition_mode action with 7D delta actions.")
    if int(args.num_frames) < 2:
        raise ValueError("At least two target slots are required to evaluate h1.")

    if getattr(args, "stat_output_path", None) is None:
        candidate = Path(args.ckpt_path).parent / "condition_stat.json"
        if not candidate.exists():
            raise FileNotFoundError(
                "No condition stats specified and condition_stat.json is missing next to checkpoint."
            )
        args.stat_output_path = str(candidate)

    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.ckpt_path}")
    print(f"Condition stats: {args.stat_output_path}")

    from ctrl_world.models.unet_spatio_temporal_condition import (
        UNetSpatioTemporalConditionModel as LocalUNet,
    )

    original_enable_checkpointing = LocalUNet.enable_gradient_checkpointing
    LocalUNet.enable_gradient_checkpointing = lambda self: None  # type: ignore[method-assign]
    try:
        model = AcceRLCtrlWorld(args)
    finally:
        LocalUNet.enable_gradient_checkpointing = original_enable_checkpointing  # type: ignore[method-assign]

    _load_checkpoint_flexible(
        model,
        args.ckpt_path,
        drop_action_encoder=False,
        allow_partial_checkpoint=bool(cli.allow_partial_checkpoint),
    )
    model.to(device)
    model.eval()
    model.pipeline.set_progress_bar_config(disable=True)
    dataset = make_val_dataset(args)
    lpips_model = _maybe_lpips(device, bool(cli.eval_lpips))

    started = time.time()
    result = evaluate(model, dataset, args, cli, device, lpips_model)
    result.update(
        {
            "checkpoint": args.ckpt_path,
            "condition_stats": args.stat_output_path,
            "dataset": args.accerl_dataset_dir,
            "val_samples": len(dataset),
            "max_batches": int(cli.max_batches),
            "num_inference_steps": int(args.num_inference_steps),
            "seed": int(cli.seed),
            "variants": list(VARIANTS),
            "notes": {
                "action_slots": "history/current are fixed; only h1..h4 action slots are changed",
                "zero": "raw future 7D actions are all zero before condition normalization",
                "time_shuffled": "future h1..h4 actions are reversed",
                "opposite": "future xyz/rotation deltas are negated; absolute gripper is preserved",
                "sensitivity": "paired predictions share pixels, history, VAE RNG, and diffusion RNG",
            },
            "elapsed_sec": round(time.time() - started, 2),
        }
    )

    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = Path(cli.output_json) if cli.output_json else output_dir / "results.json"
    with output_json.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print("\n=== Per-horizon SSIM vs raw GT ===")
    for horizon in range(1, int(args.num_frames)):
        values = []
        for name in VARIANTS:
            key = f"{name}_h{horizon}_vs_raw/ssim"
            value = result["metrics"].get(key)
            values.append(f"{name}={value:.6f}" if value is not None else f"{name}=n/a")
        print(f"h{horizon}: " + ", ".join(values))

    print("\n=== Paired prediction sensitivity (L1; higher means action changes output) ===")
    for horizon in range(1, int(args.num_frames)):
        values = []
        for name in VARIANTS[1:]:
            key = f"sensitivity/{name}/h{horizon}/l1"
            value = result["metrics"].get(key)
            values.append(f"{name}={value:.6f}" if value is not None else f"{name}=n/a")
        print(f"h{horizon}: " + ", ".join(values))
    print(f"\nWrote {output_json}")


if __name__ == "__main__":
    main()
