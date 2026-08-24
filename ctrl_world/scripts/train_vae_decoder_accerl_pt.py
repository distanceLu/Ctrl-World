#!/usr/bin/env python3
"""Fine-tune the SVD temporal VAE decoder on raw AcceRL LIBERO clips.

The encoder and quantization projection stay frozen. By default, deterministic
posterior modes are decoded and optimized against the original resized RGB
pixels. Cameras and samples remain separate temporal sequences.
"""
from __future__ import annotations
r'''
MPLCONFIGDIR=/tmp/ctrlworld-matplotlib \ CUDA_VISIBLE_DEVICES=2,3 \ accelerate launch \ --num_processes 2 \ --main_process_port 29520 \ --module ctrl_world.scripts.train_vae_decoder_accerl_pt \ --dataset_dir /mnt/data/lcx3/AcceRL/tests_dsj/dataset_episode \ --vae_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model \ --decoder_checkpoint /mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/deterministic_full/ best_decoder.pt \ --output_dir /mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/deterministic_full_stage2 \ --height 192 \ --width 320 \ --num_cams 2 \ --clip_length 5 \ --frame_stride 1 \ --clip_stride 5 \ --val_ratio 0.1 \ --split_seed 7 \ --train_batch_size 1 \ --gradient_accumulation_steps 2 \ --num_workers 2 \ --mixed_precision bf16 \ --latent_mode mode \ --train_scope full \ --learning_rate 2e-6 \ --head_learning_rate 1e-5 \ --weight_decay 1e-4 \ --max_train_steps 50000 \ --warmup_steps 100 \ --log_steps 20 \ --validation_steps 500 \ --validation_batches 20 \ --checkpointing_steps 2500 \ --l1_weight 1.0 \ --ssim_weight 0.5 \ --lpips_weight 0.05 \ --temporal_weight 0.1
'''
import argparse
import datetime
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import AutoencoderKLTemporalDecoder
from torchmetrics.functional.image import structural_similarity_index_measure
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ctrl_world.scripts.train_wm_accerl_pt import (  # noqa: E402
    _load_metadata_entries,
    _split_by_episode,
    _valid_indices,
)


def _unique_episode_entries(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    unique: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        unique.setdefault(str(entry["path"]), entry)
    return sorted(unique.values(), key=lambda item: item["path"])


class LiberoVaeClipDataset(torch.utils.data.Dataset):
    """Non-overlapping raw RGB clips split at episode level."""

    def __init__(
        self,
        entries: Sequence[Dict[str, Any]],
        clip_length: int,
        frame_stride: int,
        clip_stride: int,
        num_cams: int,
        height: int,
        width: int,
        cache_size: int,
        max_clips: int | None,
    ) -> None:
        self.clip_length = int(clip_length)
        self.frame_stride = int(frame_stride)
        self.clip_stride = int(clip_stride)
        self.num_cams = int(num_cams)
        self.height = int(height)
        self.width = int(width)
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        if self.clip_length < 1 or self.frame_stride < 1 or self.clip_stride < 1:
            raise ValueError("clip_length, frame_stride and clip_stride must be positive")
        if self.num_cams not in {1, 2}:
            raise ValueError("num_cams must be 1 or 2")

        clips: List[Tuple[str, np.ndarray]] = []
        needed = (self.clip_length - 1) * self.frame_stride + 1
        for entry in _unique_episode_entries(entries):
            path = str(entry["path"])
            sample = torch.load(path, map_location="cpu", weights_only=False)
            required = ["video", "mask"] + (["wrist_video"] if self.num_cams == 2 else [])
            missing = [key for key in required if key not in sample]
            if missing:
                raise KeyError(f"{path} is missing VAE training keys: {missing}")
            valid = _valid_indices(sample["mask"])
            if len(valid) < needed:
                continue
            last_start = len(valid) - needed
            starts = list(range(0, last_start + 1, self.clip_stride))
            if starts[-1] != last_start:
                starts.append(last_start)
            offsets = np.arange(self.clip_length, dtype=np.int64) * self.frame_stride
            for start in starts:
                clips.append((path, valid[start + offsets]))

        if max_clips is not None and max_clips > 0:
            clips = clips[: int(max_clips)]
        if not clips:
            raise ValueError("No valid LIBERO VAE clips were found")
        self.clips = clips

    def __len__(self) -> int:
        return len(self.clips)

    def _load_episode(self, path: str) -> Dict[str, Any]:
        if path in self._cache:
            sample = self._cache.pop(path)
            self._cache[path] = sample
            return sample
        sample = torch.load(path, map_location="cpu", weights_only=False)
        if self.cache_size > 0:
            self._cache[path] = sample
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return sample

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path, frame_ids = self.clips[index]
        sample = self._load_episode(path)
        videos = [np.asarray(sample["video"])[frame_ids]]
        if self.num_cams == 2:
            videos.append(np.asarray(sample["wrist_video"])[frame_ids])

        camera_clips = []
        for video in videos:
            pixels = torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2).float()
            pixels = pixels / 255.0 * 2.0 - 1.0
            if pixels.shape[-2:] != (self.height, self.width):
                pixels = F.interpolate(
                    pixels,
                    size=(self.height, self.width),
                    mode="bilinear",
                    align_corners=False,
                )
            camera_clips.append(pixels)
        return {
            "pixel": torch.stack(camera_clips, dim=0),  # [M,T,C,H,W]
            "path": path,
        }


class DecoderFineTuner(nn.Module):
    def __init__(self, vae_path: str, train_scope: str, gradient_checkpointing: bool) -> None:
        super().__init__()
        self.vae = AutoencoderKLTemporalDecoder.from_pretrained(vae_path, subfolder="vae")
        self.vae.requires_grad_(False)
        if train_scope == "full":
            self.vae.decoder.requires_grad_(True)
        elif train_scope == "head":
            self.vae.decoder.conv_norm_out.requires_grad_(True)
            self.vae.decoder.conv_out.requires_grad_(True)
            self.vae.decoder.time_conv_out.requires_grad_(True)
        else:
            raise ValueError(f"Unknown train_scope: {train_scope}")
        if gradient_checkpointing:
            self.vae.enable_gradient_checkpointing()
        self.train_scope = train_scope

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen encoder features must stay deterministic.
        self.vae.encoder.eval()
        self.vae.quant_conv.eval()
        self.vae.decoder.train(mode)
        return self

    def forward(
        self,
        pixels: torch.Tensor,
        latent_mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        # pixels: [B,M,T,C,H,W]; flatten complete camera clips in B,M,T order.
        batch_size, num_cams, num_frames = pixels.shape[:3]
        targets = pixels.reshape(batch_size * num_cams * num_frames, *pixels.shape[3:])
        with torch.no_grad():
            with torch.autocast(device_type=pixels.device.type, enabled=False):
                posterior = self.vae.encode(targets.float()).latent_dist
                mode_latents = posterior.mode()
                if latent_mode == "mode":
                    latents = mode_latents
                    decode_targets = targets
                    sequence_count = batch_size * num_cams
                elif latent_mode == "sample":
                    latents = posterior.sample()
                    decode_targets = targets
                    sequence_count = batch_size * num_cams
                elif latent_mode == "mixed":
                    latents = torch.cat([mode_latents, posterior.sample()], dim=0)
                    decode_targets = torch.cat([targets, targets], dim=0)
                    sequence_count = batch_size * num_cams * 2
                else:
                    raise ValueError(f"Unknown latent_mode: {latent_mode}")

        reconstructions = self.vae.decode(latents, num_frames=num_frames).sample
        return reconstructions, decode_targets, sequence_count, num_frames


def _load_decoder_checkpoint(decoder: nn.Module, checkpoint_path: str) -> Dict[str, Any]:
    """Load a decoder-only checkpoint produced by this training script."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Decoder checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "decoder" not in payload:
        raise ValueError(
            f"{path} is not a decoder checkpoint: expected a dictionary with key 'decoder'"
        )
    decoder.load_state_dict(payload["decoder"], strict=True)
    return payload


def _ssim_per_image(pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=pred_01.device.type, enabled=False):
        return structural_similarity_index_measure(
            pred_01.float(),
            target_01.float(),
            data_range=1.0,
            reduction="none",
        )


def _compute_losses(
    recon: torch.Tensor,
    target: torch.Tensor,
    sequence_count: int,
    num_frames: int,
    args: argparse.Namespace,
    lpips_model: nn.Module | None,
) -> Dict[str, torch.Tensor]:
    recon_01 = (recon / 2.0 + 0.5).clamp(0.0, 1.0)
    target_01 = (target / 2.0 + 0.5).clamp(0.0, 1.0)
    loss_l1 = F.l1_loss(recon, target)
    loss_ssim = 1.0 - _ssim_per_image(recon_01, target_01).mean()

    if num_frames > 1:
        recon_seq = recon.reshape(sequence_count, num_frames, *recon.shape[1:])
        target_seq = target.reshape(sequence_count, num_frames, *target.shape[1:])
        loss_temporal = F.l1_loss(
            recon_seq[:, 1:] - recon_seq[:, :-1],
            target_seq[:, 1:] - target_seq[:, :-1],
        )
    else:
        loss_temporal = recon.new_zeros(())

    if lpips_model is not None and args.lpips_weight > 0:
        with torch.autocast(device_type=recon.device.type, enabled=False):
            loss_lpips = lpips_model(recon.float(), target.float()).mean()
    else:
        loss_lpips = recon.new_zeros(())

    total = (
        args.l1_weight * loss_l1
        + args.ssim_weight * loss_ssim
        + args.lpips_weight * loss_lpips
        + args.temporal_weight * loss_temporal
    )
    return {
        "loss": total,
        "l1": loss_l1,
        "ssim_loss": loss_ssim,
        "lpips": loss_lpips,
        "temporal": loss_temporal,
    }


def _make_lpips(device: torch.device, weight: float) -> nn.Module | None:
    if weight <= 0:
        return None
    import lpips

    model = lpips.LPIPS(net="alex").to(device)
    model.eval()
    model.requires_grad_(False)
    return model


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    accelerator: Accelerator,
    args: argparse.Namespace,
    lpips_model: nn.Module | None,
) -> Dict[str, float]:
    model.eval()
    ssim_values: List[torch.Tensor] = []
    mse_values: List[torch.Tensor] = []
    agent_ssim_values: List[torch.Tensor] = []
    wrist_ssim_values: List[torch.Tensor] = []
    loss_values: List[torch.Tensor] = []

    for batch_index, batch in enumerate(loader):
        if batch_index >= args.validation_batches:
            break
        pixels = batch["pixel"]
        with accelerator.autocast():
            recon, target, sequence_count, num_frames = model(pixels, "mode")
            losses = _compute_losses(
                recon,
                target,
                sequence_count,
                num_frames,
                args,
                lpips_model,
            )
        recon_01 = (recon / 2.0 + 0.5).clamp(0.0, 1.0)
        target_01 = (target / 2.0 + 0.5).clamp(0.0, 1.0)
        ssim_vec = _ssim_per_image(recon_01, target_01)
        mse_vec = F.mse_loss(recon_01, target_01, reduction="none").flatten(1).mean(1)
        local_batch, num_cams = pixels.shape[:2]
        ssim_bmt = ssim_vec.reshape(local_batch, num_cams, num_frames)

        ssim_values.append(accelerator.gather_for_metrics(ssim_vec).detach().cpu())
        mse_values.append(accelerator.gather_for_metrics(mse_vec).detach().cpu())
        agent_ssim_values.append(
            accelerator.gather_for_metrics(ssim_bmt[:, 0].flatten()).detach().cpu()
        )
        if num_cams == 2:
            wrist_ssim_values.append(
                accelerator.gather_for_metrics(ssim_bmt[:, 1].flatten()).detach().cpu()
            )
        loss_values.append(
            accelerator.gather_for_metrics(losses["loss"].detach().reshape(1)).cpu()
        )

    if not ssim_values:
        raise ValueError("Validation loader produced no batches")
    ssim_all = torch.cat(ssim_values)
    mse_all = torch.cat(mse_values)
    metrics = {
        "val/loss": float(torch.cat(loss_values).mean()),
        "val/ssim": float(ssim_all.mean()),
        "val/psnr": float((-10.0 * torch.log10(mse_all.clamp_min(1e-12))).mean()),
        "val/mse": float(mse_all.mean()),
        "val/agentview_ssim": float(torch.cat(agent_ssim_values).mean()),
    }
    if wrist_ssim_values:
        metrics["val/wrist_ssim"] = float(torch.cat(wrist_ssim_values).mean())
    model.train()
    return metrics


def _save_decoder(
    accelerator: Accelerator,
    model: nn.Module,
    output_path: Path,
    global_step: int,
    args: argparse.Namespace,
    metrics: Dict[str, float] | None = None,
) -> None:
    if not accelerator.is_main_process:
        return
    unwrapped = accelerator.unwrap_model(model)
    state = {
        "decoder": {key: value.detach().cpu() for key, value in unwrapped.vae.decoder.state_dict().items()},
        "global_step": global_step,
        "vae_path": args.vae_path,
        "init_decoder_checkpoint": args.decoder_checkpoint,
        "latent_mode": args.latent_mode,
        "metrics": metrics or {},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--vae_path", required=True, help="SVD model root containing vae/")
    parser.add_argument(
        "--decoder_checkpoint",
        default=None,
        help=(
            "Optional decoder-only .pt checkpoint used to initialize this run. "
            "Optimizer, scheduler and step counters start fresh."
        ),
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_cams", type=int, choices=[1, 2], default=2)
    parser.add_argument("--clip_length", type=int, default=5)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--clip_stride", type=int, default=5)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--split_seed", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--episode_cache_size", type=int, default=2)
    parser.add_argument("--max_train_clips", type=int, default=None)
    parser.add_argument("--max_val_clips", type=int, default=None)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--latent_mode", choices=["mode", "sample", "mixed"], default="mode")
    parser.add_argument("--train_scope", choices=["full", "head"], default="full")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--head_learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--adam_beta2", type=float, default=0.99)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_train_steps", type=int, default=15000)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--log_steps", type=int, default=20)
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--validation_batches", type=int, default=20)
    parser.add_argument("--checkpointing_steps", type=int, default=2500)
    parser.add_argument("--l1_weight", type=float, default=1.0)
    parser.add_argument("--ssim_weight", type=float, default=0.5)
    parser.add_argument("--lpips_weight", type=float, default=0.05)
    parser.add_argument("--temporal_weight", type=float, default=0.1)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_checkpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_full_vae", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("val_ratio must be strictly between 0 and 1")
    for name in ("log_steps", "validation_steps"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.save_checkpoints and args.checkpointing_steps < 1:
        raise ValueError(
            "checkpointing_steps must be positive when checkpoint saving is enabled"
        )
    if args.output_dir is None:
        stamp = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        args.output_dir = str(Path("model_ckpt/vae_decoder_libero") / stamp)
    output_dir = Path(args.output_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with="tensorboard",
        project_dir=str(output_dir),
    )
    set_seed(args.seed)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(vars(args), handle, indent=2)
        accelerator.init_trackers("vae_decoder_libero")

    entries = _load_metadata_entries(Path(args.dataset_dir))
    episodes = _unique_episode_entries(entries)
    train_entries, val_entries = _split_by_episode(episodes, args.val_ratio, args.split_seed)
    train_dataset = LiberoVaeClipDataset(
        train_entries,
        args.clip_length,
        args.frame_stride,
        args.clip_stride,
        args.num_cams,
        args.height,
        args.width,
        args.episode_cache_size,
        args.max_train_clips,
    )
    val_dataset = LiberoVaeClipDataset(
        val_entries,
        args.clip_length,
        args.frame_stride,
        args.clip_stride,
        args.num_cams,
        args.height,
        args.width,
        args.episode_cache_size,
        args.max_val_clips,
    )
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.train_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    model = DecoderFineTuner(args.vae_path, args.train_scope, args.gradient_checkpointing)
    source_checkpoint: Dict[str, Any] | None = None
    if args.decoder_checkpoint is not None:
        source_checkpoint = _load_decoder_checkpoint(
            model.vae.decoder,
            args.decoder_checkpoint,
        )
    decoder = model.vae.decoder
    head_modules = [decoder.conv_norm_out, decoder.conv_out, decoder.time_conv_out]
    head_ids = {id(parameter) for module in head_modules for parameter in module.parameters()}
    head_params = [p for p in decoder.parameters() if p.requires_grad and id(p) in head_ids]
    body_params = [p for p in decoder.parameters() if p.requires_grad and id(p) not in head_ids]
    parameter_groups = []
    if body_params:
        parameter_groups.append({"params": body_params, "lr": args.learning_rate})
    if head_params:
        parameter_groups.append({"params": head_params, "lr": args.head_learning_rate})
    optimizer = torch.optim.AdamW(
        parameter_groups,
        betas=(0.9, args.adam_beta2),
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        # Accelerate advances a prepared scheduler once per process when the
        # dataloader is sharded. Compensate so one logged global step still
        # corresponds to one intended scheduler step under multi-GPU DDP.
        num_warmup_steps=args.warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model,
        optimizer,
        train_loader,
        val_loader,
        scheduler,
    )
    lpips_model = _make_lpips(accelerator.device, args.lpips_weight)

    if accelerator.is_main_process:
        trainable = sum(p.numel() for p in accelerator.unwrap_model(model).parameters() if p.requires_grad)
        print(f"Train clips: {len(train_dataset)}, val clips: {len(val_dataset)}")
        print(f"Trainable decoder parameters: {trainable:,}")
        if source_checkpoint is not None:
            print(
                "Initialized decoder from "
                f"{args.decoder_checkpoint} "
                f"(source global_step={source_checkpoint.get('global_step', 'unknown')}, "
                f"source metrics={source_checkpoint.get('metrics', {})})"
            )
            print("Optimizer, scheduler and stage global_step start from zero.")
        print(f"Output dir: {output_dir}")

    global_step = 0
    best_ssim = -math.inf
    if source_checkpoint is not None:
        source_metrics = source_checkpoint.get("metrics", {})
        if "val/ssim" in source_metrics:
            # Only call a stage-2 checkpoint "best" if it actually improves
            # over the checkpoint used to initialize this run.
            best_ssim = float(source_metrics["val/ssim"])
    progress = tqdm(
        total=args.max_train_steps,
        disable=not accelerator.is_local_main_process,
        desc="VAE decoder steps",
    )
    optimizer.zero_grad(set_to_none=True)
    while global_step < args.max_train_steps:
        for batch in train_loader:
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    recon, target, sequence_count, num_frames = model(
                        batch["pixel"],
                        args.latent_mode,
                    )
                    losses = _compute_losses(
                        recon,
                        target,
                        sequence_count,
                        num_frames,
                        args,
                        lpips_model,
                    )
                accelerator.backward(losses["loss"])
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if not accelerator.sync_gradients:
                continue
            global_step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{float(losses['loss'].detach()):.4f}")

            if global_step % args.log_steps == 0:
                accelerator.log(
                    {
                        "train/loss": float(losses["loss"].detach()),
                        "train/l1": float(losses["l1"].detach()),
                        "train/ssim": 1.0 - float(losses["ssim_loss"].detach()),
                        "train/lpips": float(losses["lpips"].detach()),
                        "train/temporal": float(losses["temporal"].detach()),
                        "train/lr": float(scheduler.get_last_lr()[0]),
                    },
                    step=global_step,
                )

            if global_step % args.validation_steps == 0 or global_step == args.max_train_steps:
                metrics = evaluate(model, val_loader, accelerator, args, lpips_model)
                accelerator.log(metrics, step=global_step)
                if accelerator.is_main_process:
                    print(f"step={global_step} validation={metrics}")
                if metrics["val/ssim"] > best_ssim:
                    best_ssim = metrics["val/ssim"]
                    if args.save_checkpoints:
                        _save_decoder(
                            accelerator,
                            model,
                            output_dir / "best_decoder.pt",
                            global_step,
                            args,
                            metrics,
                        )
                accelerator.wait_for_everyone()

            if args.save_checkpoints and global_step % args.checkpointing_steps == 0:
                _save_decoder(
                    accelerator,
                    model,
                    output_dir / f"decoder-{global_step}.pt",
                    global_step,
                    args,
                )
                accelerator.wait_for_everyone()

            if global_step >= args.max_train_steps:
                break

    progress.close()
    if args.save_checkpoints:
        _save_decoder(
            accelerator,
            model,
            output_dir / "last_decoder.pt",
            global_step,
            args,
        )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process and args.save_full_vae:
        full_vae_dir = output_dir / "vae"
        accelerator.unwrap_model(model).vae.save_pretrained(full_vae_dir)
        print(f"Saved full fine-tuned VAE to {full_vae_dir}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
