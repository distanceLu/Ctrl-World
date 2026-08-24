#!/usr/bin/env python3
from __future__ import annotations

'''
example(从libero state 开始训练 重新训练action encoder)
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 --module ctrl_world.scripts.train_wm_accerl_pt --accerl_dataset_dir /mnt/data/lcx3/AcceRL/tests_dsj/dataset_episode --svd_model_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model --clip_model_path /mnt/data/lcx3/checkpoint/ctrl_world/clip/clip_model --ckpt_path /mnt/data/lcx3/Ctrl-World/model_ckpt/libero_spatial/2026-07-03T16-55-44_libero_spatial/checkpoint-100000.pt --drop_action_encoder --condition_mode action --num_cams 2 --num_history 6 --num_frames 5 --height 192 --width 320 --skip_choices 1 --skip_his_multiplier 1 --skip_his_zero_prob 0 --train_batch_size 2 --learning_rate 1e-6 --max_train_steps 10000 --checkpointing_steps 2000 --validation_steps 1000 --tag delta_action_retrain_encoder
'''
'''
加载微调过的vae decoder
CUDA_VISIBLE_DEVICES=2,3 \
  MPLCONFIGDIR=/tmp/ctrlworld-matplotlib \
  accelerate launch \
    --num_processes 2 \
    --main_process_port 29517 \
    --module ctrl_world.scripts.train_wm_accerl_pt \
    --accerl_dataset_dir /mnt/data/lcx3/AcceRL/tests_dsj/dataset_episode \
    --svd_model_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model \
    --clip_model_path /mnt/data/lcx3/checkpoint/ctrl_world/clip/clip_model \
    --ckpt_path /mnt/data/lcx3/Ctrl-World/model_ckpt/libero_spatial/2026-07-03T16-55-44_libero_spatial/checkpoint-100000.pt \
    --vae_decoder_checkpoint /mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/deterministic_full/best_decoder.pt \
    --drop_action_encoder \
    --condition_mode action \
    --normalize_condition bounds \
    --num_cams 2 \
    --height 192 \
    --width 320 \
    --num_history 6 \
    --num_frames 5 \
    --down_sample 1 \
    --skip_choices 1 \
    --skip_his_multiplier 1 \
    --skip_his_zero_prob 0 \
    --val_ratio 0.1 \
    --split_seed 7 \
    --train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --num_workers 2 \
    --episode_cache_size 1 \
    --mixed_precision bf16 \
    --learning_rate 1e-6 \
    --max_train_steps 100000 \
    --log_steps 100 \
    --validation_steps 2000 \
    --validation_loss_batches 10 \
    --video_num 1 \
    --checkpointing_steps 10000 \
    --save_best_val_checkpoint \
    --eval_metrics ssim,lpips,psnr \
    --log_backend tensorboard \
    --tag libero_spatial
'''
'''
用上次一最好的模型加载微调过的decoder
MPLCONFIGDIR=/tmp/ctrlworld-matplotlib CUDA_VISIBLE_DEVICES=2,3 accelerate launch --num_processes 2 --main_process_port 29517 --module ctrl_world.scripts.train_wm_accerl_pt --accerl_dataset_dir /mnt/data/lcx3/AcceRL/test/dataset_episode --svd_model_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model --clip_model_path /mnt/data/lcx3/checkpoint/ctrl_world/clip/clip_model --ckpt_path /mnt/data/lcx3/Ctrl-World/model_ckpt/libero_spatial/2026-07-21T16-40-56_libero_vla_delta_finetune/best_val_loss.pt --vae_decoder_checkpoint /mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/deterministic_full_stage2/best_decoder.pt --keep_action_encoder --condition_mode action --normalize_condition bounds --stat_output_path /mnt/data/lcx3/Ctrl-World/model_ckpt/libero_spatial/2026-07-21T16-40-56_libero_vla_delta_finetune/condition_stat.json --num_cams 2 --height 192 --width 320 --num_history 6 --num_frames 5 --down_sample 1 --skip_choices 1 --skip_his_multiplier 1 --skip_his_zero_prob 0 --val_ratio 0.1 --split_seed 7 --train_batch_size 4 --gradient_accumulation_steps 1 --num_workers 2 --episode_cache_size 1 --mixed_precision bf16 --learning_rate 5e-7 --max_train_steps 50000 --log_steps 100 --validation_steps 1000 --validation_loss_batches 10 --video_num 1 --checkpointing_steps 1000 --save_best_val_checkpoint --eval_metrics ssim,lpips,psnr --log_backend tensorboard --tag libero_spatial
'''
"""
Train Ctrl-World directly from AcceRL LIBERO rollout .pt episodes.

Expected sample keys from AcceRL:
  video: [T, H, W, 3] uint8, agentview
  wrist_video: [T, H, W, 3] uint8, wrist camera
  actions_continuous: [T, 7] float32
  mask: [T] bool
  instruction: str

This script intentionally does not modify ctrl_world/scripts/train_wm.py.
"""

import argparse
import datetime
import json
import math
import os
import random
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import einops
import mediapy
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from tqdm.auto import tqdm

from ctrl_world.config import wm_args
from ctrl_world.models.ctrl_world import CrtlWorld
from ctrl_world.models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline
from ctrl_world.scripts.train_wm import (
    ValidationMetricsEvaluator,
    _overlay_row_labels,
    ensure_tracker_dependencies,
    evaluate_validation_loss,
    resolve_log_trackers,
)


BASE_REQUIRED_KEYS = ("video", "actions_continuous", "mask", "instruction")


def _required_keys(condition_mode: str, num_cams: int) -> Tuple[str, ...]:
    keys = BASE_REQUIRED_KEYS
    if num_cams == 2:
        keys += ("wrist_video",)
    if condition_mode in {"proprio", "action_proprio"}:
        keys += ("proprio",)
    return keys


def _none_if_requested(value: Optional[str]) -> Optional[str]:
    if isinstance(value, str) and value.lower() in {"", "none", "null"}:
        return None
    return value


def _load_metadata_entries(dataset_dir: Path) -> List[Dict[str, Any]]:
    metadata_path = dataset_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"{metadata_path} is required because each training anchor needs frame_ids metadata."
        )
    with metadata_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    entries = payload["metadata"] if isinstance(payload, dict) and "metadata" in payload else payload
    if not isinstance(entries, list):
        raise ValueError(f"Unsupported metadata format: {metadata_path}")
    resolved = []
    for entry in entries:
        path = Path(entry["path"])
        if not path.is_absolute():
            path = dataset_dir / path
        elif not path.exists():
            relocated_path = dataset_dir / path.name
            if relocated_path.exists():
                path = relocated_path
        resolved.append({**entry, "path": str(path)})
    return resolved


def _episode_key(entry: Dict[str, Any]) -> str:
    if "task_id" in entry and "episode" in entry:
        return f"task{entry['task_id']}_ep{entry['episode']}"
    name = Path(entry["path"]).name
    match = re.match(r"task(\d+)_ep(\d+)_", name)
    if match:
        return f"task{match.group(1)}_ep{match.group(2)}"
    return Path(entry["path"]).stem


def _split_by_episode(
    entries: Sequence[Dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(_episode_key(entry), []).append(entry)

    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_ratio))) if len(keys) > 1 and val_ratio > 0 else 0
    val_keys = set(keys[:n_val])

    train_entries: List[Dict[str, Any]] = []
    val_entries: List[Dict[str, Any]] = []
    for key in keys:
        target = val_entries if key in val_keys else train_entries
        target.extend(groups[key])

    if not train_entries and val_entries:
        train_entries, val_entries = val_entries, []
    return sorted(train_entries, key=lambda e: e["path"]), sorted(val_entries, key=lambda e: e["path"])


def _valid_indices(mask: Any) -> np.ndarray:
    mask_np = np.asarray(mask).astype(bool)
    return np.flatnonzero(mask_np)


def _condition_from_sample(sample: Dict[str, Any], condition_mode: str) -> np.ndarray:
    if condition_mode == "action":
        return np.asarray(sample["actions_continuous"], dtype=np.float32)
    if condition_mode == "proprio":
        return np.asarray(sample["proprio"], dtype=np.float32)
    if condition_mode == "action_proprio":
        action = np.asarray(sample["actions_continuous"], dtype=np.float32)
        proprio = np.asarray(sample["proprio"], dtype=np.float32)
        return np.concatenate([action, proprio], axis=-1)
    raise ValueError(f"Unsupported condition_mode: {condition_mode}")


def _normalize_bound(
    data: np.ndarray,
    data_min: np.ndarray,
    data_max: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    normalized = 2.0 * (data - data_min) / (data_max - data_min + eps) - 1.0
    return np.clip(normalized, -1.0, 1.0)


class AcceRLCtrlWorld(CrtlWorld):
    """Encode each camera independently before stacking latent views."""

    def encode_pixels_to_latents(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.ndim == 5:
            return super().encode_pixels_to_latents(pixels)
        if pixels.ndim != 6:
            raise ValueError(
                "Expected pixels shaped [B,F,C,H,W] or [B,F,M,C,H,W], "
                f"got {tuple(pixels.shape)}"
            )

        batch_size, num_frames, num_cams, channels, height, width = pixels.shape
        flat_views = pixels.reshape(batch_size * num_frames * num_cams, 1, channels, height, width)
        flat_latents = super().encode_pixels_to_latents(flat_views)[:, 0]#这里是变成了float16
        view_latents = flat_latents.reshape(
            batch_size,
            num_frames,
            num_cams,
            *flat_latents.shape[1:],
        )
        return einops.rearrange(view_latents, "b f m c h w -> b f c (m h) w")


class AcceRLWindowDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        args: Any,
        mode: str,
        entries: Sequence[Dict[str, Any]],
        norm_stats: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        super().__init__()
        self.args = args
        self.mode = mode
        self.total_frames = int(args.num_history + args.num_frames)
        self.num_cams = int(args.num_cams)
        self.condition_mode = str(args.condition_mode)
        self.normalize_condition = str(args.normalize_condition)
        self.height = int(args.height)
        self.width = int(args.width)
        self.skip_choices = tuple(int(x) for x in args.skip_choices)
        self.skip_his_multiplier = int(args.skip_his_multiplier)
        self.skip_his_zero_prob = float(args.skip_his_zero_prob)
        self.episode_cache_size = max(0, int(getattr(args, "episode_cache_size", 2)))
        self._episode_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()

        if self.num_cams not in {1, 2}:
            raise ValueError("AcceRL rollout samples currently provide 1 or 2 RGB views; set --num_cams 1 or 2.")
        if int(getattr(args, "down_sample", 1)) != 1:
            raise ValueError("AcceRL episode video/actions are synchronized; --down_sample must be 1.")
        if self.condition_mode in {"action", "action_proprio"}:
            delta_sampling_is_aligned = (
                set(self.skip_choices) == {1}
                and self.skip_his_multiplier == 1
                and self.skip_his_zero_prob == 0.0
            )
            if not delta_sampling_is_aligned:
                raise ValueError(
                    "Single-step delta actions require frame-aligned sampling: use "
                    "--skip_choices 1 --skip_his_multiplier 1 --skip_his_zero_prob 0. "
                    "For larger skips, interval actions must be composed first."
                )

        self.entries = self._filter_entries(entries)
        if not self.entries:
            raise ValueError(f"No usable {mode} samples found.")

        self.norm_stats = norm_stats
        if self.normalize_condition == "bounds" and self.norm_stats is None:
            self.norm_stats = self._compute_norm_stats()

    def _filter_entries(self, entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        filtered = []
        for entry in entries:
            if int(entry.get("valid_frames", 1)) < 1:
                continue
            if "frame_ids" not in entry:
                # Full-episode AcceRL metadata mirrors Ctrl-World sample json:
                # every training item is an episode path plus frame_ids=[frame_now].
                continue
            path = Path(entry["path"])
            if path.exists():
                filtered.append(entry)
        max_samples = getattr(self.args, "max_samples", None)
        if max_samples is not None and max_samples > 0:
            filtered = filtered[: int(max_samples)]
        return filtered

    def _load_sample(self, path: str) -> Dict[str, Any]:
        if path in self._episode_cache:
            sample = self._episode_cache.pop(path)
            self._episode_cache[path] = sample
            return sample

        sample = torch.load(path, map_location="cpu", weights_only=False)
        missing = [k for k in _required_keys(self.condition_mode, self.num_cams) if k not in sample]
        if missing:
            raise KeyError(f"{path} is not a new AcceRL Ctrl-World sample; missing keys: {missing}")
        mask_len = int(np.asarray(sample["mask"]).shape[0])
        condition_len = int(_condition_from_sample(sample, self.condition_mode).shape[0])
        view_keys = ["video"] + (["wrist_video"] if self.num_cams == 2 else [])
        lengths = {"mask": mask_len, "condition": condition_len}
        lengths.update({key: int(np.asarray(sample[key]).shape[0]) for key in view_keys})
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{path} has inconsistent sequence lengths: {lengths}")

        if self.episode_cache_size > 0:
            self._episode_cache[path] = sample
            while len(self._episode_cache) > self.episode_cache_size:
                self._episode_cache.popitem(last=False)
        return sample

    def _compute_norm_stats(self) -> Dict[str, np.ndarray]:
        values = []
        paths = sorted({entry["path"] for entry in self.entries})
        for path in tqdm(paths, desc=f"Scanning {self.mode} condition stats"):
            sample = self._load_sample(path)
            valid = _valid_indices(sample["mask"])
            if self.condition_mode in {"action", "action_proprio"}:
                # actions_continuous[0] is synthetic padding for the reset frame.
                valid = valid[valid != 0]
            if valid.size < 1:
                continue
            values.append(_condition_from_sample(sample, self.condition_mode)[valid])
        if not values:
            raise ValueError("Cannot compute condition normalization stats from empty sample set.")
        data = np.concatenate(values, axis=0).astype(np.float32)
        return {
            "p01": np.percentile(data, 1, axis=0).astype(np.float32),
            "p99": np.percentile(data, 99, axis=0).astype(np.float32),
        }

    def save_norm_stats(self, path: str) -> None:
        if self.norm_stats is None:
            return
        payload = {
            "condition_mode": self.condition_mode,
            "normalize_condition": self.normalize_condition,
            "skip_choices": list(self.skip_choices),
            "skip_his_multiplier": self.skip_his_multiplier,
            "skip_his_zero_prob": self.skip_his_zero_prob,
            "condition_p01": self.norm_stats["p01"].tolist(),
            "condition_p99": self.norm_stats["p99"].tolist(),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp_path = f"{path}.tmp-{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)

    def __len__(self) -> int:
        return len(self.entries)

    def _sample_indices(self, entry: Dict[str, Any], sample: Dict[str, Any], valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Sample frame-aligned image and condition indices."""
        if valid.size < 1:
            raise ValueError("Cannot sample from an empty valid frame set.")
        frame_ids = entry.get("frame_ids")
        if not frame_ids:
            raise KeyError(f"Missing frame_ids in metadata entry for {entry.get('path')}")

        skip = self.skip_choices[0] if self.mode == "val" else random.choice(self.skip_choices)
        skip_his = int(skip * self.skip_his_multiplier)
        if self.mode != "val" and random.random() < self.skip_his_zero_prob:
            skip_his = 0

        condition_len = int(_condition_from_sample(sample, self.condition_mode).shape[0])
        if condition_len < 1:
            raise ValueError(f"Empty condition sequence in {entry.get('path')}")
        frame_now_abs = int(frame_ids[0])
        anchor_positions = np.flatnonzero(valid == frame_now_abs)
        if anchor_positions.size != 1:
            raise ValueError(
                f"Anchor frame {frame_now_abs} is not a unique valid frame in {entry.get('path')}"
            )
        frame_now = int(anchor_positions[0])
        rgb_positions = []
        for i in range(int(self.args.num_history), 0, -1):
            rgb_positions.append(int(frame_now - i * skip_his))
        rgb_positions.append(frame_now)
        for i in range(1, int(self.args.num_frames)):
            rgb_positions.append(int(frame_now + i * skip))
        rgb_positions = np.clip(np.asarray(rgb_positions, dtype=np.int64), 0, valid.size - 1)
        absolute_ids = valid[rgb_positions]
        condition_ids = np.clip(absolute_ids, 0, condition_len - 1)
        return absolute_ids, condition_ids

    def _prepare_pixels(self, sample: Dict[str, Any], idx: np.ndarray) -> torch.Tensor:
        videos = [np.asarray(sample["video"])[idx]]
        if self.num_cams == 2:
            videos.append(np.asarray(sample["wrist_video"])[idx])

        cams = []
        for video in videos:
            x = torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2).float()
            x = x / 255.0 * 2.0 - 1.0
            if x.shape[-2:] != (self.height, self.width):
                x = F.interpolate(x, size=(self.height, self.width), mode="bilinear", align_corners=False)
            cams.append(x)
        return torch.stack(cams, dim=1)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        entry = self.entries[index]
        sample = self._load_sample(entry["path"])
        valid = _valid_indices(sample["mask"])
        rgb_idx, state_idx = self._sample_indices(entry, sample, valid)

        condition = _condition_from_sample(sample, self.condition_mode)[state_idx]
        if condition.shape != (self.total_frames, int(self.args.action_dim)):
            raise ValueError(
                f"Expected condition shape {(self.total_frames, int(self.args.action_dim))}, "
                f"got {condition.shape}. Check --condition_mode/--action_dim."
            )
        if self.normalize_condition == "bounds":
            assert self.norm_stats is not None
            condition = _normalize_bound(condition, self.norm_stats["p01"], self.norm_stats["p99"])

        return {
            "pixel": self._prepare_pixels(sample, rgb_idx),
            "action": torch.from_numpy(condition.astype(np.float32)),
            "text": str(sample.get("instruction", "")),
            "path": entry["path"],
        }


def _load_checkpoint_flexible(
    model: CrtlWorld,
    ckpt_path: Optional[str],
    drop_action_encoder: bool,
    allow_partial_checkpoint: bool,
) -> None:
    if ckpt_path is None:
        return
    print(f"Loading checkpoint from {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model_state = model.state_dict()
    loadable = {}
    skipped = []
    for key, value in state_dict.items():
        clean_key = key.removeprefix("module.")
        if drop_action_encoder and clean_key.startswith("action_encoder."):
            skipped.append(clean_key)
            continue
        if clean_key in model_state and tuple(model_state[clean_key].shape) == tuple(value.shape):
            loadable[clean_key] = value
        else:
            skipped.append(clean_key)

    missing, unexpected = model.load_state_dict(loadable, strict=False)
    print(f"Loaded {len(loadable)} tensors; skipped {len(skipped)} tensors.")
    if skipped:
        print("First skipped keys:", skipped[:12])
    if missing:
        print("First missing keys:", list(missing)[:12])
    if unexpected:
        print("Unexpected keys:", list(unexpected)[:12])

    expected_prefixes = ("action_encoder.",) if drop_action_encoder else ()
    bad_skipped = [key for key in skipped if not key.startswith(expected_prefixes)]
    bad_missing = [key for key in missing if not key.startswith(expected_prefixes)]
    if not allow_partial_checkpoint and (bad_skipped or bad_missing or unexpected):
        raise RuntimeError(
            "Checkpoint is not fully compatible outside the intentionally dropped action encoder. "
            f"skipped={bad_skipped[:12]}, missing={bad_missing[:12]}, "
            f"unexpected={list(unexpected)[:12]}. "
            "Pass --allow_partial_checkpoint only if this mismatch is intentional."
        )


def _load_vae_decoder_checkpoint(model: CrtlWorld, checkpoint_path: Optional[str]) -> None:
    if checkpoint_path is None:
        return
    print(f"Loading VAE decoder checkpoint from {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "decoder" not in payload:
        raise ValueError(f"{checkpoint_path} is not a decoder checkpoint with key 'decoder'.")
    model.vae.decoder.load_state_dict(payload["decoder"], strict=True)


def _load_norm_stats(path: str, condition_mode: str) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("condition_mode") != condition_mode:
        raise ValueError(
            f"Condition stats at {path} were computed for {payload.get('condition_mode')!r}, "
            f"not {condition_mode!r}."
        )
    return {
        "p01": np.asarray(payload["condition_p01"], dtype=np.float32),
        "p99": np.asarray(payload["condition_p99"], dtype=np.float32),
    }


def _resolve_norm_stats(
    args: Any,
    accelerator: Accelerator,
    train_entries: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, np.ndarray]]:
    """Compute/load bounds stats on rank0 and broadcast to all ranks.

    Avoids a multi-process race on reading ``condition_stat.json`` from disk
    immediately after the main process writes it.
    """
    if args.normalize_condition != "bounds":
        return None
    if not args.stat_output_path:
        raise ValueError("--stat_output_path is required when --normalize_condition=bounds")

    stat_path = Path(args.stat_output_path)
    if not stat_path.is_absolute():
        # Keep all ranks on the same absolute path regardless of launcher cwd.
        stat_path = (Path.cwd() / stat_path).resolve()
        args.stat_output_path = str(stat_path)

    action_dim = int(args.action_dim)
    p01 = torch.zeros(action_dim, dtype=torch.float32, device=accelerator.device)
    p99 = torch.zeros(action_dim, dtype=torch.float32, device=accelerator.device)

    if accelerator.is_main_process:
        if stat_path.exists():
            loaded = _load_norm_stats(str(stat_path), args.condition_mode)
            p01.copy_(torch.as_tensor(loaded["p01"], dtype=torch.float32))
            p99.copy_(torch.as_tensor(loaded["p99"], dtype=torch.float32))
            print(f"Loaded condition stats from {stat_path}")
        else:
            stats_dataset = AcceRLWindowDataset(args, mode="train", entries=train_entries)
            assert stats_dataset.norm_stats is not None
            stats_dataset.save_norm_stats(str(stat_path))
            p01.copy_(torch.as_tensor(stats_dataset.norm_stats["p01"], dtype=torch.float32))
            p99.copy_(torch.as_tensor(stats_dataset.norm_stats["p99"], dtype=torch.float32))
            print(f"Wrote condition stats to {stat_path}")
            del stats_dataset

    if accelerator.num_processes > 1:
        torch.distributed.broadcast(p01, src=0)
        torch.distributed.broadcast(p99, src=0)
    accelerator.wait_for_everyone()

    return {
        "p01": p01.detach().cpu().numpy().astype(np.float32),
        "p99": p99.detach().cpu().numpy().astype(np.float32),
    }


def _make_dataloaders(
    args: Any,
    accelerator: Accelerator,
) -> Tuple[AcceRLWindowDataset, AcceRLWindowDataset, Any, Any]:
    dataset_dir = Path(args.accerl_dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"AcceRL dataset directory not found: {dataset_dir}")
    entries = _load_metadata_entries(dataset_dir)
    if not entries:
        raise ValueError(f"No metadata entries or .pt episodes found under {dataset_dir}")
    train_entries, val_entries = _split_by_episode(entries, args.val_ratio, args.split_seed)
    if not val_entries:
        raise ValueError(
            "Episode split produced no validation data. Use a positive --val_ratio "
            "with at least two episodes; training data will not be reused for validation."
        )

    norm_stats = _resolve_norm_stats(args, accelerator, train_entries)

    train_dataset = AcceRLWindowDataset(
        args,
        mode="train",
        entries=train_entries,
        norm_stats=norm_stats,
    )
    val_dataset = AcceRLWindowDataset(
        args,
        mode="val",
        entries=val_entries,
        norm_stats=norm_stats,
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.train_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    return train_dataset, val_dataset, train_dataloader, val_dataloader


def _decode_latents(pipeline: Any, latents: torch.Tensor, decode_chunk_size: int) -> torch.Tensor:
    if latents.shape[2] == 3:
        return latents
    sequence_count, frame_num = latents.shape[:2]
    # AutoencoderKLTemporalDecoder mixes along time. Never let a decode chunk
    # cross a camera/sample boundary: flatten complete [N,T] sequences only and
    # always pass their real T as num_frames.
    sequences_per_chunk = max(1, int(decode_chunk_size) // int(frame_num))
    decoded = []
    for i in range(0, sequence_count, sequences_per_chunk):
        sequence_chunk = latents[i : i + sequences_per_chunk]
        flat_chunk = sequence_chunk.flatten(0, 1) / pipeline.vae.config.scaling_factor
        decoded_chunk = pipeline.vae.decode(flat_chunk, num_frames=frame_num).sample
        decoded.append(
            decoded_chunk.reshape(
                sequence_chunk.shape[0],
                frame_num,
                *decoded_chunk.shape[1:],
            )
        )
    return torch.cat(decoded, dim=0)


def validate_video_generation_accerl(
    model: Any,
    val_dataset: AcceRLWindowDataset,
    args: Any,
    train_steps: int,
    videos_dir: str,
    sample_id: int,
    accelerator: Accelerator,
    metric_evaluator: Optional[ValidationMetricsEvaluator] = None,
) -> Dict[str, float]:
    if len(val_dataset) == 0:
        return {}

    device = accelerator.device
    wrapped = model.module if accelerator.num_processes > 1 else model
    pipeline = wrapped.pipeline
    num_cams = int(args.num_cams)
    per_video = max(1, min(2, len(val_dataset)))
    start = (sample_id * per_video) % len(val_dataset)
    indices = [(start + i) % len(val_dataset) for i in range(per_video)]
    batch_list = [val_dataset[i] for i in indices]

    pixels = torch.stack([item["pixel"] for item in batch_list], dim=0).to(device, non_blocking=True)
    video_gt = wrapped.encode_pixels_to_latents(pixels)
    text = [item["text"] for item in batch_list]
    actions = torch.stack([item["action"] for item in batch_list], dim=0).to(device, non_blocking=True)

    his_latent_gt = video_gt[:, : args.num_history]
    future_latent_gt = video_gt[:, args.num_history :]
    current_latent = future_latent_gt[:, 0]
    expected_h = int(num_cams * (args.height // 8))
    expected_w = int(args.width // 8)
    assert current_latent.shape[1:] == (4, expected_h, expected_w)
    assert actions.shape[1:] == (int(args.num_frames + args.num_history), args.action_dim)

    with torch.no_grad():
        action_latent = wrapped.action_encoder(
            actions,
            text,
            wrapped.tokenizer,
            wrapped.text_encoder,
            args.frame_level_cond,
        )
        _, pred_latents = CtrlWorldDiffusionPipeline.__call__(
            pipeline,
            image=current_latent,
            text=action_latent,
            width=args.width,
            height=int(num_cams * args.height),
            num_frames=args.num_frames,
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
        )

    pred_latents = einops.rearrange(pred_latents, "b f c (m h) w -> (b m) f c h w", m=num_cams)
    video_pred_dec = _decode_latents(pipeline, pred_latents, args.decode_chunk_size)

    # Evaluate against the original dataset pixels, not a VAE reconstruction of
    # the GT. This makes val/* directly comparable to the raw-pixel VAE ceiling.
    video_gt_raw = einops.rearrange(pixels, "b f m c h w -> (b m) f c h w")
    metric_gt_raw = video_gt_raw[:, args.num_history : args.num_history + args.num_frames]
    if metric_gt_raw.shape != video_pred_dec.shape:
        raise ValueError(
            "Raw GT and decoded prediction are not aligned: "
            f"{tuple(metric_gt_raw.shape)} vs {tuple(video_pred_dec.shape)}"
        )
    metric_gt_raw_01 = (metric_gt_raw / 2.0 + 0.5).clamp(0, 1)
    metric_pred_01 = (video_pred_dec / 2.0 + 0.5).clamp(0, 1)

    metrics = {}
    if metric_evaluator is not None:
        metrics = metric_evaluator.compute(
            metric_gt_raw_01,
            metric_pred_01,
        )
        metrics.update(
            metric_evaluator.compute_per_horizon(
                metric_gt_raw_01,
                metric_pred_01,
            )
        )

    # NumPy has no bfloat16 dtype. Validation runs under Accelerator.autocast(),
    # so predicted videos must be converted to fp32 before moving them to NumPy.
    gt_np = (
        ((video_gt_raw / 2.0 + 0.5).clamp(0, 1) * 255)
        .detach()
        .float()
        .cpu()
        .numpy()
    )
    pred_np = (
        ((video_pred_dec / 2.0 + 0.5).clamp(0, 1) * 255)
        .detach()
        .float()
        .cpu()
        .numpy()
    )
    gt_np = gt_np.transpose(0, 1, 3, 4, 2).astype(np.uint8)
    pred_np = pred_np.transpose(0, 1, 3, 4, 2).astype(np.uint8)
    pred_np = np.concatenate([gt_np[:, : args.num_history], pred_np], axis=1)
    video = np.concatenate([gt_np, pred_np], axis=-3)
    video = np.concatenate([v for v in video], axis=-2).astype(np.uint8)
    if bool(getattr(args, "label_video_rows", True)):
        video = _overlay_row_labels(video, "TARGET (GT)", "PRED (GT HISTORY + FUTURE)")

    out_dir = Path(videos_dir) / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(str(out_dir / f"train_steps_{train_steps}_{sample_id}.mp4"), video, fps=2)
    return metrics


def main(args: Any) -> None:
    logger = get_logger(__name__, log_level="INFO")
    trackers = resolve_log_trackers(args.log_backend)
    ensure_tracker_dependencies(trackers)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=trackers if trackers else None,
        project_dir=args.output_dir,
    )

    model = AcceRLCtrlWorld(args)#到这里全是float32
    _load_checkpoint_flexible(
        model,
        args.ckpt_path,
        args.drop_action_encoder,
        args.allow_partial_checkpoint,
    )
    _load_vae_decoder_checkpoint(model, args.vae_decoder_checkpoint)
    model.to(accelerator.device)
    model.train()
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("No trainable parameters remain after applying the freeze configuration.")
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate)

    # Ensure output dir exists before any rank writes condition_stat.json under it.
    os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        if trackers:
            # TensorBoard writes an extra event file in a timestamped subdir when
            # hparams/config are logged. Keep pure TensorBoard runs to scalar logs.
            tracker_config = {"script": "train_wm_accerl_pt"} if "wandb" in trackers else None
            accelerator.init_trackers(args.wandb_project_name, config=tracker_config)
        print(f"Output dir: {args.output_dir}")
        print(f"Condition mode: {args.condition_mode}, action_dim={args.action_dim}")
        print(f"Trainable parameters: {sum(p.numel() for p in trainable_parameters):,}")

    train_dataset, val_dataset, train_dataloader, val_dataloader = _make_dataloaders(args, accelerator)
    model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader
    )

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    updates_per_epoch = max(1, math.ceil(len(train_dataloader) / args.gradient_accumulation_steps))
    num_train_epochs = math.ceil(args.max_train_steps / updates_per_epoch)
    logger.info("***** Running AcceRL-PT Ctrl-World training *****")
    logger.info(f"  Train samples = {len(train_dataset)}")
    logger.info(f"  Val samples = {len(val_dataset)}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    logger.info(f"  Total train batch size = {total_batch_size}")

    global_step = 0
    train_loss = 0.0
    train_grad_norm_sum = 0.0
    train_grad_clip_ratio_sum = 0.0
    grad_log_count = 0
    log_interval_start_time = time.perf_counter()
    best_val_loss = None
    progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")
    metric_evaluator = ValidationMetricsEvaluator(args, accelerator.device, logger) if accelerator.is_main_process else None

    for _epoch in range(num_train_epochs):
        for _step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss_gen, _ = model(batch)
                avg_loss = accelerator.gather(loss_gen.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps
                accelerator.backward(loss_gen)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    grad_norm_value = float(grad_norm)
                    train_grad_norm_sum += grad_norm_value
                    if args.max_grad_norm > 0:
                        train_grad_clip_ratio_sum += grad_norm_value / args.max_grad_norm
                    grad_log_count += 1
                optimizer.step()
                optimizer.zero_grad()

            if not accelerator.sync_gradients:
                continue

            progress_bar.update(1)
            global_step += 1

            if global_step % args.log_steps == 0:
                elapsed = time.perf_counter() - log_interval_start_time
                metrics = {
                    "train/loss": train_loss / args.log_steps,
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "train/samples_per_sec": (args.log_steps * total_batch_size) / max(elapsed, 1e-6),
                }
                if grad_log_count > 0:
                    metrics["train/grad_norm"] = train_grad_norm_sum / grad_log_count
                    metrics["train/grad_clip_ratio"] = train_grad_clip_ratio_sum / grad_log_count
                progress_bar.set_postfix({"loss": metrics["train/loss"]})
                if trackers:
                    accelerator.log(metrics, step=global_step)
                train_loss = 0.0
                train_grad_norm_sum = 0.0
                train_grad_clip_ratio_sum = 0.0
                grad_log_count = 0
                log_interval_start_time = time.perf_counter()

            if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}.pt")
                torch.save(accelerator.unwrap_model(model).state_dict(), save_path)
                logger.info(f"Saved checkpoint to {save_path}")

            if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                val_loss = evaluate_validation_loss(
                    model,
                    val_dataloader,
                    args,
                    accelerator,
                    args.validation_loss_batches,
                )
                model.train()
                if val_loss is not None and trackers:
                    accelerator.log({"val/loss": val_loss}, step=global_step)
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    if val_loss is not None and args.save_best_val_checkpoint:
                        if best_val_loss is None or val_loss < best_val_loss:
                            best_val_loss = val_loss
                            save_path = os.path.join(args.output_dir, "best_val_loss.pt")
                            torch.save(accelerator.unwrap_model(model).state_dict(), save_path)
                            logger.info(f"Saved best val checkpoint to {save_path}")
                    if args.video_num > 0:
                        model.eval()
                        with accelerator.autocast():
                            metrics_all = []
                            for sample_id in range(args.video_num):
                                metrics = validate_video_generation_accerl(
                                    model,
                                    val_dataset,
                                    args,
                                    global_step,
                                    args.output_dir,
                                    sample_id,
                                    accelerator,
                                    metric_evaluator=metric_evaluator,
                                )
                                if metrics:
                                    metrics_all.append(metrics)
                        model.train()
                        if trackers and metrics_all:
                            agg = {
                                key: float(np.mean([m[key] for m in metrics_all if key in m]))
                                for key in metrics_all[0].keys()
                            }
                            accelerator.log(agg, step=global_step)
                accelerator.wait_for_everyone()

            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break


def parse_args() -> Any:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--accerl_dataset_dir",
        type=str,
        default="/mnt/data/lcx3/AcceRL/tests_dsj/dataset_episode",
    )
    parser.add_argument("--condition_mode", type=str, choices=["action", "proprio", "action_proprio"], default="action")
    parser.add_argument("--normalize_condition", type=str, choices=["bounds", "none"], default="bounds")
    parser.add_argument(
        "--skip_choices",
        type=str,
        default="1",
        help="Comma-separated future skip choices. Single-step delta actions require 1.",
    )
    parser.add_argument(
        "--skip_his_multiplier",
        type=int,
        default=1,
        help="History stride multiplier. Single-step delta actions require 1.",
    )
    parser.add_argument(
        "--skip_his_zero_prob",
        type=float,
        default=0.0,
        help="Probability of setting skip_his to 0. Single-step delta actions require 0.",
    )
    parser.add_argument("--stat_output_path", type=str, default=None)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--split_seed", type=int, default=7)
    parser.add_argument("--max_samples", type=int, default=None)
    action_encoder_group = parser.add_mutually_exclusive_group()
    action_encoder_group.add_argument(
        "--drop_action_encoder",
        dest="drop_action_encoder",
        action="store_true",
        help="Do not load action_encoder weights from the checkpoint (default).",
    )
    action_encoder_group.add_argument(
        "--keep_action_encoder",
        dest="drop_action_encoder",
        action="store_false",
        help="Reuse checkpoint action_encoder weights only when condition semantics match.",
    )
    parser.set_defaults(drop_action_encoder=True)
    parser.add_argument("--allow_partial_checkpoint", action="store_true")
    parser.add_argument(
        "--episode_cache_size",
        type=int,
        default=2,
        help="Maximum full episodes cached per DataLoader worker.",
    )

    parser.add_argument("--svd_model_path", type=str, default=None)
    parser.add_argument("--clip_model_path", type=str, default=None)
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--vae_decoder_checkpoint", type=str, default=None)
    parser.add_argument("--num_cams", type=int, default=2)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_history", type=int, default=6)
    parser.add_argument("--num_frames", type=int, default=5)
    parser.add_argument(
        "--down_sample",
        type=int,
        default=1,
        help="Frame-to-action index multiplier. AcceRL episode .pt is synchronized, so default is 1.",
    )
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--checkpointing_steps", type=int, default=None)
    parser.add_argument("--validation_steps", type=int, default=None)
    parser.add_argument("--validation_loss_batches", type=int, default=None)
    parser.add_argument("--video_num", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--mixed_precision", type=str, default=None)
    parser.add_argument("--log_backend", type=str, choices=["tensorboard", "wandb", "both", "none"], default="tensorboard")
    parser.add_argument("--tag", type=str, default="accerl_libero_pt")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--wandb_project_name", type=str, default=None)
    parser.add_argument("--log_steps", type=int, default=100)
    parser.add_argument("--save_best_val_checkpoint", action="store_true")
    parser.add_argument("--label_video_rows", type=int, default=1)
    parser.add_argument("--eval_metrics", type=str, default="ssim,lpips,psnr,fid")
    parser.add_argument("--fid_max_frames", type=int, default=None)

    cli_args = parser.parse_args()
    cli_args.skip_choices = tuple(int(x) for x in str(cli_args.skip_choices).split(",") if x.strip())
    if not cli_args.skip_choices or any(x <= 0 for x in cli_args.skip_choices):
        raise ValueError("--skip_choices must contain at least one positive integer")
    if not 0.0 < cli_args.val_ratio < 1.0:
        raise ValueError("--val_ratio must be strictly between 0 and 1")

    args = wm_args()
    args.ckpt_path = None
    args.dataset_type = "accerl_pt"
    args.shuffle = True
    args.max_samples = None
    args.num_cams = 2
    args.height = 192
    args.width = 320
    args.num_history = 6
    args.num_frames = 5
    args.down_sample = 1
    args.train_batch_size = 2
    args.validation_steps = 500
    args.checkpointing_steps = 1000
    args.max_train_steps = 5000
    args.video_num = 1
    args.validation_loss_batches = 2
    args.wandb_project_name = "ctrl_world_accerl"
    args.output_dir = None
    args.skip_choices = (1,)
    args.skip_his_multiplier = 1
    args.skip_his_zero_prob = 0.0

    for key, value in vars(cli_args).items():
        if value is not None:
            setattr(args, key, value)

    args.ckpt_path = _none_if_requested(args.ckpt_path)
    args.svd_model_path = _none_if_requested(args.svd_model_path)
    args.clip_model_path = _none_if_requested(args.clip_model_path)
    if args.svd_model_path is None:
        raise ValueError("--svd_model_path is required")
    if args.clip_model_path is None:
        raise ValueError("--clip_model_path is required")

    if args.condition_mode == "action":
        args.action_dim = 7
    elif args.condition_mode == "proprio":
        args.action_dim = 8
    else:
        args.action_dim = 15

    if not getattr(args, "exp_name", None):
        now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        args.exp_name = f"{now}_{args.tag}"
    if not getattr(args, "output_dir", None):
        args.output_dir = os.path.join("model_ckpt", args.tag, args.exp_name)
    args.wandb_run_name = args.exp_name
    if not getattr(args, "stat_output_path", None):
        args.stat_output_path = os.path.join(args.output_dir, "condition_stat.json")
    return args


if __name__ == "__main__":
    main(parse_args())
