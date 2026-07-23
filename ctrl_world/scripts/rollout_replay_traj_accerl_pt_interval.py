#!/usr/bin/env python3
from __future__ import annotations
"""Replay Ctrl-World checkpoints trained with composed interval VLA actions."""
'''
example usage: CUDA_VISIBLE_DEVICES=0 /mnt/data/lcx3/envs/merged-env/bin/python scripts/rollout_replay_traj_accerl_pt_interval.py --accerl_dataset_dir /mnt/data/lcx3/AcceRL/tests_dsj/dataset_episode --svd_model_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model --clip_model_path /mnt/data/lcx3/checkpoint/ctrl_world/clip/clip_model --ckpt_path /mnt/data/lcx3/Ctrl-World/model_ckpt/libero_vla_delta_interval_finetune/2026-07-21T18-21-21_libero_vla_delta_interval_finetune/checkpoint-20000.pt --interval_skip 1 --start_idxs 28 --interact_num 11 --episode_ids task0_ep0_000000
'''
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ctrl_world.config import wm_args
from ctrl_world.models.ctrl_world import CrtlWorld
from ctrl_world.scripts import rollout_replay_traj_accerl_pt as replay
from ctrl_world.scripts.train_wm_accerl_pt_interval import IntervalActionDataset


def _resolve_interval_stat_path(path: Optional[str], ckpt_path: str, args: Any) -> Path:
    candidates = []
    if path:
        candidates.append(Path(path))
    candidates.append(Path(ckpt_path).resolve().parent / "condition_stat.json")
    stat_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if stat_path is None:
        raise FileNotFoundError(
            "The interval model must use its training condition_stat.json; "
            f"none of these paths exists: {[str(candidate) for candidate in candidates]}"
        )

    with stat_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if payload.get("condition_mode") != "action":
        raise ValueError(
            f"{stat_path} has condition_mode={payload.get('condition_mode')!r}, expected 'action'."
        )
    if payload.get("compose_interval_actions") is not True:
        raise ValueError(
            f"{stat_path} is not marked compose_interval_actions=true; "
            "do not use raw single-step action statistics for an interval model."
        )
    if "condition_p01" not in payload or "condition_p99" not in payload:
        raise KeyError(f"{stat_path} must contain condition_p01 and condition_p99")
    trained_skips = tuple(int(value) for value in payload.get("skip_choices", []))
    if trained_skips and int(args.interval_skip) not in trained_skips:
        raise ValueError(
            f"{stat_path} was trained with skip_choices={trained_skips}, "
            f"so --interval_skip {args.interval_skip} is unsupported."
        )
    trained_multiplier = payload.get("skip_his_multiplier")
    if trained_multiplier is not None and int(trained_multiplier) != int(args.skip_his_multiplier):
        raise ValueError(
            f"{stat_path} was trained with skip_his_multiplier={trained_multiplier}, "
            f"but replay requested {args.skip_his_multiplier}."
        )
    if args.collapse_history and float(payload.get("skip_his_zero_prob", 0.0)) <= 0.0:
        raise ValueError(
            f"{stat_path} was not trained with collapsed history "
            "(skip_his_zero_prob is zero)."
        )
    return stat_path


class IntervalReplayAgent(replay.AcceRLReplayAgent):
    """Replay agent with strict checkpoint and composed-stat validation."""

    def __init__(self, args: Any) -> None:
        self.args = args
        self.device = torch.device(
            args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = args.dtype
        self.model = CrtlWorld(args)

        state_dict = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device).to(self.dtype)
        self.model.eval()

        stat_path = _resolve_interval_stat_path(
            args.data_stat_path,
            args.ckpt_path,
            args,
        )
        self.condition_stats = replay._load_condition_stats(
            str(stat_path),
            args.ckpt_path,
            args.normalize_condition,
            Path(args.accerl_dataset_dir),
            Path(args.save_dir),
        )
        print(f"[interval replay] condition stats: {stat_path}")
        print("[interval replay] loaded world model")


def _episode_payload(entry: Dict[str, Any], num_cams: int) -> Tuple[Dict[str, Any], np.ndarray]:
    sample = torch.load(entry["path"], map_location="cpu", weights_only=False)
    required = ["video", "actions_continuous", "mask", "instruction"]
    if num_cams == 2:
        required.append("wrist_video")
    missing = [key for key in required if key not in sample]
    if missing:
        raise KeyError(f"{entry['path']} is missing required fields: {missing}")

    valid = replay._valid_indices(sample["mask"])
    actions = np.asarray(sample["actions_continuous"], dtype=np.float32)
    lengths = {
        "mask": int(np.asarray(sample["mask"]).shape[0]),
        "video": int(np.asarray(sample["video"]).shape[0]),
        "actions": int(actions.shape[0]),
    }
    if num_cams == 2:
        lengths["wrist_video"] = int(np.asarray(sample["wrist_video"]).shape[0])
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{entry['path']} has inconsistent sequence lengths: {lengths}")
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"Expected actions_continuous [T,7], got {actions.shape}")
    if valid.size < 1:
        raise ValueError(f"Episode has no valid frames: {entry['path']}")
    return sample, valid


def _window_positions(
    current_position: int,
    args: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    skip = int(args.interval_skip)
    history_stride = int(skip * args.skip_his_multiplier)
    if args.collapse_history:
        history_positions = np.full(int(args.num_history), current_position, dtype=np.int64)
    else:
        history_positions = np.asarray(
            [
                current_position - i * history_stride
                for i in range(int(args.num_history), 0, -1)
            ],
            dtype=np.int64,
        )

    future_positions = np.asarray(
        [
            current_position + i * skip
            for i in range(int(args.num_frames))
        ],
        dtype=np.int64,
    )
    end_positions = np.concatenate([history_positions, future_positions])

    start_positions = np.empty_like(end_positions)
    if args.collapse_history:
        start_positions[0] = current_position
    else:
        start_positions[0] = history_positions[0] - history_stride
    start_positions[1:] = end_positions[:-1]
    return history_positions, future_positions, start_positions


def _validate_positions(
    positions: np.ndarray,
    valid_size: int,
    label: str,
    entry: Dict[str, Any],
) -> None:
    if positions.size == 0:
        raise ValueError(f"{label} is empty")
    low = int(positions.min())
    high = int(positions.max())
    if low < 0 or high >= valid_size:
        raise ValueError(
            f"{Path(entry['path']).name}: {label} needs valid-position range "
            f"[{low}, {high}], but episode only has [0, {valid_size - 1}]. "
            "Choose a later --start_idxs, fewer --interact_num, or a longer episode."
        )


def _combined_latent(
    per_view_latents: Sequence[torch.Tensor],
    encoded_index: int,
) -> torch.Tensor:
    return torch.cat(
        [view[encoded_index] for view in per_view_latents],
        dim=1,
    ).unsqueeze(0)


def _compose_window_actions(
    actions: np.ndarray,
    valid: np.ndarray,
    end_positions: np.ndarray,
    start_positions: np.ndarray,
) -> np.ndarray:
    end_ids = valid[end_positions]
    start_ids = valid[start_positions]
    return np.stack(
        [
            IntervalActionDataset._compose_action_interval(
                actions,
                int(start_id),
                int(end_id),
            )
            for start_id, end_id in zip(start_ids, end_ids)
        ],
        axis=0,
    )


def _run_interval_replay(
    agent: IntervalReplayAgent,
    args: Any,
    entry: Dict[str, Any],
    start_position: int,
) -> None:
    sample, valid = _episode_payload(entry, int(args.num_cams))
    actions = np.asarray(sample["actions_continuous"], dtype=np.float32)
    skip = int(args.interval_skip)
    advance = int((args.pred_step - 1) * skip)

    initial_history, _, initial_starts = _window_positions(start_position, args)
    final_current = start_position + int((args.interact_num - 1) * advance)
    _, final_future, _ = _window_positions(final_current, args)
    required_positions = np.unique(
        np.concatenate(
            [
                initial_history,
                np.arange(
                    start_position,
                    int(final_future[-1]) + skip,
                    skip,
                    dtype=np.int64,
                ),
            ]
        )
    )
    _validate_positions(initial_starts, valid.size, "initial action intervals", entry)
    _validate_positions(required_positions, valid.size, "replay frames", entry)

    required_ids = valid[required_positions]
    _video_rgb, per_view_latents = replay._encode_video_views(
        agent.model,
        sample,
        required_ids,
        int(args.num_cams),
        int(args.height),
        int(args.width),
        agent.device,
        agent.dtype,
    )
    encoded_lookup = {
        int(position): encoded_index
        for encoded_index, position in enumerate(required_positions.tolist())
    }

    latent_by_position = {
        int(position): _combined_latent(per_view_latents, encoded_lookup[int(position)])
        for position in np.unique(np.append(initial_history, start_position))
    }
    video_to_save = []
    instruction = str(sample.get("instruction", ""))
    print("[interval replay] instruction:", instruction)

    for interact_id in range(int(args.interact_num)):
        current_position = start_position + interact_id * advance
        history_positions, future_positions, start_positions = _window_positions(
            current_position,
            args,
        )
        end_positions = np.concatenate([history_positions, future_positions])
        _validate_positions(start_positions, valid.size, "action intervals", entry)
        _validate_positions(end_positions, valid.size, "window frames", entry)

        missing_history = [
            int(position)
            for position in history_positions
            if int(position) not in latent_by_position
        ]
        if missing_history:
            raise RuntimeError(
                f"Autoregressive latent buffer is missing history positions {missing_history}. "
                "The interval replay requires skip_his_multiplier == pred_step - 1."
            )

        action_cond = _compose_window_actions(
            actions,
            valid,
            end_positions,
            start_positions,
        )
        his_cond = torch.cat(
            [latent_by_position[int(position)] for position in history_positions],
            dim=0,
        ).unsqueeze(0)
        current_latent = latent_by_position[current_position]
        video_latent_true = [
            torch.stack(
                [
                    view[encoded_lookup[int(position)]]
                    for position in future_positions
                ],
                dim=0,
            )
            for view in per_view_latents
        ]

        print(
            f"[interval replay] episode={Path(entry['path']).stem}, "
            f"interact={interact_id}/{args.interact_num}, "
            f"current_pos={current_position}, future_pos={future_positions.tolist()}"
        )
        videos_cat, _pred_rgb, pred_latents = agent.forward_wm(
            action_cond,
            video_latent_true,
            current_latent,
            his_cond,
            instruction,
        )

        for relative_index, position in enumerate(future_positions[1:], start=1):
            latent_by_position[int(position)] = torch.cat(
                [view[relative_index] for view in pred_latents],
                dim=1,
            ).unsqueeze(0)

        if interact_id == int(args.interact_num) - 1:
            video_to_save.append(videos_cat)
        else:
            video_to_save.append(videos_cat[: int(args.pred_step) - 1])

    replay._save_replay_video(
        args,
        entry,
        start_position,
        instruction,
        video_to_save,
    )


def _make_args() -> Any:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accerl_dataset_dir", type=str, required=True)
    parser.add_argument("--svd_model_path", type=str, required=True)
    parser.add_argument("--clip_model_path", type=str, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--data_stat_path", type=str, default=None)
    parser.add_argument("--normalize_condition", choices=["bounds"], default="bounds")
    parser.add_argument("--episode_ids", type=str, default=None)
    parser.add_argument("--max_episodes", type=int, default=3)
    parser.add_argument(
        "--start_idxs",
        type=str,
        default=None,
        help="Comma-separated positions in each episode's valid-frame sequence.",
    )
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"],
    )
    parser.add_argument("--num_cams", type=int, default=2)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_history", type=int, default=6)
    parser.add_argument("--num_frames", type=int, default=5)
    parser.add_argument("--pred_step", type=int, default=5)
    parser.add_argument(
        "--interact_num",
        type=int,
        default=1,
        help=(
            "Number of autoregressive windows. The skip=2 history needs at least "
            "57 valid frames before the first prediction; increase this only for "
            "episodes long enough to contain the additional rollout."
        ),
    )
    parser.add_argument("--interval_skip", type=int, choices=[1, 2], default=2)
    parser.add_argument("--skip_his_multiplier", type=int, default=4)
    parser.add_argument("--collapse_history", action="store_true")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--decode_chunk_size", type=int, default=7)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--fps", type=int, default=7)
    parser.add_argument("--motion_bucket_id", type=int, default=127)
    parser.add_argument("--vae_encode_batch_size", type=int, default=32)
    parser.add_argument("--label_video_rows", type=int, default=1)
    parser.add_argument("--text_cond", type=int, default=1)
    cli = parser.parse_args()

    args = wm_args(task_type="replay")
    for key, value in vars(cli).items():
        setattr(args, key, value)
    args.dtype = replay._dtype_from_name(args.dtype)
    args.dataset_type = "accerl_pt_interval"
    args.condition_mode = "action"
    args.action_dim = 7
    args.frame_level_cond = True
    args.his_cond_zero = False
    args.text_cond = bool(args.text_cond)
    args.down_sample = 1
    args.save_dir = args.save_dir or str(
        Path(args.ckpt_path).resolve().parent / "accerl_interval_replay_videos"
    )

    if int(args.num_cams) not in {1, 2}:
        raise ValueError("--num_cams must be 1 or 2")
    if int(args.num_history) < 1:
        raise ValueError("--num_history must be positive")
    if int(args.num_frames) < 2:
        raise ValueError("--num_frames must be at least 2")
    if int(args.interact_num) < 1:
        raise ValueError("--interact_num must be positive")
    if int(args.skip_his_multiplier) < 1:
        raise ValueError("--skip_his_multiplier must be positive")
    if int(args.pred_step) != int(args.num_frames):
        raise ValueError("--pred_step must equal --num_frames")
    if int(args.skip_his_multiplier) != int(args.pred_step) - 1 and not args.collapse_history:
        raise ValueError(
            "Autoregressive interval replay requires "
            "--skip_his_multiplier == --pred_step - 1 (default: 4)."
        )
    return args


def main(args: Any) -> None:
    entries = replay._load_episode_entries(Path(args.accerl_dataset_dir))
    entries = [entry for entry in entries if Path(entry["path"]).exists()]
    if not entries:
        raise FileNotFoundError(f"No episode .pt files found under {args.accerl_dataset_dir}")
    selected = replay._select_entries(entries, args.episode_ids, args.max_episodes)

    default_start = (
        0
        if args.collapse_history
        else (int(args.num_history) + 1)
        * int(args.interval_skip)
        * int(args.skip_his_multiplier)
    )
    start_positions = replay._parse_int_list(
        args.start_idxs,
        len(selected),
        default=default_start,
    )
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    print(f"[interval replay] dataset: {args.accerl_dataset_dir}")
    print(f"[interval replay] checkpoint: {args.ckpt_path}")
    print(
        f"[interval replay] skip={args.interval_skip}, "
        f"skip_his={args.interval_skip * args.skip_his_multiplier}, "
        f"collapse_history={args.collapse_history}"
    )
    print(f"[interval replay] selected: {[Path(entry['path']).name for entry in selected]}")

    agent = IntervalReplayAgent(args)
    for entry, start_position in zip(selected, start_positions):
        _run_interval_replay(
            agent,
            args,
            entry,
            int(start_position),
        )


if __name__ == "__main__":
    main(_make_args())
