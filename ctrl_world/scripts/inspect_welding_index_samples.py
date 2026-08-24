#!/usr/bin/env python3
"""
python -m ctrl_world.scripts.inspect_welding_index_samples \
  --index-jsonl /cpfs01/lcx_workspace/data/ctrl_world/welding_index2/online_index_train.jsonl \
  --data-stat-path /cpfs01/lcx_workspace/data/ctrl_world/welding_index2/stat.json \
  --mode train \
  --num-sessions 30 \
  --samples-per-session 1 \
  --num-cams 2 \
  --output-dir /cpfs01/lcx_workspace/Ctrl-World/debug/welding_index_inspect_train

Visual sanity-check helper for welding online index.

This script mimics training-time sampling in `dataset/dataset_welding_online.py`:
- load anchor records from online_index_{train,val}.jsonl
- for selected sessions, sample anchor records
- apply official skip-frame logic (same `_sample_rgb_ids`)
- decode frames with nearest-timestamp lookup + view bbox crop/resize
- export one MP4 + metadata JSON per sample

Use this to quickly inspect:
- view bboxes
- molten pool visibility
- effective-range filtering result
- anchor/index logic around sampled frames
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import mediapy as media
except Exception:  # pragma: no cover
    media = None
import imageio.v2 as imageio


def _build_dataset(mode: str, index_jsonl: str, args) -> object:
    # Keep import local so this script can run from any cwd.
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from ctrl_world.dataset.dataset_welding_online import WeldingOnlineDataset

    cfg = SimpleNamespace(
        train_index_jsonl=index_jsonl,
        val_index_jsonl=index_jsonl,
        data_stat_path=args.data_stat_path,
        num_history=args.num_history,
        num_frames=args.num_frames,
        action_dim=args.action_dim,
        num_cams=args.num_cams,
        max_bad_sample_retries=0,
        welding_skip_choices=args.welding_skip_choices,
        welding_skip_his_multiplier=args.welding_skip_his_multiplier,
        welding_skip_his_zero_prob=args.welding_skip_his_zero_prob,
        welding_deterministic_val_skip=args.welding_deterministic_val_skip,
    )
    return WeldingOnlineDataset(cfg, mode=mode)


def _choose_records(dataset, num_sessions: int, samples_per_session: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    by_session = defaultdict(list)
    for idx, rec in enumerate(dataset.samples):
        by_session[rec["session_id"]].append(idx)
    session_ids = sorted(by_session.keys())
    rng.shuffle(session_ids)
    chosen_sessions = session_ids[: min(num_sessions, len(session_ids))]

    chosen_indices: list[int] = []
    for sid in chosen_sessions:
        candidates = by_session[sid]
        rng.shuffle(candidates)
        chosen_indices.extend(candidates[: min(samples_per_session, len(candidates))])
    return chosen_indices


def _chw_to_hwc_u8(frame_chw: np.ndarray) -> np.ndarray:
    arr = np.transpose(frame_chw, (1, 2, 0))
    arr = ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return arr


def _write_video(path: Path, frames: np.ndarray, fps: int) -> None:
    if media is not None:
        media.write_video(str(path), frames, fps=fps)
    else:  # pragma: no cover
        imageio.mimsave(str(path), list(frames), fps=fps)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect welding index samples with training-time sampling logic.")
    parser.add_argument("--index-jsonl", type=str, required=True, help="Path to online_index_train.jsonl or online_index_val.jsonl")
    parser.add_argument("--data-stat-path", type=str, required=True, help="Path to stat.json used by training")
    parser.add_argument("--mode", type=str, choices=["train", "val"], default="train", help="Sampling mode")
    parser.add_argument("--num-sessions", type=int, default=5, help="How many distinct sessions to inspect")
    parser.add_argument("--samples-per-session", type=int, default=1, help="How many anchor samples per selected session")
    parser.add_argument("--output-dir", type=str, default="debug/welding_index_inspect", help="Output folder")
    parser.add_argument("--fps", type=int, default=4, help="FPS for exported mp4")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for selecting sessions/anchors")

    # Keep defaults aligned with training config.
    parser.add_argument("--num-history", type=int, default=6)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--num-cams", type=int, default=2)

    # Skip-frame controls (same names as train_wm.py).
    parser.add_argument("--welding-skip-choices", type=str, default="1,2")
    parser.add_argument("--welding-skip-his-multiplier", type=int, default=4)
    parser.add_argument("--welding-skip-his-zero-prob", type=float, default=0.15)
    parser.add_argument("--welding-deterministic-val-skip", action="store_true")

    args = parser.parse_args()
    args.welding_skip_choices = [int(x) for x in args.welding_skip_choices.split(",") if x.strip()]

    dataset = _build_dataset(args.mode, args.index_jsonl, args)
    selected_indices = _choose_records(
        dataset=dataset,
        num_sessions=args.num_sessions,
        samples_per_session=args.samples_per_session,
        seed=args.seed,
    )
    if not selected_indices:
        raise RuntimeError("No samples were selected from index.")

    # Local imports from dataset module (same exact transform functions).
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from ctrl_world.dataset.dataset_welding_online import _load_frame, _load_session_cached, _nearest_frame_path

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summary: list[dict] = []
    for local_i, ds_index in enumerate(selected_indices):
        # Fix randomness for reproducible per-sample skip draw when mode=train.
        random.seed(args.seed + ds_index)
        np.random.seed(args.seed + ds_index)

        rec = dataset.samples[ds_index]
        session_path = dataset._resolve_session_path(rec["session_path"])
        session = _load_session_cached(session_path)
        frame_len = len(session["frame_names"])
        anchor_idx = int(rec["anchor_idx"])
        rgb_ids = dataset._sample_rgb_ids(anchor_idx, frame_len)

        camera_dirs = session["camera_dirs"]
        view_bboxes = session.get("view_bboxes") or [None] * len(camera_dirs)
        video_size = session["video_size"]
        actions = session["_actions_np"]

        # Build video frames as side-by-side camera views for easy bbox inspection.
        stacked_frames = []
        for rid in rgb_ids:
            per_cam = []
            for cam_id in range(args.num_cams):
                frame_name = session["frame_names"][rid]
                frame_path = _nearest_frame_path(camera_dirs[cam_id], frame_name)
                frame_chw = _load_frame(frame_path, view_bboxes[cam_id], video_size).numpy()
                per_cam.append(_chw_to_hwc_u8(frame_chw))
            stacked_frames.append(np.concatenate(per_cam, axis=1))
        video = np.stack(stacked_frames, axis=0)

        session_dir = out_root / session["session_id"]
        session_dir.mkdir(parents=True, exist_ok=True)
        stem = f"sample_{local_i:03d}_index_{ds_index}_anchor_{anchor_idx}"
        mp4_path = session_dir / f"{stem}.mp4"
        meta_path = session_dir / f"{stem}.json"

        _write_video(mp4_path, video, fps=args.fps)

        selected_frame_names = [session["frame_names"][i] for i in rgb_ids]
        selected_ts = [int(session["frame_timestamps"][i]) for i in rgb_ids]
        selected_actions = actions[rgb_ids].tolist()
        meta = {
            "mode": args.mode,
            "dataset_index": int(ds_index),
            "session_id": session["session_id"],
            "session_dir": session["session_dir"],
            "anchor_record": rec,
            "anchor_idx": anchor_idx,
            "rgb_ids": rgb_ids,
            "selected_frame_names": selected_frame_names,
            "selected_frame_timestamps": selected_ts,
            "selected_actions": selected_actions,
            "camera_dirs": camera_dirs[: args.num_cams],
            "view_bboxes": view_bboxes[: args.num_cams],
            "video_size": video_size,
            "sampling_config": {
                "num_history": args.num_history,
                "num_frames": args.num_frames,
                "skip_choices": args.welding_skip_choices,
                "skip_his_multiplier": args.welding_skip_his_multiplier,
                "skip_his_zero_prob": args.welding_skip_his_zero_prob,
                "deterministic_val_skip": args.welding_deterministic_val_skip,
            },
            "output_video": str(mp4_path),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append(meta)
        print(f"[ok] {mp4_path}")

    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] wrote {len(summary)} samples to {out_root}")
    print(f"[done] summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
