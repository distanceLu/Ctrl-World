#!/usr/bin/env python3
"""Quickly inspect welding view-bbox/video-size settings on random sessions.

This script samples a small set of sessions directly from raw data (without
building the full online index), then picks one random anchor per session and
exports one MP4 clip for each sampled session.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

from ctrl_world.scripts._welding_index_common import build_intervals, discover_sessions, parse_bboxes, parse_size

try:
    import mediapy as media
except Exception:  # pragma: no cover
    media = None
import imageio.v2 as imageio


def _session_id_for(session_dir: Path, data_root: Path) -> str:
    try:
        rel = session_dir.resolve().relative_to(data_root.resolve())
    except ValueError:
        rel = Path(session_dir.name)
    return str(rel).replace("/", "__").replace(" ", "_")


def _sample_rgb_ids(
    *,
    anchor_idx: int,
    frame_len: int,
    num_history: int,
    num_frames: int,
    skip_choices: list[int],
    skip_his_multiplier: int,
    skip_his_zero_prob: float,
    rng: random.Random,
) -> list[int]:
    if frame_len <= 0:
        return []
    skip = rng.choice(skip_choices)
    skip_his = skip * skip_his_multiplier
    if rng.random() < skip_his_zero_prob:
        skip_his = 0

    ids: list[int] = []
    for i in range(num_history, 0, -1):
        ids.append(anchor_idx - i * skip_his)
    ids.append(anchor_idx)
    for i in range(1, num_frames):
        ids.append(anchor_idx + i * skip)

    return [max(0, min(int(idx), frame_len - 1)) for idx in ids]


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
    parser = argparse.ArgumentParser(
        description="Randomly sample welding sessions and export one debug clip per session."
    )
    parser.add_argument("--data-root", required=True, help="Root containing welding session directories")
    parser.add_argument("--output-dir", required=True, help="Output directory for sampled MP4/JSON")
    parser.add_argument(
        "--top-level-dirs",
        nargs="*",
        default=[],
        help="Optional child directories under data-root to search, e.g. RL teleoperation VLA",
    )
    parser.add_argument(
        "--camera-dirs",
        nargs="+",
        default=["camera_044030420130", "camera_044030420182"],
        help="Camera directory names relative to each session",
    )
    parser.add_argument(
        "--view-bboxes",
        nargs="*",
        default=None,
        help="Per-view bboxes as x,y,w,h. Use 'none' to disable crop for a view.",
    )
    parser.add_argument("--video-size", type=parse_size, default=(192, 320), help="Output image size H,W")
    parser.add_argument("--fps", type=int, default=4, help="FPS for exported mp4")
    parser.add_argument("--manual-arc-buffer-us", type=int, default=17000000)
    parser.add_argument("--num-sessions", type=int, default=12, help="How many sessions to sample")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--num-history", type=int, default=6)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--num-cams", type=int, default=2, help="How many cameras to render side-by-side")
    parser.add_argument("--welding-skip-choices", type=str, default="1,2")
    parser.add_argument("--welding-skip-his-multiplier", type=int, default=4)
    parser.add_argument("--welding-skip-his-zero-prob", type=float, default=0.15)
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Verify primary camera images while building intervals (slower).",
    )
    args = parser.parse_args()

    if args.num_sessions <= 0:
        raise ValueError("--num-sessions must be positive")
    if args.num_history < 0 or args.num_frames <= 0:
        raise ValueError("--num-history must be >= 0 and --num-frames must be positive")
    if args.num_cams <= 0:
        raise ValueError("--num-cams must be positive")
    if args.welding_skip_his_multiplier < 0:
        raise ValueError("--welding-skip-his-multiplier must be >= 0")
    if not (0.0 <= args.welding_skip_his_zero_prob <= 1.0):
        raise ValueError("--welding-skip-his-zero-prob must be in [0, 1]")

    skip_choices = [int(x) for x in args.welding_skip_choices.split(",") if x.strip()]
    if not skip_choices or any(x <= 0 for x in skip_choices):
        raise ValueError("--welding-skip-choices must contain positive integers, e.g. 1,2")

    data_root = Path(args.data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"data root not found: {data_root}")

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    view_bboxes = parse_bboxes(args.view_bboxes, len(args.camera_dirs))
    num_cams = min(args.num_cams, len(args.camera_dirs))

    sessions = discover_sessions(data_root, args.top_level_dirs, args.camera_dirs)
    if not sessions:
        raise RuntimeError(f"No valid sessions found under {data_root}")

    rng = random.Random(args.seed)
    rng.shuffle(sessions)
    picked_sessions = sessions[: min(args.num_sessions, len(sessions))]

    # Reuse the exact training-time transforms for nearest frame + crop/resize.
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from ctrl_world.dataset.dataset_welding_online import _load_frame, _nearest_frame_path

    video_size = [int(args.video_size[0]), int(args.video_size[1])]
    bad_images: list[dict] = []
    results: list[dict] = []
    failed: list[dict] = []

    for local_idx, session_dir in enumerate(picked_sessions):
        session_id = _session_id_for(session_dir, data_root)
        camera_paths = [session_dir / name for name in args.camera_dirs]
        try:
            intervals, _image_ts, range_info = build_intervals(
                session_dir=session_dir,
                primary_camera_dir=camera_paths[0],
                manual_arc_buffer_us=args.manual_arc_buffer_us,
                verify_images=args.verify_images,
                bad_images=bad_images,
            )
            frame_names = [intervals[0]["obs_image"]] + [item["next_image"] for item in intervals]
            frame_ts = [int(intervals[0]["obs_ts"])] + [int(item["next_ts"]) for item in intervals]
            frame_len = len(frame_names)
            if frame_len <= 0:
                raise RuntimeError("empty frame list after interval build")

            anchor_idx = rng.randrange(frame_len)
            rgb_ids = _sample_rgb_ids(
                anchor_idx=anchor_idx,
                frame_len=frame_len,
                num_history=args.num_history,
                num_frames=args.num_frames,
                skip_choices=skip_choices,
                skip_his_multiplier=args.welding_skip_his_multiplier,
                skip_his_zero_prob=args.welding_skip_his_zero_prob,
                rng=rng,
            )

            stacked_frames = []
            for rid in rgb_ids:
                per_cam = []
                frame_name = frame_names[rid]
                for cam_id in range(num_cams):
                    frame_path = _nearest_frame_path(str(camera_paths[cam_id]), frame_name)
                    frame_chw = _load_frame(frame_path, view_bboxes[cam_id], video_size).numpy()
                    per_cam.append(_chw_to_hwc_u8(frame_chw))
                stacked_frames.append(np.concatenate(per_cam, axis=1))
            video = np.stack(stacked_frames, axis=0)

            session_out = out_root / session_id
            session_out.mkdir(parents=True, exist_ok=True)
            stem = f"sample_{local_idx:03d}_anchor_{anchor_idx}"
            mp4_path = session_out / f"{stem}.mp4"
            json_path = session_out / f"{stem}.json"
            _write_video(mp4_path, video, fps=args.fps)

            item = {
                "session_id": session_id,
                "session_dir": str(session_dir.resolve()),
                "anchor_idx": int(anchor_idx),
                "rgb_ids": rgb_ids,
                "selected_frame_names": [frame_names[i] for i in rgb_ids],
                "selected_frame_timestamps": [frame_ts[i] for i in rgb_ids],
                "camera_dirs": [str(p.resolve()) for p in camera_paths[:num_cams]],
                "view_bboxes": view_bboxes[:num_cams],
                "video_size": video_size,
                "sampling_config": {
                    "num_history": args.num_history,
                    "num_frames": args.num_frames,
                    "skip_choices": skip_choices,
                    "skip_his_multiplier": args.welding_skip_his_multiplier,
                    "skip_his_zero_prob": args.welding_skip_his_zero_prob,
                },
                "range_info": range_info,
                "output_video": str(mp4_path),
            }
            json_path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
            results.append(item)
            print(f"[ok] {mp4_path}")
        except Exception as exc:
            failed_item = {
                "session_id": session_id,
                "session_dir": str(session_dir),
                "error": str(exc),
            }
            failed.append(failed_item)
            print(f"[warn] skip {session_dir}: {exc}")

    summary = {
        "args": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in vars(args).items()
        },
        "num_discovered_sessions": len(sessions),
        "num_sampled_sessions": len(picked_sessions),
        "num_ok_samples": len(results),
        "num_failed_samples": len(failed),
        "num_bad_images": len(bad_images),
        "samples": results,
        "failed": failed,
    }
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_root / "bad_images.jsonl").open("w", encoding="utf-8") as f:
        for item in bad_images:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[done] wrote {len(results)} videos to {out_root}")
    print(f"[done] summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
