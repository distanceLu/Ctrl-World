#!/usr/bin/env python3
"""Build long validation JSONL records for welding replay rollout.

The training index keeps short 11-frame windows. This script reuses the val
sessions recorded in the existing training summary and writes longer windows
for autoregressive rollout visualization.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ctrl_world.scripts._welding_index_common import (
    build_intervals,
    load_image_timestamps,
    nearest_timestamp,
    pad_action,
    parse_bboxes,
    parse_size,
    sequence_indices,
)


@dataclass
class RolloutSessionResult:
    session_dir: str
    ok: bool
    num_images_in_range: int = 0
    num_intervals: int = 0
    num_sequences: int = 0
    num_skipped_bad_image_windows: int = 0
    error: str | None = None


def _summary_args(summary: dict) -> dict:
    args = summary.get("args")
    if not isinstance(args, dict):
        raise ValueError("summary.json does not contain an args object")
    return args


def _val_sessions(summary: dict) -> list[Path]:
    sessions = summary.get("sessions")
    if not isinstance(sessions, list):
        raise ValueError("summary.json does not contain a sessions list")
    val = [
        Path(item["session_dir"])
        for item in sessions
        if item.get("split") == "val" and item.get("ok", False)
    ]
    if not val:
        raise ValueError("No ok val sessions found in summary.json")
    return val


def _check_window_images(
    *,
    session_dir: Path,
    camera_dirs: Sequence[Path],
    camera_timestamps: Sequence[np.ndarray],
    frame_timestamps: Sequence[int],
    bad_images: list[dict],
) -> bool:
    for camera_dir, timestamps in zip(camera_dirs, camera_timestamps):
        for ts in frame_timestamps:
            matched_ts = nearest_timestamp(timestamps, int(ts))
            if matched_ts is None:
                bad_images.append(
                    {
                        "session_dir": str(session_dir),
                        "camera_dir": str(camera_dir),
                        "target_ts": int(ts),
                        "reason": "no_valid_nearest_image",
                    }
                )
                return False
    return True


def write_rollout_records(
    *,
    session_dir: Path,
    output_file,
    camera_names: Sequence[str],
    view_bboxes: Sequence[list[int] | None],
    video_size: tuple[int, int],
    fps: int,
    rollout_num_frames: int,
    fps_downsample_ratio: int,
    start_frame_interval: int,
    manual_arc_buffer_us: int,
    action_dim: int,
    instruction: str,
    max_sequences_per_session: int,
    verify_images: bool,
    bad_images: list[dict],
) -> RolloutSessionResult:
    camera_dirs = [session_dir / name for name in camera_names]
    intervals, image_ts, range_info = build_intervals(
        session_dir=session_dir,
        primary_camera_dir=camera_dirs[0],
        manual_arc_buffer_us=manual_arc_buffer_us,
        verify_images=verify_images,
        bad_images=bad_images,
    )
    camera_timestamps = [
        load_image_timestamps(camera_dir, verify_images=verify_images, bad_images=bad_images)
        for camera_dir in camera_dirs
    ]
    for camera_dir, timestamps in zip(camera_dirs, camera_timestamps):
        if timestamps.size == 0:
            raise RuntimeError(f"No valid images found in camera dir: {camera_dir}")

    written = 0
    skipped_bad_image_windows = 0
    num_intervals_per_sequence = rollout_num_frames - 1
    for indices in sequence_indices(
        num_intervals=len(intervals),
        num_intervals_per_sequence=num_intervals_per_sequence,
        fps_downsample_ratio=fps_downsample_ratio,
        start_frame_interval=start_frame_interval,
    ):
        if max_sequences_per_session > 0 and written >= max_sequences_per_session:
            break

        first = intervals[indices[0]]
        frame_names = [first["obs_image"]]
        frame_timestamps = [int(first["obs_ts"])]
        interval_actions: list[list[float]] = []
        for idx in indices:
            interval = intervals[idx]
            frame_names.append(interval["next_image"])
            frame_timestamps.append(int(interval["next_ts"]))
            interval_actions.append(pad_action(interval["action"], action_dim))

        if not _check_window_images(
            session_dir=session_dir,
            camera_dirs=camera_dirs,
            camera_timestamps=camera_timestamps,
            frame_timestamps=frame_timestamps,
            bad_images=bad_images,
        ):
            skipped_bad_image_windows += 1
            continue

        actions = interval_actions + [interval_actions[-1]]
        record = {
            "__key__": f"{session_dir.name}:rollout_val:{written:08d}",
            "session_dir": str(session_dir.resolve()),
            "split": "rollout_val",
            "camera_dirs": [str(path.resolve()) for path in camera_dirs],
            "camera_names": list(camera_names),
            "view_bboxes": list(view_bboxes),
            "video_size": list(video_size),
            "frame_names": frame_names,
            "frame_timestamps": frame_timestamps,
            "actions": actions,
            "interval_actions": interval_actions,
            "action_alignment": "frame_aligned_last_interval_repeated",
            "fps": int(fps),
            "num_frames": int(rollout_num_frames),
            "num_actions": int(rollout_num_frames),
            "num_interval_actions": int(num_intervals_per_sequence),
            "num_views": len(camera_dirs),
            "action_dim": int(action_dim),
            "instruction": instruction,
            "range_info": range_info,
        }
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        written += 1

    return RolloutSessionResult(
        session_dir=str(session_dir),
        ok=True,
        num_images_in_range=int(image_ts.size),
        num_intervals=len(intervals),
        num_sequences=written,
        num_skipped_bad_image_windows=skipped_bad_image_windows,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build long welding rollout validation JSONL")
    parser.add_argument(
        "--source-summary",
        type=Path,
        default=Path("/cpfs01/lcx_workspace/data/ctrl_world/welding_index/summary.json"),
        help="summary.json from the training welding index; its ok val sessions are reused.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/cpfs01/lcx_workspace/data/ctrl_world/welding_rollout_index"),
    )
    parser.add_argument("--rollout-num-frames", type=int, default=120)
    parser.add_argument(
        "--rollout-start-frame-interval",
        type=int,
        default=60,
        help="Stride between long rollout windows, measured in primary-camera frame intervals.",
    )
    parser.add_argument("--fps-downsample-ratio", type=int, default=None)
    parser.add_argument("--video-size", type=parse_size, default=None)
    parser.add_argument("--max-sequences-per-session", type=int, default=0)
    parser.add_argument("--verify-images", action="store_true")
    args = parser.parse_args()

    if args.rollout_num_frames <= 1:
        raise ValueError("--rollout-num-frames must be greater than 1")
    if args.rollout_start_frame_interval <= 0:
        raise ValueError("--rollout-start-frame-interval must be positive")

    summary = json.loads(args.source_summary.read_text(encoding="utf-8"))
    source_args = _summary_args(summary)
    val_sessions = _val_sessions(summary)

    camera_names = source_args["camera_dirs"]
    view_bboxes = parse_bboxes(source_args.get("view_bboxes"), len(camera_names))
    video_size = tuple(args.video_size or source_args["video_size"])
    fps = int(source_args.get("fps", 4))
    fps_downsample_ratio = int(
        args.fps_downsample_ratio
        if args.fps_downsample_ratio is not None
        else source_args.get("fps_downsample_ratio", 1)
    )
    manual_arc_buffer_us = int(source_args.get("manual_arc_buffer_us", 0))
    action_dim = int(source_args.get("action_dim", 7))
    instruction = str(source_args.get("instruction", "welding"))

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "logs").mkdir(parents=True, exist_ok=True)
    index_path = args.output_root / "rollout_index_val.jsonl"

    bad_images: list[dict] = []
    results: list[RolloutSessionResult] = []
    with index_path.open("w", encoding="utf-8") as output_file:
        for session_dir in val_sessions:
            try:
                result = write_rollout_records(
                    session_dir=session_dir,
                    output_file=output_file,
                    camera_names=camera_names,
                    view_bboxes=view_bboxes,
                    video_size=video_size,
                    fps=fps,
                    rollout_num_frames=args.rollout_num_frames,
                    fps_downsample_ratio=fps_downsample_ratio,
                    start_frame_interval=args.rollout_start_frame_interval,
                    manual_arc_buffer_us=manual_arc_buffer_us,
                    action_dim=action_dim,
                    instruction=instruction,
                    max_sequences_per_session=args.max_sequences_per_session,
                    verify_images=args.verify_images,
                    bad_images=bad_images,
                )
                results.append(result)
                print(f"[ok] {session_dir} sequences={result.num_sequences}")
            except Exception as exc:
                result = RolloutSessionResult(session_dir=str(session_dir), ok=False, error=str(exc))
                results.append(result)
                print(f"[warn] {session_dir}: {exc}")

    output_summary = {
        "source_summary": str(args.source_summary.resolve()),
        "source_stat_path": summary.get("stat_path"),
        "rollout_index_path": str(index_path.resolve()),
        "rollout_num_frames": int(args.rollout_num_frames),
        "rollout_start_frame_interval": int(args.rollout_start_frame_interval),
        "fps_downsample_ratio": int(fps_downsample_ratio),
        "num_val_sessions": len(val_sessions),
        "num_ok_sessions": sum(r.ok for r in results),
        "num_failed_sessions": sum(not r.ok for r in results),
        "num_rollout_sequences": sum(r.num_sequences for r in results if r.ok),
        "num_bad_images": len(bad_images),
        "num_skipped_bad_image_windows": sum(r.num_skipped_bad_image_windows for r in results if r.ok),
        "sessions": [asdict(r) for r in results],
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(output_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (args.output_root / "logs" / "bad_images.jsonl").open("w", encoding="utf-8") as f:
        for item in bad_images:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps({k: v for k, v in output_summary.items() if k != "sessions"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
