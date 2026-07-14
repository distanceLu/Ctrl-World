#!/usr/bin/env python3
"""Build session-level metadata and anchor-record indexes for welding training.

Output layout (under `--output-root`):

  sessions/<session_id>.json
      Full per-session metadata. Contains every effective frame's timestamp,
      filename, and the frame-aligned action vector. The dataset loader reads
      this file lazily on demand.

  online_index_train.jsonl / online_index_val.jsonl
      One record per anchor frame:
        {
          "__key__": "<session_id>:<split>:<idx>",
          "session_id": "...",
          "session_path": "sessions/<session_id>.json",
          "anchor_idx": int,
          "split": "train" | "val",
          "instruction": "..."
        }
      The training dataset chooses history/future frames around `anchor_idx`
      with the official `Dataset_mix` skip logic (skip in {1,2},
      skip_his = skip*4, 15% chance skip_his=0).

  stat.json
      1st / 99th percentile of frame-aligned training actions for
      action-space normalization (unchanged format).

  summary.json / logs/
      Bookkeeping; same intent as before but reflects the anchor-record schema.

Notes:
  - The old `--fps-downsample-ratio` and `--num-action-per-chunk` flags have
    been removed. Sequence length is now determined at training time by
    `num_history + num_frames`, and step size is randomized by the dataset.
  - The old `start_frame_interval` flag is split into
    `--train-start-frame-interval` and `--val-start-frame-interval` to let val
    sample density be much sparser than train.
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
    discover_sessions,
    load_image_timestamps,
    nearest_timestamp,
    pad_action,
    parse_bboxes,
    parse_size,
    split_sessions,
)


@dataclass
class SessionResult:
    session_dir: str
    session_id: str
    split: str
    ok: bool
    num_frames: int = 0
    num_anchors: int = 0
    num_skipped_bad_image_windows: int = 0
    error: str | None = None


def _session_id_for(session_dir: Path, data_root: Path) -> str:
    """Derive a filesystem-safe session id from the session dir relative to data_root."""
    try:
        rel = session_dir.resolve().relative_to(data_root.resolve())
    except ValueError:
        rel = Path(session_dir.name)
    return str(rel).replace("/", "__").replace(" ", "_")


def _write_session_metadata(
    *,
    session_dir: Path,
    session_id: str,
    sessions_dir: Path,
    camera_names: Sequence[str],
    view_bboxes: Sequence[list[int] | None],
    video_size: tuple[int, int],
    fps: int,
    manual_arc_buffer_us: int,
    action_dim: int,
    instruction: str,
    verify_images: bool,
    bad_images: list[dict],
) -> tuple[dict, int]:
    """Materialize a single session's full metadata.

    Returns (metadata dict, num_frames).
    """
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

    # Reconstruct the full frame list from intervals: T = len(intervals)+1.
    frame_names: list[str] = [intervals[0]["obs_image"]]
    frame_timestamps: list[int] = [int(intervals[0]["obs_ts"])]
    interval_actions: list[list[float]] = []
    for interval in intervals:
        frame_names.append(interval["next_image"])
        frame_timestamps.append(int(interval["next_ts"]))
        interval_actions.append(pad_action(interval["action"], action_dim))

    # Ctrl-World conditions actions on frame-aligned tokens. control_speed is
    # an interval command, so the final frame reuses the last interval action
    # to keep len(actions) == len(frames).
    actions: list[list[float]] = interval_actions + [interval_actions[-1]]

    metadata = {
        "session_id": session_id,
        "session_dir": str(session_dir.resolve()),
        "camera_dirs": [str(p.resolve()) for p in camera_dirs],
        "camera_names": list(camera_names),
        "view_bboxes": list(view_bboxes),
        "video_size": list(video_size),
        "fps": int(fps),
        "frame_timestamps": frame_timestamps,
        "frame_names": frame_names,
        "actions": actions,
        "action_dim": int(action_dim),
        "instruction": instruction,
        "range_info": range_info,
        "num_views": len(camera_dirs),
        "action_alignment": "frame_aligned_last_interval_repeated",
    }
    session_path = sessions_dir / f"{session_id}.json"
    session_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return metadata, len(frame_timestamps)


def _write_anchor_records(
    *,
    session_id: str,
    session_rel_path: str,
    split: str,
    num_frames: int,
    start_frame_interval: int,
    max_sequences_per_session: int,
    instruction: str,
    output_file,
) -> int:
    if num_frames <= 0:
        return 0
    written = 0
    for anchor_idx in range(0, num_frames, max(1, start_frame_interval)):
        if max_sequences_per_session > 0 and written >= max_sequences_per_session:
            break
        record = {
            "__key__": f"{session_id}:{split}:{written:08d}",
            "session_id": session_id,
            "session_path": session_rel_path,
            "anchor_idx": int(anchor_idx),
            "split": split,
            "instruction": instruction,
        }
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        written += 1
    return written


def percentile_stats(actions: Sequence[Sequence[float]]) -> dict[str, list[float]]:
    if not actions:
        return {"state_01": [], "state_99": []}
    arr = np.asarray(actions, dtype=np.float64)
    return {
        "state_01": np.percentile(arr, 1, axis=0).tolist(),
        "state_99": np.percentile(arr, 99, axis=0).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Ctrl-World anchor-record indexes for welding data")
    parser.add_argument("--data-root", required=True, help="Root containing welding session directories")
    parser.add_argument("--output-root", required=True, help="Directory to write sessions/, online_index_*.jsonl, stat.json")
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
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument(
        "--train-start-frame-interval",
        type=int,
        default=1,
        help="Stride between consecutive train anchors (in primary-camera frames).",
    )
    parser.add_argument(
        "--val-start-frame-interval",
        type=int,
        default=10,
        help="Stride between consecutive val anchors. Should be sparser than train.",
    )
    parser.add_argument("--manual-arc-buffer-us", type=int, default=0)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--instruction", type=str, default="welding")
    parser.add_argument("--val-session-count", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--val-seed", type=int, default=2026)
    parser.add_argument("--max-sessions", type=int, default=0, help="Debug limit after session discovery")
    parser.add_argument("--max-sequences-per-session", type=int, default=0, help="Debug limit per session")
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Open every candidate JPEG with PIL.verify() while building the index. Slower, but catches corrupt non-empty files.",
    )
    args = parser.parse_args()

    if args.train_start_frame_interval <= 0 or args.val_start_frame_interval <= 0:
        raise ValueError("start frame intervals must be positive")
    if args.action_dim <= 0:
        raise ValueError("--action-dim must be positive")

    data_root = Path(args.data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"data root not found: {data_root}")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "logs").mkdir(parents=True, exist_ok=True)
    sessions_dir = output_root / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    view_bboxes = parse_bboxes(args.view_bboxes, len(args.camera_dirs))
    sessions = discover_sessions(data_root, args.top_level_dirs, args.camera_dirs)
    if args.max_sessions > 0:
        sessions = sessions[: args.max_sessions]
    if not sessions:
        raise RuntimeError(f"No valid sessions found under {data_root}")

    train_sessions, val_sessions = split_sessions(
        sessions=sessions,
        val_session_count=args.val_session_count,
        val_ratio=args.val_ratio,
        val_seed=args.val_seed,
    )
    split_assignment: dict[Path, str] = {}
    for s in train_sessions:
        split_assignment[s] = "train"
    for s in val_sessions:
        split_assignment[s] = "val"

    results: list[SessionResult] = []
    bad_images: list[dict] = []
    train_actions: list[list[float]] = []
    # session_dir -> (metadata, num_frames, session_rel_path) for successful sessions
    materialized: dict[Path, tuple[dict, int, str]] = {}

    # 1) Materialize per-session metadata (read once, write JSON once).
    for session_dir in sessions:
        split = split_assignment[session_dir]
        session_id = _session_id_for(session_dir, data_root)
        try:
            metadata, num_frames = _write_session_metadata(
                session_dir=session_dir,
                session_id=session_id,
                sessions_dir=sessions_dir,
                camera_names=args.camera_dirs,
                view_bboxes=view_bboxes,
                video_size=args.video_size,
                fps=args.fps,
                manual_arc_buffer_us=args.manual_arc_buffer_us,
                action_dim=args.action_dim,
                instruction=args.instruction,
                verify_images=args.verify_images,
                bad_images=bad_images,
            )
            session_rel_path = f"sessions/{session_id}.json"
            materialized[session_dir] = (metadata, num_frames, session_rel_path)
            if split == "train":
                train_actions.extend(metadata["actions"])
            print(f"[ok] session {session_dir} -> {session_id} (frames={num_frames}, split={split})")
        except Exception as exc:
            results.append(
                SessionResult(
                    session_dir=str(session_dir),
                    session_id=session_id,
                    split=split,
                    ok=False,
                    error=str(exc),
                )
            )
            print(f"[warn] session {session_dir}: {exc}")

    # 2) Emit anchor-record JSONL per split.
    index_paths = {
        "train": output_root / "online_index_train.jsonl",
        "val": output_root / "online_index_val.jsonl",
    }
    for split, split_session_list in [("train", train_sessions), ("val", val_sessions)]:
        start_interval = (
            args.train_start_frame_interval if split == "train" else args.val_start_frame_interval
        )
        with index_paths[split].open("w", encoding="utf-8") as output_file:
            for session_dir in split_session_list:
                if session_dir not in materialized:
                    continue
                metadata, num_frames, session_rel_path = materialized[session_dir]
                session_id = metadata["session_id"]
                num_anchors = _write_anchor_records(
                    session_id=session_id,
                    session_rel_path=session_rel_path,
                    split=split,
                    num_frames=num_frames,
                    start_frame_interval=start_interval,
                    max_sequences_per_session=args.max_sequences_per_session,
                    instruction=metadata["instruction"],
                    output_file=output_file,
                )
                results.append(
                    SessionResult(
                        session_dir=str(session_dir),
                        session_id=session_id,
                        split=split,
                        ok=True,
                        num_frames=num_frames,
                        num_anchors=num_anchors,
                    )
                )
                print(f"[ok] {split} {session_dir} anchors={num_anchors}")

    stat = percentile_stats(train_actions)
    (output_root / "stat.json").write_text(json.dumps(stat, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "args": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in vars(args).items()
        },
        "sessions_dir": str(sessions_dir.resolve()),
        "num_discovered_sessions": len(sessions),
        "num_train_sessions": len(train_sessions),
        "num_val_sessions": len(val_sessions),
        "num_ok_sessions": sum(1 for r in results if r.ok),
        "num_failed_sessions": sum(1 for r in results if not r.ok),
        "num_train_anchors": sum(r.num_anchors for r in results if r.ok and r.split == "train"),
        "num_val_anchors": sum(r.num_anchors for r in results if r.ok and r.split == "val"),
        "num_bad_images": len(bad_images),
        "index_paths": {split: str(path.resolve()) for split, path in index_paths.items()},
        "stat_path": str((output_root / "stat.json").resolve()),
        "sessions": [asdict(r) for r in results],
        "schema_version": "anchor_v1",
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    failed = [asdict(r) for r in results if not r.ok]
    (output_root / "logs" / "failed_sessions.json").write_text(
        json.dumps(failed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_root / "logs" / "bad_images.jsonl").open("w", encoding="utf-8") as f:
        for item in bad_images:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps({k: summary[k] for k in summary if k != "sessions"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
