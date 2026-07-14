"""Shared utilities for welding index builders.

The training-side `build_welding_online_index.py` and the rollout-side
`build_welding_rollout_index.py` both need session discovery, image timestamp
lookup, action loading, etc.  Hosting these helpers here keeps the two scripts
decoupled so we can refactor either without breaking the other.

Functions exposed:
  - parse_size, parse_bbox, parse_bboxes
  - is_valid_image, load_image_timestamps, nearest_timestamp
  - load_control, load_welding_range, compute_effective_range
  - discover_sessions, split_sessions
  - build_intervals
  - pad_action
  - sequence_indices  (legacy fixed-window iterator; kept for rollout script)
"""

from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError


def parse_size(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid size '{value}', expected 'H,W'")
    height, width = (int(p) for p in parts)
    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError(f"Invalid size '{value}', H and W must be positive")
    return height, width


def parse_bbox(value: str) -> list[int] | None:
    if value.lower() in {"none", "null", ""}:
        return None
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Invalid bbox '{value}', expected 'x,y,w,h'")
    x, y, w, h = (int(p) for p in parts)
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"Invalid bbox '{value}', w and h must be positive")
    return [x, y, w, h]


def parse_bboxes(values: Sequence[str] | None, num_views: int) -> list[list[int] | None]:
    if not values:
        return [None] * num_views
    if len(values) != num_views:
        raise ValueError(f"Expected {num_views} bbox values, got {len(values)}")
    return [parse_bbox(v) for v in values]


def is_valid_image(path: Path, verify_images: bool, bad_images: list[dict]) -> bool:
    try:
        if path.stat().st_size <= 0:
            bad_images.append({"path": str(path), "reason": "empty_file"})
            return False
        if verify_images:
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError) as exc:
                bad_images.append({"path": str(path), "reason": f"decode_failed: {exc}"})
                return False
    except OSError as exc:
        bad_images.append({"path": str(path), "reason": f"stat_failed: {exc}"})
        return False
    return True


def load_image_timestamps(camera_dir: Path, verify_images: bool, bad_images: list[dict]) -> np.ndarray:
    image_files = sorted(p for p in camera_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})
    timestamps: list[int] = []
    for path in image_files:
        try:
            timestamps.append(int(path.stem))
        except ValueError:
            continue
        if not is_valid_image(path, verify_images=verify_images, bad_images=bad_images):
            timestamps.pop()
    return np.array(timestamps, dtype=np.int64)


def nearest_timestamp(timestamps: np.ndarray, target_ts: int) -> int | None:
    if timestamps.size == 0:
        return None
    pos = int(np.searchsorted(timestamps, target_ts, side="left"))
    if pos <= 0:
        return int(timestamps[0])
    if pos >= len(timestamps):
        return int(timestamps[-1])
    before = int(timestamps[pos - 1])
    after = int(timestamps[pos])
    return before if abs(target_ts - before) <= abs(after - target_ts) else after


def load_control(control_path: Path) -> tuple[np.ndarray, np.ndarray]:
    # control_speed.csv may contain headers or malformed rows. Only the first
    # seven columns are used: timestamp, vx, vy, vz, wx, wy, wz.
    data = np.genfromtxt(
        control_path,
        delimiter=",",
        usecols=tuple(range(7)),
        invalid_raise=False,
        filling_values=np.nan,
    )
    if data.ndim == 1:
        data = data.reshape(1, -1)
    valid_rows = np.isfinite(data).all(axis=1)
    data = data[valid_rows]
    if data.size == 0:
        raise RuntimeError(f"No valid control rows found in {control_path}")

    ts = data[:, 0].astype(np.int64)
    actions = data[:, 1:].astype(np.float32)
    order = np.argsort(ts)
    return ts[order], actions[order]


def load_welding_range(session_dir: Path) -> tuple[int, int] | None:
    xml_path = session_dir / "annotation" / "segment_timestamps.xml"
    if xml_path.exists():
        try:
            root = ET.parse(xml_path).getroot()
            range_node = root.find(".//range")
            if range_node is not None and range_node.get("start") and range_node.get("end"):
                return int(range_node.get("start")), int(range_node.get("end"))
        except Exception:
            pass

    welding_state_dir = session_dir / "welding_state"
    if welding_state_dir.is_dir():
        for filename in ("weld_state.csv", "weld_signal.csv"):
            path = welding_state_dir / filename
            if not path.exists():
                continue
            try:
                values = np.genfromtxt(
                    path,
                    delimiter=",",
                    usecols=(0,),
                    invalid_raise=False,
                    filling_values=np.nan,
                )
                values = np.atleast_1d(values)
                values = values[np.isfinite(values)]
                if values.size:
                    ts = values.astype(np.int64)
                    return int(ts.min()), int(ts.max())
            except Exception:
                pass
    return None


def compute_effective_range(
    session_dir: Path,
    control_ts: np.ndarray,
    manual_arc_buffer_us: int,
) -> tuple[int, int, dict[str, int | None]]:
    control_start = int(control_ts[0])
    control_end = int(control_ts[-1])
    info: dict[str, int | None] = {
        "control_start": control_start,
        "control_end": control_end,
        "welding_start": None,
        "welding_end": None,
        "effective_start": control_start,
        "effective_end": control_end,
        "manual_arc_buffer_us": int(manual_arc_buffer_us),
    }
    if manual_arc_buffer_us <= 0:
        return control_start, control_end, info

    welding_range = load_welding_range(session_dir)
    if welding_range is None:
        raise RuntimeError("manual arc filtering requested but welding range metadata is missing")

    welding_start, welding_end = welding_range
    effective_start = max(control_start, welding_start) + manual_arc_buffer_us
    effective_end = min(control_end, welding_end) - manual_arc_buffer_us
    if effective_start >= effective_end:
        raise RuntimeError(
            "empty effective range after manual arc filtering: "
            f"effective_start={effective_start}, effective_end={effective_end}"
        )

    info.update(
        {
            "welding_start": int(welding_start),
            "welding_end": int(welding_end),
            "effective_start": int(effective_start),
            "effective_end": int(effective_end),
        }
    )
    return effective_start, effective_end, info


def discover_sessions(data_root: Path, top_level_dirs: Sequence[str], camera_dirs: Sequence[str]) -> list[Path]:
    roots = [data_root / name for name in top_level_dirs] if top_level_dirs else [data_root]
    sessions: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for control_path in root.rglob("control_cmd/control_speed.csv"):
            session_dir = control_path.parent.parent
            if session_dir in seen:
                continue
            if all((session_dir / camera).is_dir() for camera in camera_dirs):
                sessions.append(session_dir)
                seen.add(session_dir)
    return sorted(sessions, key=lambda p: str(p))


def split_sessions(
    sessions: Sequence[Path],
    val_session_count: int,
    val_ratio: float,
    val_seed: int,
) -> tuple[list[Path], list[Path]]:
    if not sessions:
        return [], []
    rng = random.Random(val_seed)
    shuffled = list(sessions)
    rng.shuffle(shuffled)

    if val_session_count > 0:
        n_val = min(val_session_count, len(shuffled))
    elif val_ratio > 0:
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
    else:
        n_val = 0
    val_set = set(shuffled[:n_val])
    train = [s for s in sessions if s not in val_set]
    val = [s for s in sessions if s in val_set]
    return train, val


def build_intervals(
    session_dir: Path,
    primary_camera_dir: Path,
    manual_arc_buffer_us: int,
    verify_images: bool,
    bad_images: list[dict],
) -> tuple[list[dict], np.ndarray, dict[str, int | None]]:
    control_ts, control_actions = load_control(session_dir / "control_cmd" / "control_speed.csv")
    image_ts = load_image_timestamps(primary_camera_dir, verify_images=verify_images, bad_images=bad_images)
    if image_ts.size < 2:
        raise RuntimeError(f"Not enough timestamped JPEGs in {primary_camera_dir}")

    effective_start, effective_end, range_info = compute_effective_range(
        session_dir=session_dir,
        control_ts=control_ts,
        manual_arc_buffer_us=manual_arc_buffer_us,
    )
    image_ts = image_ts[(image_ts >= effective_start) & (image_ts <= effective_end)]
    if image_ts.size < 2:
        raise RuntimeError("No overlapping image range after effective-range filtering")

    intervals: list[dict] = []
    for t_prev, t_curr in zip(image_ts[:-1], image_ts[1:]):
        left = np.searchsorted(control_ts, int(t_prev), side="right")
        right = np.searchsorted(control_ts, int(t_curr), side="right")
        if right <= left:
            continue
        action = control_actions[left:right].mean(axis=0)
        intervals.append(
            {
                "obs_image": f"{int(t_prev)}.jpg",
                "next_image": f"{int(t_curr)}.jpg",
                "obs_ts": int(t_prev),
                "next_ts": int(t_curr),
                "action": action.tolist(),
            }
        )
    if not intervals:
        raise RuntimeError("No frame intervals have matching control commands")
    return intervals, image_ts, range_info


def pad_action(action: Sequence[float], action_dim: int) -> list[float]:
    values = [float(v) for v in action]
    if len(values) > action_dim:
        raise RuntimeError(f"Action has dim {len(values)}, larger than requested action_dim={action_dim}")
    return values + [0.0] * (action_dim - len(values))


def sequence_indices(
    num_intervals: int,
    num_intervals_per_sequence: int,
    fps_downsample_ratio: int,
    start_frame_interval: int,
) -> Iterable[list[int]]:
    """Legacy fixed-window iterator. Used only by the rollout index builder."""
    max_start = num_intervals - num_intervals_per_sequence * fps_downsample_ratio
    for start in range(0, max_start + 1, start_frame_interval):
        indices = list(
            range(start, start + num_intervals_per_sequence * fps_downsample_ratio, fps_downsample_ratio)
        )
        if len(indices) == num_intervals_per_sequence:
            yield indices
