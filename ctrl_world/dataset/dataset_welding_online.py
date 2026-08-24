"""Online welding dataset with official Ctrl-World skip-frame sampling.

Index records produced by `ctrl_world/scripts/build_welding_online_index.py` are thin:
each record points at a per-session metadata json (frame timestamps, frame
names, per-frame actions) and an `anchor_idx`. At training time this dataset
builds the history+future index list around the anchor using the same logic
as `dataset/dataset_droid_exp33.py:Dataset_mix`:

  skip      = random.choice(skip_choices)           # default {1, 2}
  skip_his  = skip * skip_his_multiplier            # default 4
  if random() < skip_his_zero_prob:                 # default 0.15
      skip_his = 0
  rgb_id = [anchor - i*skip_his for i in num_history..1] + [anchor]
         + [anchor + i*skip for i in 1..num_frames-1]
  rgb_id = np.clip(rgb_id, 0, frame_len - 1)

Val mode optionally uses deterministic skip=1, skip_his=skip_his_multiplier
for reproducible evaluation.
"""

import bisect
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _normalize_bound(
    data: np.ndarray,
    data_min: np.ndarray,
    data_max: np.ndarray,
    clip_min: float = -1.0,
    clip_max: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    normalized = 2 * (data - data_min) / (data_max - data_min + eps) - 1
    return np.clip(normalized, clip_min, clip_max)


@lru_cache(maxsize=512)
def _camera_timestamp_index(camera_dir: str) -> tuple[tuple[int, ...], tuple[str, ...]]:
    paths = []
    for path in Path(camera_dir).iterdir():
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        try:
            if path.stat().st_size <= 0:
                continue
        except OSError:
            continue
        try:
            timestamp = int(path.stem)
        except ValueError:
            continue
        paths.append((timestamp, str(path)))
    paths.sort(key=lambda item: item[0])
    if not paths:
        raise RuntimeError(f"No timestamped JPEGs found in camera dir: {camera_dir}")
    timestamps, filenames = zip(*paths)
    return timestamps, filenames


def _nearest_frame_path(camera_dir: str, frame_name: str) -> str:
    target_ts = int(Path(frame_name).stem)
    timestamps, filenames = _camera_timestamp_index(camera_dir)
    pos = bisect.bisect_left(timestamps, target_ts)
    if pos <= 0:
        return filenames[0]
    if pos >= len(timestamps):
        return filenames[-1]
    before = timestamps[pos - 1]
    after = timestamps[pos]
    return filenames[pos - 1] if abs(target_ts - before) <= abs(after - target_ts) else filenames[pos]


def _load_frame(path: str, bbox: list[int] | None, size_hw: list[int]) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if bbox is not None:
            x, y, w, h = bbox
            width, height = image.size
            x = max(0, min(int(x), width - 1))
            y = max(0, min(int(y), height - 1))
            w = max(1, min(int(w), width - x))
            h = max(1, min(int(h), height - y))
            image = image.crop((x, y, x + w, y + h))
        out_h, out_w = int(size_hw[0]), int(size_hw[1])
        image = image.resize((out_w, out_h), Image.BILINEAR)
        array = np.asarray(image, dtype=np.uint8).copy()

    tensor = torch.from_numpy(array).permute(2, 0, 1).float()
    return tensor / 255.0 * 2.0 - 1.0


@lru_cache(maxsize=256)
def _load_session_cached(session_path: str) -> dict:
    """Read one session metadata JSON. Cached per-worker."""
    with open(session_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Pre-cast actions for fast index lookup later.
    data["_actions_np"] = np.asarray(data["actions"], dtype=np.float32)
    return data


class WeldingOnlineDataset(Dataset):
    def __init__(self, args, mode: str = "train"):
        super().__init__()
        self.args = args
        self.mode = mode
        index_path = Path(args.train_index_jsonl if mode == "train" else args.val_index_jsonl)
        if not index_path.exists():
            raise FileNotFoundError(f"{mode} index jsonl not found: {index_path}")
        self.index_root = index_path.parent
        self.samples = _load_jsonl(index_path)
        if not self.samples:
            raise RuntimeError(f"No samples found in index jsonl: {index_path}")

        stat_path = Path(args.data_stat_path)
        if not stat_path.exists():
            raise FileNotFoundError(f"stat.json not found: {stat_path}")
        stat = json.loads(stat_path.read_text(encoding="utf-8"))
        self.state_p01 = np.asarray(stat["state_01"], dtype=np.float32)[None, :]
        self.state_p99 = np.asarray(stat["state_99"], dtype=np.float32)[None, :]

        self.num_history = int(args.num_history)
        self.num_frames = int(args.num_frames)
        self.action_dim = int(args.action_dim)
        self.num_cams = int(getattr(args, "num_cams", 2))
        self.max_bad_sample_retries = int(getattr(args, "max_bad_sample_retries", 16))

        # Official Ctrl-World skip parameters (Dataset_mix-equivalent defaults).
        raw_choices = getattr(args, "welding_skip_choices", [1, 2])
        if isinstance(raw_choices, str):
            raw_choices = [int(x) for x in raw_choices.split(",") if x.strip()]
        self.skip_choices = [int(x) for x in raw_choices] or [1, 2]
        self.skip_his_multiplier = int(getattr(args, "welding_skip_his_multiplier", 4))
        self.skip_his_zero_prob = float(getattr(args, "welding_skip_his_zero_prob", 0.15))
        self.deterministic_val_skip = bool(getattr(args, "welding_deterministic_val_skip", True))

        print(
            f"[welding_online] {mode}: {len(self.samples)} anchors from {index_path} | "
            f"skip_choices={self.skip_choices}, skip_his_mult={self.skip_his_multiplier}, "
            f"skip_his_zero_prob={self.skip_his_zero_prob}, "
            f"deterministic_val_skip={self.deterministic_val_skip}"
        )

    def __len__(self):
        return len(self.samples)

    def _resolve_session_path(self, session_path_str: str) -> str:
        """Anchor records store `session_path` relative to the index root."""
        p = Path(session_path_str)
        if not p.is_absolute():
            p = self.index_root / p
        return str(p.resolve())

    def _sample_rgb_ids(self, anchor_idx: int, frame_len: int) -> list[int]:
        if frame_len <= 0:
            raise RuntimeError("session has no frames")
        if self.mode == "val" and self.deterministic_val_skip:
            skip = 1
            skip_his = max(1, self.skip_his_multiplier)
        else:
            skip = random.choice(self.skip_choices)
            skip_his = int(skip * self.skip_his_multiplier)
            if random.random() < self.skip_his_zero_prob:
                skip_his = 0

        rgb_id: list[int] = []
        for i in range(self.num_history, 0, -1):
            rgb_id.append(int(anchor_idx - i * skip_his))
        rgb_id.append(int(anchor_idx))
        for i in range(1, self.num_frames):
            rgb_id.append(int(anchor_idx + i * skip))
        clipped = np.clip(np.array(rgb_id, dtype=np.int64), 0, frame_len - 1)
        return [int(x) for x in clipped.tolist()]

    def _get_item(self, index):
        item = self.samples[index % len(self.samples)]
        session_path = self._resolve_session_path(item["session_path"])
        session = _load_session_cached(session_path)

        frame_timestamps = session["frame_timestamps"]
        frame_names = session["frame_names"]
        camera_dirs = session["camera_dirs"]
        view_bboxes = session.get("view_bboxes") or [None] * len(camera_dirs)
        video_size = session["video_size"]
        actions_np: np.ndarray = session["_actions_np"]

        frame_len = int(len(frame_timestamps))
        if frame_len != actions_np.shape[0] or frame_len != len(frame_names):
            raise ValueError(
                f"session {session.get('session_id')} has inconsistent lengths: "
                f"frames={len(frame_names)}, ts={frame_len}, actions={actions_np.shape[0]}"
            )
        if actions_np.shape[1] != self.action_dim:
            raise ValueError(
                f"session {session.get('session_id')} action dim {actions_np.shape[1]} "
                f"!= configured action_dim {self.action_dim}"
            )
        if len(camera_dirs) < self.num_cams:
            raise ValueError(
                f"Requested num_cams={self.num_cams}, but session has {len(camera_dirs)} cameras"
            )

        anchor_idx = int(item["anchor_idx"])
        rgb_ids = self._sample_rgb_ids(anchor_idx, frame_len)

        frames_by_time: list[torch.Tensor] = []
        for rgb_id in rgb_ids:
            views = []
            for cam_id in range(self.num_cams):
                frame_path = _nearest_frame_path(camera_dirs[cam_id], frame_names[rgb_id])
                views.append(_load_frame(frame_path, view_bboxes[cam_id], video_size))
            frames_by_time.append(torch.cat(views, dim=1))
        pixel = torch.stack(frames_by_time, dim=0)

        action = actions_np[rgb_ids]
        action = _normalize_bound(action, self.state_p01, self.state_p99)

        instruction = item.get("instruction") or session.get("instruction", "welding")
        return {
            "pixel": pixel,
            "action": torch.from_numpy(np.ascontiguousarray(action)).float(),
            "text": instruction,
        }

    def __getitem__(self, index):
        last_error = None
        for retry in range(self.max_bad_sample_retries + 1):
            try:
                return self._get_item(index + retry)
            except (OSError, UnidentifiedImageError, RuntimeError, ValueError) as exc:
                last_error = exc
                continue
        raise RuntimeError(
            f"Failed to load a valid welding sample after {self.max_bad_sample_retries + 1} attempts "
            f"starting at index {index}: {last_error}"
        )
