#!/usr/bin/env python3
"""Convert timestamped Brush Pen sessions to Ctrl-World latent format.

The full-rate ``camera_pool`` stream defines the output timeline after frames
earlier than the first ``camera_paper_aruco`` frame are removed. Each remaining
pool frame is paired with the latest paper-camera frame that is not in the
future and the nearest TCP pose. Camera views are VAE encoded independently;
repeated paper-camera matches reuse the same latent.

Execution example:

CUDA_VISIBLE_DEVICES=4 python -m ctrl_world.scripts.convert_brush_pen_to_ctrlworld \
  --src-root /mnt/data/lcx/data/brush/cut-copybook/ \
  --dataset-root /mnt/data/lcx/data/brush/cut-copybook/ctrlworld_dataset \
  --meta-root /mnt/data/lcx/data/brush/cut-copybook/ctrlworld_meta \
  --dataset-name brush_pen \
  --instruction "fill the printed shape with the brush" \
  --svd-model-path /mnt/data/lcx/models/stabilityai/stable-video-diffusion-img2vid \
  --batch-size 32 \
  --resume

"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
TIMESTAMP_UNITS_PER_SECOND = 1_000_000.0


def _image_timestamp(path: Path) -> int:
    return int(path.name.split(".", 1)[0])


def _list_timestamped_images(directory: Path) -> tuple[np.ndarray, list[Path]]:
    items: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem.endswith("_400x320"):
            continue
        try:
            items.append((_image_timestamp(path), path))
        except ValueError:
            continue
    items.sort(key=lambda item: (item[0], item[1].name))
    if not items:
        raise RuntimeError(f"No timestamped images found in {directory}")
    return (
        np.asarray([item[0] for item in items], dtype=np.int64),
        [item[1] for item in items],
    )


def _load_pose_csv(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    rows: list[tuple[int, list[float]]] = []
    bad_rows = 0
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            if len(row) < 7:
                bad_rows += 1
                continue
            try:
                timestamp = int(row[0])
                pose = [float(value) for value in row[1:7]]
            except ValueError:
                # Some recordings contain the header after an initial data row.
                if row[0].strip().lower() != "timestamp":
                    bad_rows += 1
                continue
            if not np.isfinite(pose).all():
                bad_rows += 1
                continue
            rows.append((timestamp, pose))
    if not rows:
        raise RuntimeError(f"No valid poses found in {path}")
    rows.sort(key=lambda item: item[0])
    timestamps = np.asarray([item[0] for item in rows], dtype=np.int64)
    poses = np.asarray([item[1] for item in rows], dtype=np.float32)
    # Keep the latest value for duplicate timestamps.
    keep = np.r_[timestamps[1:] != timestamps[:-1], True]
    return timestamps[keep], poses[keep], bad_rows


def _nearest_indices(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    if reference.ndim != 1 or reference.size == 0:
        raise ValueError("reference timestamps must be a non-empty 1D array")
    positions = np.searchsorted(reference, query, side="left")
    right = np.clip(positions, 0, reference.size - 1)
    left = np.clip(positions - 1, 0, reference.size - 1)
    choose_left = np.abs(query - reference[left]) <= np.abs(reference[right] - query)
    return np.where(choose_left, left, right).astype(np.int64)


def _latest_not_after_indices(
    reference: np.ndarray, query: np.ndarray
) -> np.ndarray:
    if reference.ndim != 1 or reference.size == 0:
        raise ValueError("reference timestamps must be a non-empty 1D array")
    indices = np.searchsorted(reference, query, side="right") - 1
    if np.any(indices < 0):
        raise ValueError("query timestamps must not precede the first reference")
    return indices.astype(np.int64)


def _estimate_fps(timestamps: np.ndarray) -> float:
    deltas = np.diff(timestamps)
    deltas = deltas[deltas > 0]
    if deltas.size == 0:
        return 0.0
    return float(TIMESTAMP_UNITS_PER_SECOND / np.median(deltas))


def _discover_sessions(src_root: Path) -> list[Path]:
    sessions = []
    for meta_path in src_root.glob("*/*/session_meta.json"):
        session = meta_path.parent
        if (
            (session / "camera_pool").is_dir()
            and (session / "camera_paper_aruco").is_dir()
            and (session / "robot_state" / "tool_pose.csv").is_file()
        ):
            sessions.append(session)
    return sorted(sessions, key=lambda path: str(path.relative_to(src_root)))


def _split_sessions(
    sessions: list[Path], val_session_count: int, val_ratio: float, seed: int
) -> set[Path]:
    if len(sessions) < 2:
        return set()
    if val_session_count > 0:
        count = min(val_session_count, len(sessions) - 1)
    else:
        count = min(max(1, int(round(len(sessions) * val_ratio))), len(sessions) - 1)
    shuffled = list(sessions)
    random.Random(seed).shuffle(shuffled)
    return set(shuffled[:count])


def _load_resized_image(path: Path, height: int, width: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = ImageOps.fit(
            image,
            (width, height),
            method=Image.Resampling.BICUBIC,
            centering=(0.5, 0.5),
        )
        array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def _encode_paths(
    paths: list[Path],
    vae,
    height: int,
    width: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    latents: list[torch.Tensor] = []
    vae_dtype = next(vae.parameters()).dtype
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            pixels = torch.stack(
                [_load_resized_image(path, height, width) for path in batch_paths]
            ).to(device=device, dtype=vae_dtype)
            latent = vae.encode(pixels).latent_dist.sample()
            latent = latent.mul(vae.config.scaling_factor).cpu()
            latents.append(latent)
    return torch.cat(latents, dim=0)


def _percentiles(values: Iterable[np.ndarray]) -> dict[str, list[float]]:
    arrays = list(values)
    if not arrays:
        raise RuntimeError("No training actions available for stat.json")
    merged = np.concatenate(arrays, axis=0)
    return {
        "state_01": np.percentile(merged, 1, axis=0).tolist(),
        "state_99": np.percentile(merged, 99, axis=0).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--meta-root", required=True)
    parser.add_argument("--dataset-name", default="brush_pen")
    parser.add_argument("--svd-model-path", required=True)
    parser.add_argument(
        "--instruction", default="fill the printed shape with the brush"
    )
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--val-session-count", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.167)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument(
        "--warn-paper-age-ms",
        "--warn-paper-gap-ms",
        "--warn-3d-gap-ms",
        dest="warn_paper_age_ms",
        type=float,
        default=300.0,
        help=(
            "Warn when the latest causal paper-camera frame is older than "
            "this many milliseconds. The older gap option names are retained "
            "as aliases."
        ),
    )
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.height % 8 or args.width % 8:
        raise ValueError("height and width must be divisible by 8")
    if args.batch_size <= 0 or args.sample_stride <= 0:
        raise ValueError("batch-size and sample-stride must be positive")

    src_root = Path(args.src_root)
    sessions = _discover_sessions(src_root)
    if args.max_sessions > 0:
        sessions = sessions[: args.max_sessions]
    if not sessions:
        raise RuntimeError(f"No Brush Pen sessions found under {src_root}")
    val_sessions = _split_sessions(
        sessions, args.val_session_count, args.val_ratio, args.split_seed
    )

    dataset_dir = Path(args.dataset_root) / args.dataset_name
    meta_dir = Path(args.meta_root) / args.dataset_name
    for split in ("train", "val"):
        (dataset_dir / "annotation" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "latent_videos" / split).mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    from diffusers.models import AutoencoderKLTemporalDecoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        args.svd_model_path, subfolder="vae"
    ).to(device)
    vae.eval()

    train_samples: list[dict] = []
    val_samples: list[dict] = []
    train_actions: list[np.ndarray] = []
    session_summaries: list[dict] = []
    warn_age_units = args.warn_paper_age_ms * TIMESTAMP_UNITS_PER_SECOND / 1000.0

    for episode_id, session in enumerate(sessions):
        split = "val" if session in val_sessions else "train"
        episode_name = str(episode_id)
        ann_path = dataset_dir / "annotation" / split / f"{episode_name}.json"
        latent_dir = dataset_dir / "latent_videos" / split / episode_name
        pool_latent_path = latent_dir / "0.pt"
        paper_latent_path = latent_dir / "1.pt"

        pool_ts, pool_paths = _list_timestamped_images(session / "camera_pool")
        paper_ts, paper_paths = _list_timestamped_images(
            session / "camera_paper_aruco"
        )
        raw_pool_frame_count = len(pool_ts)
        first_valid_pool_idx = int(
            np.searchsorted(pool_ts, paper_ts[0], side="left")
        )
        pool_ts = pool_ts[first_valid_pool_idx:]
        pool_paths = pool_paths[first_valid_pool_idx:]
        if not pool_paths:
            raise RuntimeError(
                f"No pool frames at or after the first paper frame in {session}"
            )
        dropped_pool_frame_count = raw_pool_frame_count - len(pool_ts)
        pose_ts, poses, bad_pose_rows = _load_pose_csv(
            session / "robot_state" / "tool_pose.csv"
        )
        paper_idx = _latest_not_after_indices(paper_ts, pool_ts)
        pose_idx = _nearest_indices(pose_ts, pool_ts)
        paper_age = pool_ts - paper_ts[paper_idx]
        pose_gap = np.abs(pool_ts - pose_ts[pose_idx])
        action7 = np.concatenate(
            [poses[pose_idx], np.zeros((len(pool_ts), 1), dtype=np.float32)], axis=1
        )

        resume_compatible = False
        if (
            args.resume
            and ann_path.exists()
            and pool_latent_path.exists()
            and paper_latent_path.exists()
        ):
            previous_ann = json.loads(ann_path.read_text(encoding="utf-8"))
            resume_compatible = previous_ann.get("source", {}).get(
                "camera_order"
            ) == ["camera_pool", "camera_paper_aruco"]
            if not resume_compatible:
                print(f"[resume] Camera order changed; re-encoding {session}")

        if resume_compatible:
            pool_latent = torch.load(pool_latent_path, map_location="cpu")
            paper_latent = torch.load(paper_latent_path, map_location="cpu")
            if len(pool_latent) != len(pool_ts) or len(paper_latent) != len(pool_ts):
                raise RuntimeError(f"Resume length mismatch for {session}")
        else:
            pool_latent = _encode_paths(
                pool_paths, vae, args.height, args.width, args.batch_size, device
            )
            unique_paper_idx, inverse_paper_idx = np.unique(
                paper_idx, return_inverse=True
            )
            unique_paper_latent = _encode_paths(
                [paper_paths[int(index)] for index in unique_paper_idx],
                vae,
                args.height,
                args.width,
                args.batch_size,
                device,
            )
            paper_latent = unique_paper_latent[
                torch.from_numpy(inverse_paper_idx).long()
            ]
            latent_dir.mkdir(parents=True, exist_ok=True)
            torch.save(pool_latent, pool_latent_path)
            torch.save(paper_latent, paper_latent_path)

        if pool_latent.shape[0] != len(pool_ts) or paper_latent.shape[0] != len(pool_ts):
            raise RuntimeError(f"Latent alignment failed for {session}")

        rel_session = str(session.relative_to(src_root))
        ann = {
            "texts": [args.instruction],
            "episode_id": episode_id,
            "success": 1,
            "video_length": len(pool_ts),
            "state_length": len(pool_ts),
            "raw_length": len(pool_ts),
            "videos": [],
            "latent_videos": [
                {"latent_video_path": f"latent_videos/{split}/{episode_name}/0.pt"},
                {"latent_video_path": f"latent_videos/{split}/{episode_name}/1.pt"},
            ],
            "states": action7.tolist(),
            "observation.state.cartesian_position": action7[:, :6].tolist(),
            "observation.state.gripper_position": action7[:, 6].tolist(),
            "source": {
                "session": rel_session,
                "camera_order": ["camera_pool", "camera_paper_aruco"],
                "paper_alignment": "latest_not_after_pool",
                "raw_pool_frame_count": raw_pool_frame_count,
                "dropped_pool_frames_before_paper": dropped_pool_frame_count,
                "pool_frame_names": [path.name for path in pool_paths],
                "paper_frame_names": [
                    paper_paths[int(index)].name for index in paper_idx
                ],
                "pool_timestamps": pool_ts.tolist(),
                "paper_age_us": paper_age.tolist(),
                "pose_gap_us": pose_gap.tolist(),
            },
        }
        ann_path.write_text(
            json.dumps(ann, ensure_ascii=False), encoding="utf-8"
        )

        samples = val_samples if split == "val" else train_samples
        samples.extend(
            {"episode_id": episode_id, "frame_ids": [frame_id]}
            for frame_id in range(0, len(pool_ts), args.sample_stride)
        )
        if split == "train":
            train_actions.append(action7)

        over_age = int(np.count_nonzero(paper_age > warn_age_units))
        summary = {
            "episode_id": episode_id,
            "session": rel_session,
            "split": split,
            "raw_pool_frame_count": raw_pool_frame_count,
            "dropped_pool_frames_before_paper": dropped_pool_frame_count,
            "num_pool_frames": len(pool_ts),
            "num_paper_frames": len(paper_ts),
            "num_unique_paper_matches": int(np.unique(paper_idx).size),
            "repeated_paper_ratio": float(1.0 - np.unique(paper_idx).size / len(pool_ts)),
            "pool_fps": _estimate_fps(pool_ts),
            "max_paper_age_ms": float(paper_age.max() / 1000.0),
            "p95_paper_age_ms": float(np.percentile(paper_age, 95) / 1000.0),
            "num_paper_age_warnings": over_age,
            "max_pose_gap_ms": float(pose_gap.max() / 1000.0),
            "bad_pose_rows": bad_pose_rows,
        }
        session_summaries.append(summary)
        print(
            f"[{split}] {rel_session}: pool={len(pool_ts)} "
            f"(dropped_before_paper={dropped_pool_frame_count}), paper={len(paper_ts)}, "
            f"fps={summary['pool_fps']:.2f}, repeated_paper={summary['repeated_paper_ratio']:.1%}, "
            f"paper_age>={args.warn_paper_age_ms:g}ms: {over_age}"
        )

    (meta_dir / "train_sample.json").write_text(
        json.dumps(train_samples, ensure_ascii=False), encoding="utf-8"
    )
    (meta_dir / "val_sample.json").write_text(
        json.dumps(val_samples, ensure_ascii=False), encoding="utf-8"
    )
    (meta_dir / "stat.json").write_text(
        json.dumps(_percentiles(train_actions), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pool_fps_values = [item["pool_fps"] for item in session_summaries if item["pool_fps"] > 0]
    summary = {
        "dataset_dir": str(dataset_dir.resolve()),
        "meta_dir": str(meta_dir.resolve()),
        "num_sessions": len(sessions),
        "num_train_sessions": len(sessions) - len(val_sessions),
        "num_val_sessions": len(val_sessions),
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "num_cams": 2,
        "camera_order": ["camera_pool", "camera_paper_aruco"],
        "action_dim": 7,
        "down_sample": 1,
        "height": args.height,
        "width": args.width,
        "sample_stride": args.sample_stride,
        "paper_alignment": "latest_not_after_pool",
        "warn_paper_age_ms": args.warn_paper_age_ms,
        "recommended_fps": float(np.median(pool_fps_values)),
        "sessions": session_summaries,
    }
    (meta_dir / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "sessions"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
