#!/usr/bin/env python3
"""Inspect converted Brush Pen alignment, actions, and latent tensors."""

# This module lives with the other executable tools under ``ctrl_world.scripts``.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps


def _load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _preview(
    source_root: Path,
    annotation: dict,
    output_path: Path,
    count: int,
) -> None:
    source = annotation["source"]
    session = source_root / source["session"]
    pool_names = source["pool_frame_names"]
    paper_names = source["paper_frame_names"]
    count = min(count, len(pool_names))
    indices = np.linspace(0, len(pool_names) - 1, count, dtype=int)
    rows = []
    for index in indices:
        images = []
        for directory, names in (
            ("camera_pool", pool_names),
            ("camera_paper_aruco", paper_names),
        ):
            with Image.open(session / directory / names[index]) as image:
                images.append(
                    ImageOps.fit(
                        image.convert("RGB"),
                        (320, 192),
                        method=Image.Resampling.BICUBIC,
                    )
                )
        row = Image.new("RGB", (640, 216), "black")
        row.paste(images[0], (0, 24))
        row.paste(images[1], (320, 24))
        draw = ImageDraw.Draw(row)
        paper_ages = source.get("paper_age_us", source.get("paper_gap_us", []))
        age_ms = paper_ages[index] / 1000.0
        draw.text((4, 4), f"frame={index} paper_age={age_ms:.1f}ms", fill="white")
        rows.append(row)
    canvas = Image.new("RGB", (640, 216 * len(rows)), "black")
    for row_index, row in enumerate(rows):
        canvas.paste(row, (0, row_index * 216))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--meta-root", required=True)
    parser.add_argument("--dataset-name", default="brush_pen")
    parser.add_argument("--source-root", default=None)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--episode-id", type=int, default=None)
    parser.add_argument("--preview-output", default=None)
    parser.add_argument("--preview-count", type=int, default=6)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_root) / args.dataset_name
    meta_dir = Path(args.meta_root) / args.dataset_name
    samples = _load_json(meta_dir / f"{args.split}_sample.json")
    episode_ids = sorted({int(sample["episode_id"]) for sample in samples})
    if not episode_ids:
        raise RuntimeError(f"No {args.split} samples found")
    episode_id = args.episode_id if args.episode_id is not None else episode_ids[0]
    annotation_path = (
        dataset_dir / "annotation" / args.split / f"{episode_id}.json"
    )
    annotation = _load_json(annotation_path)
    latents = []
    for camera in annotation["latent_videos"]:
        latent_path = dataset_dir / camera["latent_video_path"]
        latents.append(torch.load(latent_path, map_location="cpu"))

    actions = np.asarray(annotation["states"], dtype=np.float32)
    source = annotation.get("source", {})
    paper_ages = np.asarray(
        source.get("paper_age_us", source.get("paper_gap_us", [])),
        dtype=np.float64,
    )
    pose_gaps = np.asarray(source.get("pose_gap_us", []), dtype=np.float64)
    matched_paper = source.get("paper_frame_names", [])
    report = {
        "annotation": str(annotation_path),
        "video_length": int(annotation["video_length"]),
        "latent_shapes": [list(tensor.shape) for tensor in latents],
        "stacked_sample_shape": [
            min(11, int(annotation["video_length"])),
            int(latents[0].shape[1]),
            int(sum(tensor.shape[2] for tensor in latents)),
            int(latents[0].shape[3]),
        ],
        "action_shape": list(actions.shape),
        "action_min": actions.min(axis=0).tolist(),
        "action_max": actions.max(axis=0).tolist(),
        "unique_paper_frames": len(set(matched_paper)),
        "repeated_paper_ratio": (
            float(1.0 - len(set(matched_paper)) / len(matched_paper))
            if matched_paper
            else None
        ),
        "p95_paper_age_ms": (
            float(np.percentile(paper_ages, 95) / 1000.0)
            if paper_ages.size
            else None
        ),
        "max_paper_age_ms": (
            float(paper_ages.max() / 1000.0) if paper_ages.size else None
        ),
        "max_pose_gap_ms": (
            float(pose_gaps.max() / 1000.0) if pose_gaps.size else None
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.preview_output:
        if not args.source_root:
            raise ValueError("--source-root is required with --preview-output")
        _preview(
            Path(args.source_root),
            annotation,
            Path(args.preview_output),
            args.preview_count,
        )
        print(f"Preview written to {args.preview_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
