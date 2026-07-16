#!/usr/bin/env python3
"""
Convert LIBERO Spatial HDF5 dataset into Ctrl-World training format.

Outputs:
  - <dataset_root>/<dataset_name>/annotation/{train,val}/{episode_id}.json
  - <dataset_root>/<dataset_name>/latent_videos/{train,val}/{episode_id}/{cam}.pt
  - <dataset_root>/<dataset_name>/videos/{train,val}/{episode_id}/{cam}.mp4 (optional)
  - <meta_root>/<dataset_name>/{train_sample.json,val_sample.json,stat.json}

This script does not modify source HDF5 files.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


def _sorted_demo_names(data_group) -> List[str]:
    def demo_key(name: str) -> int:
        m = re.match(r"demo_(\d+)$", name)
        return int(m.group(1)) if m else 10**9

    return sorted([k for k in data_group.keys() if k.startswith("demo_")], key=demo_key)


def _task_instruction_from_filename(path: Path) -> str:
    text = path.stem
    if text.endswith("_demo"):
        text = text[: -len("_demo")]
    text = text.replace("_", " ").strip()
    return text


def _val_demo_indices(total: int, val_ratio: float) -> set:
    """Return the set of demo indices (0-based) that go into val split."""
    n_val = max(1, int(round(total * val_ratio)))
    return set(range(total - n_val, total))


def _encode_rgb_to_latent(
    rgb_frames: np.ndarray,
    vae,
    target_size: Tuple[int, int],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    # rgb_frames: (T, H, W, 3), uint8
    x = torch.from_numpy(rgb_frames).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
    x = torch.nn.functional.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
    x = x.to(device)

    latents: List[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch_size):
            chunk = x[i : i + batch_size]
            latent = vae.encode(chunk).latent_dist.sample().mul_(vae.config.scaling_factor).cpu()
            latents.append(latent)
    return torch.cat(latents, dim=0)


def _gripper_to_scalar(gripper_states: np.ndarray) -> np.ndarray:
    # LIBERO often stores gripper as shape (T, 2). Keep one scalar for Ctrl-World action_dim=7.
    if gripper_states.ndim == 1:
        return gripper_states.astype(np.float64)
    if gripper_states.ndim == 2 and gripper_states.shape[1] >= 1:
        return gripper_states[:, -1].astype(np.float64)
    raise ValueError(f"Unsupported gripper_states shape: {gripper_states.shape}")


def _policy_eef_pos_action(actions: np.ndarray) -> np.ndarray:
    """OpenVLA EEF_POS action: delta xyz/rpy in columns 0:6, absolute gripper in column 6."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] < 7:
        raise ValueError(f"Expected policy actions with shape (T, >=7), got {actions.shape}")
    return actions[:, :7]


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert libero_spatial HDF5 to Ctrl-World format")
    parser.add_argument("--src-root", type=str, required=True, default="/cpfs01/jinshiji_workspace/dataset/libero_spatial", help="Path to libero_spatial root")
    parser.add_argument("--dataset-root", type=str, required=True, help="Output dataset root (parent of dataset_name)")
    parser.add_argument("--meta-root", type=str, required=True, help="Output meta root (parent of dataset_name)")
    parser.add_argument("--dataset-name", type=str, default="libero_spatial")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of demos per task held out as val (last N demos). Default: 0.1 (10%%)",
    )
    parser.add_argument("--svd-model-path", type=str, required=True, help="Path to stable-video-diffusion model folder")
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=64, help="VAE encode batch size")
    parser.add_argument("--sample-stride", type=int, default=1, help="Stride for frame_ids in train/val sample json")
    parser.add_argument(
        "--save-videos",
        action="store_true",
        help="Also save resized mp4 videos (not required by training)",
    )
    parser.add_argument(
        "--down-sample-hint",
        type=int,
        default=1,
        help="Write this value into conversion summary for training config reference",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume conversion by reusing existing episode outputs",
    )
    parser.add_argument(
        "--action-cond-source",
        type=str,
        choices=["policy_action", "eef_pose"],
        default="policy_action",
        help=(
            "Which 7D signal is used for WM action conditioning and stat.json. "
            "policy_action uses LIBERO demo/actions as OpenVLA EEF_POS "
            "(0:6 delta xyz/rpy, 6 absolute gripper). eef_pose keeps the legacy "
            "absolute end-effector pose + gripper condition."
        ),
    )
    args = parser.parse_args()

    src_root = Path(args.src_root)
    if not src_root.is_dir():
        raise FileNotFoundError(f"src root not found: {src_root}")

    dataset_dir = Path(args.dataset_root) / args.dataset_name
    meta_dir = Path(args.meta_root) / args.dataset_name
    for p in [
        dataset_dir / "annotation" / "train",
        dataset_dir / "annotation" / "val",
        dataset_dir / "latent_videos" / "train",
        dataset_dir / "latent_videos" / "val",
        meta_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)

    task_files = sorted(src_root.glob("*.hdf5"))
    if not task_files:
        raise ValueError("No .hdf5 files found under src_root")
    print(f"[info] total task files: {len(task_files)}")
    print(f"[info] val_ratio: {args.val_ratio} (last {args.val_ratio*100:.0f}% demos per task -> val)")
    print(f"[info] action_cond_source: {args.action_cond_source}")
    if args.resume:
        print("[info] resume mode enabled: existing episodes will be skipped")

    import h5py
    from diffusers.models import AutoencoderKLTemporalDecoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = AutoencoderKLTemporalDecoder.from_pretrained(args.svd_model_path, subfolder="vae").to(device)
    vae.eval()

    train_samples: List[Dict] = []
    val_samples: List[Dict] = []
    train_actions_all: List[np.ndarray] = []

    episode_id = 0
    stats = {
        "train_episodes": 0,
        "val_episodes": 0,
        "train_samples": 0,
        "val_samples": 0,
        "num_tasks": len(task_files),
        "val_ratio": args.val_ratio,
        "resumed_episodes": 0,
        "skipped_bad_tasks": 0,
        "skipped_bad_demos": 0,
    }

    if args.save_videos:
        import mediapy
    else:
        mediapy = None

    for task_file in task_files:
        instruction = _task_instruction_from_filename(task_file)

        try:
            f = h5py.File(task_file, "r")
        except Exception as e:
            print(f"[warn] failed to open task file {task_file}: {e}. skip.")
            stats["skipped_bad_tasks"] += 1
            continue

        with f:
            if "data" not in f:
                print(f"[warn] task file has no 'data' group: {task_file}. skip.")
                stats["skipped_bad_tasks"] += 1
                continue

            data_group = f["data"]
            demo_names = _sorted_demo_names(data_group)
            val_indices = _val_demo_indices(len(demo_names), args.val_ratio)
            n_val = len(val_indices)
            print(f"[task] {task_file.name}: {len(demo_names)} demos, {len(demo_names)-n_val} train / {n_val} val")
            for demo_idx, demo_name in enumerate(demo_names):
                split = "val" if demo_idx in val_indices else "train"
                episode_str = str(episode_id)
                ann_path = dataset_dir / "annotation" / split / f"{episode_str}.json"
                latent_dir = dataset_dir / "latent_videos" / split / episode_str
                latent_path0 = latent_dir / "0.pt"
                latent_path1 = latent_dir / "1.pt"

                if args.resume and ann_path.exists() and latent_path0.exists() and latent_path1.exists():
                    try:
                        ann_existing = json.loads(ann_path.read_text(encoding="utf-8"))
                        video_length = int(ann_existing["video_length"])
                        target_samples = val_samples if split == "val" else train_samples
                        for frame_id in range(0, video_length, args.sample_stride):
                            target_samples.append({"episode_id": episode_id, "frame_ids": [int(frame_id)]})
                        if split == "train":
                            if args.action_cond_source == "policy_action":
                                action7 = np.array(ann_existing["actions"], dtype=np.float64)
                            else:
                                action7 = np.array(ann_existing["states"], dtype=np.float64)
                            if action7.ndim != 2 or action7.shape[1] != 7:
                                raise ValueError(f"invalid action shape in {ann_path}: {action7.shape}")
                            train_actions_all.append(action7)
                            stats["train_episodes"] += 1
                        else:
                            stats["val_episodes"] += 1
                        stats["resumed_episodes"] += 1
                        episode_id += 1
                        continue
                    except Exception as e:
                        print(f"[warn] resume read failed for {ann_path}: {e}. reprocess this episode.")

                try:
                    demo = data_group[demo_name]
                    obs = demo["obs"]

                    actions = np.array(demo["actions"])
                    ee_pos = np.array(obs["ee_pos"])
                    ee_ori = np.array(obs["ee_ori"])
                    joint_states = np.array(obs["joint_states"])
                    gripper_states = np.array(obs["gripper_states"])
                    rgb0 = np.array(obs["agentview_rgb"])
                    rgb1 = np.array(obs["eye_in_hand_rgb"])

                    if not (len(actions) == len(ee_pos) == len(ee_ori) == len(joint_states) == len(gripper_states) == len(rgb0) == len(rgb1)):
                        raise ValueError(f"length mismatch in {task_file.name}/{demo_name}")

                    cartesian = np.concatenate([ee_pos, ee_ori], axis=-1).astype(np.float64)
                    gripper_scalar = _gripper_to_scalar(gripper_states)
                    eef_pose7 = np.concatenate([cartesian, gripper_scalar[:, None]], axis=-1)
                    policy_action7 = _policy_eef_pos_action(actions)
                    action7 = policy_action7 if args.action_cond_source == "policy_action" else eef_pose7

                    latent0 = _encode_rgb_to_latent(
                        rgb0, vae=vae, target_size=(args.height, args.width), batch_size=args.batch_size, device=device
                    )
                    latent1 = _encode_rgb_to_latent(
                        rgb1, vae=vae, target_size=(args.height, args.width), batch_size=args.batch_size, device=device
                    )
                    if latent0.shape[0] != latent1.shape[0]:
                        raise ValueError(f"latent length mismatch in {task_file.name}/{demo_name}")
                    video_length = int(latent0.shape[0])

                    latent_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(latent0, latent_path0)
                    torch.save(latent1, latent_path1)

                    videos_meta = []
                    if args.save_videos:
                        video_dir = dataset_dir / "videos" / split / episode_str
                        video_dir.mkdir(parents=True, exist_ok=True)
                        for cam_id, rgb in enumerate([rgb0, rgb1]):
                            x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
                            x = torch.nn.functional.interpolate(x, size=(args.height, args.width), mode="bilinear", align_corners=False)
                            x = (x * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
                            video_path = video_dir / f"{cam_id}.mp4"
                            mediapy.write_video(str(video_path), x, fps=5)
                            videos_meta.append({"video_path": f"videos/{split}/{episode_str}/{cam_id}.mp4"})

                    ann = {
                        "texts": [instruction],
                        "episode_id": episode_id,
                        "success": int(np.array(demo["dones"])[-1]) if "dones" in demo else 1,
                        "video_length": video_length,
                        "state_length": int(cartesian.shape[0]),
                        "raw_length": int(cartesian.shape[0]),
                        "videos": videos_meta,
                        "latent_videos": [
                            {"latent_video_path": f"latent_videos/{split}/{episode_str}/0.pt"},
                            {"latent_video_path": f"latent_videos/{split}/{episode_str}/1.pt"},
                        ],
                        "states": eef_pose7.tolist(),
                        "actions": policy_action7.tolist(),
                        "action_format": {
                            "actions": "EEF_POS: columns 0-5 are delta xyz/rpy, column 6 is absolute gripper",
                            "states": "absolute end-effector xyz/rpy plus gripper",
                            "wm_action_condition": args.action_cond_source,
                        },
                        "observation.state.cartesian_position": cartesian.tolist(),
                        "observation.state.joint_position": joint_states.tolist(),
                        "observation.state.gripper_position": gripper_scalar.tolist(),
                    }
                    ann_path.write_text(json.dumps(ann, ensure_ascii=False, indent=2), encoding="utf-8")

                    target_samples = val_samples if split == "val" else train_samples
                    for frame_id in range(0, video_length, args.sample_stride):
                        target_samples.append({"episode_id": episode_id, "frame_ids": [int(frame_id)]})

                    if split == "train":
                        train_actions_all.append(action7)
                        stats["train_episodes"] += 1
                    else:
                        stats["val_episodes"] += 1

                    episode_id += 1
                except Exception as e:
                    stats["skipped_bad_demos"] += 1
                    print(f"[warn] failed to read/process {task_file.name}/{demo_name}: {e}. skip.")
                    for p in [ann_path, latent_path0, latent_path1]:
                        try:
                            if p.exists():
                                p.unlink()
                        except Exception:
                            pass
                    try:
                        if latent_dir.exists() and not any(latent_dir.iterdir()):
                            latent_dir.rmdir()
                    except Exception:
                        pass
                    continue

    stats["train_samples"] = len(train_samples)
    stats["val_samples"] = len(val_samples)

    if not train_actions_all:
        raise ValueError("No training episodes found; cannot compute stat.json")
    train_actions_np = np.concatenate(train_actions_all, axis=0)
    state_01 = np.percentile(train_actions_np, 1, axis=0).tolist()
    state_99 = np.percentile(train_actions_np, 99, axis=0).tolist()

    (meta_dir / "train_sample.json").write_text(json.dumps(train_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    (meta_dir / "val_sample.json").write_text(json.dumps(val_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    (meta_dir / "stat.json").write_text(
        json.dumps(
            {
                "state_01": state_01,
                "state_99": state_99,
                "action_cond_source": args.action_cond_source,
                "action_cond_key": "actions" if args.action_cond_source == "policy_action" else "eef_pose",
                "action_format": "EEF_POS delta xyz/rpy + absolute gripper"
                if args.action_cond_source == "policy_action"
                else "absolute eef xyz/rpy + gripper",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = {
        **stats,
        "dataset_dir": str(dataset_dir.resolve()),
        "meta_dir": str(meta_dir.resolve()),
        "action_cond_source": args.action_cond_source,
        "action_cond_key": "actions" if args.action_cond_source == "policy_action" else "eef_pose",
        "sample_stride": args.sample_stride,
        "num_cams": 2,
        "down_sample_hint": args.down_sample_hint,
        "latent_hw_per_camera": [args.height // 8, args.width // 8],
    }
    (meta_dir / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
