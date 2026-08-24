
# from openpi.training import config as config_pi
# from openpi.policies import policy_config
# from openpi_client import image_tools
import numpy as np


from accelerate import Accelerator
import torch

import sys, os
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ctrl_world.models.pipeline_stable_video_diffusion import StableVideoDiffusionPipeline
from ctrl_world.models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline
from ctrl_world.models.ctrl_world import CrtlWorld
from ctrl_world.models.utils import key_board_control, get_fk_solution

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import einops
from accelerate import Accelerator
import datetime
import os
from accelerate.logging import get_logger
from tqdm.auto import tqdm
import wandb
import json
from decord import VideoReader, cpu
import swanlab
import mediapy
import sys
from scipy.spatial.transform import Rotation as R
import bisect
from functools import lru_cache
from PIL import Image, ImageDraw



def _episode_sort_key(text):
    try:
        return int(str(text))
    except Exception:
        return str(text)


def _load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=512)
def _camera_timestamp_index(camera_dir):
    paths = []
    for path in Path(camera_dir).iterdir():
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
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


def _nearest_frame_path(camera_dir, frame_name):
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


def _load_welding_frame(path, bbox, size_hw):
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
        return np.asarray(image, dtype=np.uint8).copy()


def _overlay_row_labels(video, top_label, bottom_label):
    if video.ndim != 4 or video.shape[-1] != 3:
        return video
    frame_h = video.shape[1]
    if frame_h % 2 != 0:
        return video

    half_h = frame_h // 2
    labels = ((0, top_label), (half_h, bottom_label))
    labeled = video.copy()
    for frame_idx in range(labeled.shape[0]):
        frame_img = Image.fromarray(labeled[frame_idx])
        draw = ImageDraw.Draw(frame_img)
        for y_offset, text in labels:
            text_pos = (8, y_offset + 8)
            bbox = draw.textbbox(text_pos, text)
            if bbox is not None:
                draw.rectangle(
                    (bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2),
                    fill=(0, 0, 0),
                )
            draw.text(text_pos, text, fill=(255, 255, 0))
        labeled[frame_idx] = np.asarray(frame_img, dtype=np.uint8)
    return labeled


def _legacy_eef_pose_action(anno):
    cartesian = np.array(anno["observation.state.cartesian_position"])
    gripper = np.array(anno.get("observation.state.gripper_position", np.zeros(cartesian.shape[0])))
    if gripper.ndim == 1:
        gripper = gripper[:, None]
    return np.concatenate([cartesian, gripper[:, :1]], axis=-1)


def _annotation_action_condition(anno, action_cond_key="auto"):
    action_key = str(action_cond_key or "auto")
    if action_key == "auto":
        if "actions" in anno:
            action_key = "actions"
        elif "policy_action" in anno:
            action_key = "policy_action"
        elif "states" in anno:
            action_key = "states"
        else:
            action_key = "eef_pose"

    if action_key in {"eef_pose", "cartesian_pose", "legacy_eef_pose"}:
        action = _legacy_eef_pose_action(anno)
    else:
        if action_key not in anno:
            available = ", ".join(sorted(anno.keys()))
            raise KeyError(f"action_cond_key={action_key!r} not found in annotation. Available keys: {available}")
        action = np.array(anno[action_key])

    if action.ndim != 2 or action.shape[-1] != 7:
        raise ValueError(f"Expected 7D action condition from key {action_key!r}, got {action.shape}")
    return action


def _resolve_replay_defaults(args):
    if args.task_type != "replay":
        return args

    if getattr(args, "dataset_type", None) == "welding_online_rollout":
        if not getattr(args, "rollout_index_jsonl", None):
            raise ValueError("--rollout_index_jsonl is required for welding_online_rollout")
        rollout_index_path = Path(args.rollout_index_jsonl)
        if not rollout_index_path.exists():
            raise FileNotFoundError(f"rollout index jsonl not found: {rollout_index_path}")
        if not getattr(args, "data_stat_path", None):
            raise ValueError("--data_stat_path is required for welding_online_rollout")
        if not Path(args.data_stat_path).exists():
            raise FileNotFoundError(f"stat.json not found: {args.data_stat_path}")

        records = _load_jsonl(rollout_index_path)
        if not records:
            raise RuntimeError(f"No records found in rollout index jsonl: {rollout_index_path}")

        available_ids = [str(i) for i in range(len(records))]
        configured_ids = [str(x) for x in getattr(args, "val_id", [])]
        explicit_val_ids = bool(getattr(args, "val_ids", None))
        bad_ids = [x for x in configured_ids if x not in available_ids]
        if explicit_val_ids and configured_ids and bad_ids:
            preview = available_ids[: min(16, len(available_ids))]
            raise ValueError(
                f"--val_ids 中有 id 不在 rollout index 中: {bad_ids}. "
                f"当前共有 {len(available_ids)} 条，示例 id: {preview}"
            )
        if (not configured_ids) or bad_ids:
            max_eps = max(1, int(getattr(args, "max_val_episodes", 3)))
            args.val_id = available_ids[:max_eps]

        n = len(args.val_id)
        raw_starts = getattr(args, "val_start_idxs", None)
        if raw_starts:
            parsed = [int(x) for x in str(raw_starts).split(",")]
            while len(parsed) < n:
                parsed.append(parsed[-1])
            args.start_idx = parsed[:n]
        else:
            args.start_idx = [0] * n
        args.instruction = [records[int(i)].get("instruction", "welding") for i in args.val_id]
        args.num_cams = int(records[int(args.val_id[0])].get("num_views", args.num_cams))
        args.val_dataset_dir = str(rollout_index_path.parent)
        return args

    if not args.dataset_root_path:
        args.dataset_root_path = "/cpfs01/jinshiji_workspace/dataset"
    if not args.dataset_names:
        args.dataset_names = "libero_spatial"

    dataset_name = args.dataset_names.split("+")[0]
    dataset_cfg = args.dataset_cfgs.split("+")[0] if args.dataset_cfgs else dataset_name

    args.val_dataset_dir = os.path.join(args.dataset_root_path, dataset_name)

    meta_candidates = []
    if args.dataset_meta_info_path:
        meta_candidates.append(Path(args.dataset_meta_info_path))
    meta_candidates.append(Path(args.dataset_root_path).parent / "dataset_meta_info")
    meta_candidates.append(Path(__file__).resolve().parents[2] / "dataset_meta_info")
    for meta_root in meta_candidates:
        stat_path = meta_root / dataset_cfg / "stat.json"
        if stat_path.exists():
            args.data_stat_path = str(stat_path)
            break
    if (not getattr(args, "data_stat_path", None)) or (not Path(args.data_stat_path).exists()):
        raise FileNotFoundError(
            f"stat.json not found for dataset_cfg={dataset_cfg}. "
            f"Tried meta roots: {[str(p) for p in meta_candidates]}"
        )

    ann_dir = Path(args.val_dataset_dir) / "annotation" / "val"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"Validation annotation directory not found: {ann_dir}")
    available_ids = sorted([p.stem for p in ann_dir.glob("*.json")], key=_episode_sort_key)
    if not available_ids:
        raise ValueError(f"No validation episodes found under {ann_dir}")

    configured_ids = [str(x) for x in getattr(args, "val_id", [])]
    explicit_val_ids = bool(getattr(args, "val_ids", None))
    bad_ids = [x for x in configured_ids if x not in available_ids]
    if explicit_val_ids and configured_ids and bad_ids:
        preview = available_ids[: min(16, len(available_ids))]
        raise ValueError(
            f"--val_ids 中有 id 不在 annotation/val 下: {bad_ids}. "
            f"当前 val 共 {len(available_ids)} 条，示例 id: {preview}"
        )
    if (not configured_ids) or bad_ids:
        max_eps = max(1, int(getattr(args, "max_val_episodes", 3)))
        args.val_id = available_ids[:max_eps]
        args.instruction = [""] * len(args.val_id)

    # Align start_idx / instruction with val_id (custom --val_ids 时避免沿用 config 里 droid 的 start_idx)
    n = len(args.val_id)
    raw_starts = getattr(args, "val_start_idxs", None)
    if raw_starts:
        parsed = [int(x) for x in str(raw_starts).split(",")]
        while len(parsed) < n:
            parsed.append(parsed[-1])
        args.start_idx = parsed[:n]
    else:
        si = getattr(args, "start_idx", None) or []
        if len(si) != n:
            args.start_idx = [0] * n
        else:
            args.start_idx = list(si[:n])
    if len(getattr(args, "instruction", None) or []) != n:
        args.instruction = [""] * n

    # Auto-detect camera count from converted annotation when available.
    sample_ann = ann_dir / f"{args.val_id[0]}.json"
    if sample_ann.exists():
        with open(sample_ann, "r") as f:
            ann = json.load(f)
        if "latent_videos" in ann and len(ann["latent_videos"]) > 0:
            args.num_cams = len(ann["latent_videos"])

    return args


class agent():
    def __init__(self,args):
          
        # args = Args()
        args.val_model_path = args.ckpt_path
        self.args = args
        self.accelerator = Accelerator()
        self.device = self.accelerator.device
        self.dtype = args.dtype

        # # load pi policy
        # if 'pi05' in args.policy_type:
        #     config = config_pi.get_config("pi05_droid")
        #     checkpoint_dir = '/cephfs/shared/llm/openpi/openpi-assets-preview/checkpoints/pi05_droid' 
        # elif 'pi0fast' in args.policy_type:
        #     config = config_pi.get_config("pi0fast_droid")
        #     checkpoint_dir = '/cephfs/shared/llm/openpi/openpi-assets/checkpoints/pi0fast_droid'
        # elif 'pi0' in args.policy_type:
        #     config = config_pi.get_config("pi0_droid")
        #     checkpoint_dir = '/cephfs/shared/llm/openpi/openpi-assets/checkpoints/pi0_droid'
        # else:
        #     raise ValueError(f"Unknown policy type: {args.policy_type}")
        # self.policy = policy_config.create_trained_policy(config, checkpoint_dir)

        # load ctrl-world model        
        self.model = CrtlWorld(args)
        self.model.load_state_dict(torch.load(args.val_model_path))
        self.model.to(self.accelerator.device).to(self.dtype)
        self.model.eval()
        print("load world model success")
        with open(f"{args.data_stat_path}", 'r') as f:
            data_stat = json.load(f)
            self.state_p01 = np.array(data_stat['state_01'])[None,:]
            self.state_p99 = np.array(data_stat['state_99'])[None,:]
        self.rollout_records = None
        if getattr(args, "dataset_type", None) == "welding_online_rollout":
            self.rollout_records = _load_jsonl(args.rollout_index_jsonl)
        

    def normalize_bound(
        self,
        data: np.ndarray,
        data_min: np.ndarray,
        data_max: np.ndarray,
        clip_min: float = -1,
        clip_max: float = 1,
        eps: float = 1e-8,
    ) -> np.ndarray:
        ndata = 2 * (data - data_min) / (data_max - data_min + eps) - 1
        return np.clip(ndata, clip_min, clip_max)

    def get_welding_rollout_traj_info(self, id, start_idx=0, steps=8):
        args = self.args
        if self.rollout_records is None:
            raise RuntimeError("welding rollout records were not loaded")
        item = self.rollout_records[int(id)]
        length = len(item["actions"])
        skip = args.skip_step
        frames_ids = np.arange(start_idx, start_idx + steps * skip, skip)
        max_ids = np.ones_like(frames_ids) * (length - 1)
        frames_ids = np.min([frames_ids, max_ids], axis=0).astype(int)
        if frames_ids[-1] >= length - 1 and start_idx + steps * skip > length:
            print(
                f"[welding rollout] requested {steps} frames from start_idx={start_idx}, "
                f"but record {id} has {length} frames; tail frames will reuse the last frame."
            )
        print("Ground truth frames ids", frames_ids)

        car_action = np.asarray(item["actions"], dtype=np.float32)[frames_ids]
        joint_pos = np.zeros((car_action.shape[0], 8), dtype=np.float32)
        joint_pos[:, : min(7, car_action.shape[1])] = car_action[:, : min(7, car_action.shape[1])]
        instruction = item.get("instruction", "welding")

        frame_names = item["frame_names"]
        camera_dirs = item["camera_dirs"]
        view_bboxes = item.get("view_bboxes") or [None] * len(camera_dirs)
        video_size = item.get("video_size", [args.height, args.width])

        video_dict = []
        video_latent = []
        vae = self.model.pipeline.vae
        device = self.device
        for cam_id in range(args.num_cams):
            camera_dir = camera_dirs[cam_id]
            bbox = view_bboxes[cam_id] if cam_id < len(view_bboxes) else None
            frames = []
            for frame_idx in frames_ids:
                frame_path = _nearest_frame_path(camera_dir, frame_names[int(frame_idx)])
                frames.append(_load_welding_frame(frame_path, bbox, video_size))
            true_video = np.stack(frames, axis=0)
            video_dict.append(true_video)

            true_video_tensor = torch.from_numpy(true_video).to(self.dtype).to(device)
            x = true_video_tensor.permute(0, 3, 1, 2).to(device) / 255.0 * 2 - 1
            with torch.no_grad():
                batch_size = 32
                latents = []
                for i in range(0, len(x), batch_size):
                    batch = x[i:i + batch_size]
                    latent = vae.encode(batch).latent_dist.sample().mul_(vae.config.scaling_factor)
                    latents.append(latent)
                x = torch.cat(latents, dim=0)
            video_latent.append(x)

        return car_action, joint_pos, video_dict, video_latent, instruction

    def get_traj_info(self, id, start_idx=0, steps=8):
        if getattr(self.args, "dataset_type", None) == "welding_online_rollout":
            return self.get_welding_rollout_traj_info(id, start_idx=start_idx, steps=steps)
        val_dataset_dir = self.args.val_dataset_dir
        args = self.args
        skip = args.skip_step
        num_frames = steps
        annotation_path = f"{val_dataset_dir}/annotation/val/{id}.json"
        with open(annotation_path) as f:
            anno = json.load(f)
            try:
                length = len(anno['action'])
            except:
                length = anno["video_length"]
        frames_ids = np.arange(start_idx, start_idx + num_frames * skip, skip)
        max_ids = np.ones_like(frames_ids) * (length - 1)
        frames_ids = np.min([frames_ids, max_ids], axis=0).astype(int)
        print("Ground truth frames ids", frames_ids)

        # get action and joint pos
        instruction = anno['texts'][0]
        car_action = _annotation_action_condition(anno, getattr(args, "action_cond_key", "auto"))
        car_action = car_action[frames_ids]
        if "joints" in anno:
            joint_pos = np.array(anno["joints"])
        else:
            joint_pos = np.array(anno.get("observation.state.joint_position", []))
            if joint_pos.size == 0:
                joint_pos = np.zeros((car_action.shape[0], 8), dtype=np.float32)
            else:
                gripper = np.array(anno.get("observation.state.gripper_position", np.zeros(joint_pos.shape[0])))
                if gripper.ndim == 1:
                    gripper = gripper[:, None]
                if joint_pos.ndim == 2 and joint_pos.shape[1] == 7:
                    joint_pos = np.concatenate([joint_pos, gripper[:, :1]], axis=-1)
        joint_pos = joint_pos[frames_ids]

        # get videos
        video_dict =[]
        video_latent = []
        video_entries = anno.get("videos", [])
        if video_entries:
            for cam_id in range(len(video_entries)):
                video_path = video_entries[cam_id]['video_path']
                video_path = f"{val_dataset_dir}/{video_path}"
                # load videos from all views
                vr = VideoReader(video_path, ctx=cpu(0), num_threads=2)
                try:
                    true_video = vr.get_batch(range(length)).asnumpy()
                except:
                    true_video = vr.get_batch(range(length)).numpy()
                true_video = true_video[frames_ids]
                video_dict.append(true_video)

                # encode video
                device = self.device
                true_video_tensor = torch.from_numpy(true_video).to(self.dtype).to(device)
                x = true_video_tensor.permute(0,3,1,2).to(device) / 255.0*2-1
                vae = self.model.pipeline.vae
                with torch.no_grad():
                    batch_size = 32
                    latents = []
                    for i in range(0, len(x), batch_size):
                        batch = x[i:i+batch_size]
                        latent = vae.encode(batch).latent_dist.sample().mul_(vae.config.scaling_factor)
                        latents.append(latent)
                    x = torch.cat(latents, dim=0)
                video_latent.append(x)
        else:
            # Fallback for converted libero_spatial format: decode latent_videos to RGB for GT comparison.
            latent_entries = anno.get("latent_videos", [])
            if not latent_entries:
                raise ValueError(f"No 'videos' or 'latent_videos' in annotation: {annotation_path}")
            vae = self.model.pipeline.vae
            for cam_id in range(len(latent_entries)):
                latent_rel_path = latent_entries[cam_id]["latent_video_path"]
                latent_path = f"{val_dataset_dir}/{latent_rel_path}"
                latent_full = torch.load(latent_path, map_location=self.device)
                latent_slice = latent_full[frames_ids].to(self.dtype)
                video_latent.append(latent_slice)

                decoded_video = []
                with torch.no_grad():
                    for i in range(0, latent_slice.shape[0], args.decode_chunk_size):
                        chunk = latent_slice[i:i+args.decode_chunk_size] / vae.config.scaling_factor
                        decode_kwargs = {"num_frames": chunk.shape[0]}
                        decoded_video.append(vae.decode(chunk, **decode_kwargs).sample)
                decoded_video = torch.cat(decoded_video, dim=0)
                decoded_video = ((decoded_video / 2.0 + 0.5).clamp(0, 1) * 255)
                decoded_video = decoded_video.detach().to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1).astype(np.uint8)
                video_dict.append(decoded_video)

        
        return car_action, joint_pos, video_dict, video_latent, instruction

    def forward_wm(self, action_cond, video_latent_true, video_latent_cond, his_cond=None, text=None):
        args = self.args
        image_cond = video_latent_cond

        # action should be normed
        action_cond = self.normalize_bound(action_cond, self.state_p01, self.state_p99, clip_min=-1, clip_max=1)
        action_cond = torch.tensor(action_cond).unsqueeze(0).to(self.device).to(self.dtype)
        expected_h = int(args.num_cams * (args.height // 8))
        expected_w = int(args.width // 8)
        assert image_cond.shape[1:] == (4, expected_h, expected_w), f"Expected image_cond shape (4, {expected_h}, {expected_w}), got {image_cond.shape[1:]}"
        assert action_cond.shape[1:] == (args.num_frames+args.num_history, args.action_dim)


        # predict future frames
        with torch.no_grad():
            bsz = action_cond.shape[0]
            if text is not None:
                text_token = self.model.action_encoder(action_cond, text, self.model.tokenizer, self.model.text_encoder)
            else:
                text_token = self.model.action_encoder(action_cond)           
            pipeline = self.model.pipeline
            
            _, latents = CtrlWorldDiffusionPipeline.__call__(
                pipeline,
                image=image_cond,
                text=text_token,
                width=args.width,
                height=int(args.height * args.num_cams),
                num_frames=args.num_frames,
                history=his_cond,
                num_inference_steps=args.num_inference_steps,
                decode_chunk_size=args.decode_chunk_size,
                max_guidance_scale=args.guidance_scale,
                fps=args.fps,
                motion_bucket_id=args.motion_bucket_id,
                mask=None,
                output_type='latent',
                return_dict=False,
                frame_level_cond=True,
            )
        latents = einops.rearrange(latents, 'b f c (m h) (n w) -> (b m n) f c h w', m=args.num_cams, n=1) # (B, 8, 4, 32,32)


        # decode ground truth video
        true_video = torch.stack(video_latent_true, dim=0) # (bsz, 8,32,32)
        decoded_video = []
        bsz,frame_num = true_video.shape[:2]
        true_video = true_video.flatten(0,1)
        decode_kwargs = {}
        for i in range(0,true_video.shape[0],args.decode_chunk_size):
            chunk = true_video[i:i+args.decode_chunk_size]/pipeline.vae.config.scaling_factor
            decode_kwargs["num_frames"] = chunk.shape[0]
            decoded_video.append(pipeline.vae.decode(chunk, **decode_kwargs).sample)
        true_video = torch.cat(decoded_video,dim=0)
        true_video = true_video.reshape(bsz,frame_num,*true_video.shape[1:])
        true_video = ((true_video / 2.0 + 0.5).clamp(0, 1)*255)
        true_video = true_video.detach().to(torch.float32).cpu().numpy().transpose(0,1,3,4,2).astype(np.uint8) #(2,16,256,256,3)

        # decode predicted video
        decoded_video = []
        bsz,frame_num = latents.shape[:2]
        x = latents.flatten(0,1)
        decode_kwargs = {}
        for i in range(0,x.shape[0],args.decode_chunk_size):
            chunk = x[i:i+args.decode_chunk_size]/pipeline.vae.config.scaling_factor
            decode_kwargs["num_frames"] = chunk.shape[0]
            decoded_video.append(pipeline.vae.decode(chunk, **decode_kwargs).sample)
        videos = torch.cat(decoded_video,dim=0)
        videos = videos.reshape(bsz,frame_num,*videos.shape[1:])
        videos = ((videos / 2.0 + 0.5).clamp(0, 1)*255)
        videos = videos.detach().to(torch.float32).cpu().numpy().transpose(0,1,3,4,2).astype(np.uint8)

        # concatenate true videos and video
        videos_cat = np.concatenate([true_video,videos],axis=-3) # (3, 8, 256, 256, 3)
        videos_cat = np.concatenate([video for video in videos_cat],axis=-2).astype(np.uint8) 

        if bool(getattr(args, "label_video_rows", True)):
            videos_cat = _overlay_row_labels(
                videos_cat,
                top_label="TARGET (GT)",
                bottom_label="PREDICTION",
            )
        return videos_cat, true_video, videos, latents  # np.uint8:(3, 8, 128, 256, 3) or (3, 8, 192, 320, 3)

        
if __name__ == "__main__":
    from ctrl_world.config import wm_args
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--svd_model_path', type=str, default=None)
    parser.add_argument('--clip_model_path', type=str, default=None)
    parser.add_argument('--ckpt_path', type=str, default=None)
    parser.add_argument('--dataset_root_path', type=str, default="/cpfs01/jinshiji_workspace/dataset")
    parser.add_argument('--dataset_meta_info_path', type=str, default="dataset_meta_info")
    parser.add_argument('--dataset_names', type=str, default="libero_spatial")
    parser.add_argument('--dataset_cfgs', type=str, default=None)
    parser.add_argument('--dataset_type', type=str, default=None)
    parser.add_argument('--rollout_index_jsonl', type=str, default=None)
    parser.add_argument('--data_stat_path', type=str, default=None)
    parser.add_argument(
        '--action_cond_key',
        type=str,
        default=None,
        help='Action condition field. "auto" uses actions when present, else legacy EEF pose.',
    )
    parser.add_argument('--num_cams', type=int, default=None)
    parser.add_argument('--height', type=int, default=None)
    parser.add_argument('--width', type=int, default=None)
    parser.add_argument('--fps', type=int, default=None)
    parser.add_argument('--num_history', type=int, default=None)
    parser.add_argument('--num_frames', type=int, default=None)
    parser.add_argument('--action_dim', type=int, default=None)
    parser.add_argument('--skip_step', type=int, default=None)
    parser.add_argument('--num_inference_steps', type=int, default=None)
    parser.add_argument('--interact_num', type=int, default=None)
    parser.add_argument('--pred_step', type=int, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument(
        '--label_video_rows',
        type=int,
        default=1,
        help='是否在输出视频中标注上下两行语义：1=标注，0=不标注',
    )
    parser.add_argument('--max_val_episodes', type=int, default=3)
    parser.add_argument(
        '--val_ids',
        type=str,
        default=None,
        help='逗号分隔的验证 episode id（annotation/val 下的文件名，不含 .json）。'
        '若设置则优先于 max_val_episodes 自动选取。'
        '按轨迹划分且每 task 约 50 条、val_ratio=0.1 时，不同 task 可试: 45,95,145',
    )
    parser.add_argument('--val_start_idxs', type=str, default=None,
                        help='逗号分隔的起始帧索引，与选出的 val episode 一一对应，如 "20,30,50"')
    parser.add_argument('--task_type', type=str, default='replay')
    args_new = parser.parse_args()

    args = wm_args(task_type=args_new.task_type)

    def merge_args(args, new_args):
        for k, v in new_args.__dict__.items():
            if v is not None:
                args.__dict__[k] = v
        return args
    
    args = merge_args(args, args_new)
    if getattr(args, "val_ids", None):
        args.val_id = [x.strip() for x in str(args.val_ids).split(",") if x.strip()]
    args = _resolve_replay_defaults(args)
    print(f"[replay] val_dataset_dir: {args.val_dataset_dir}")
    print(f"[replay] data_stat_path: {args.data_stat_path}")
    print(f"[replay] val_ids: {args.val_id}")
    print(f"[replay] num_cams: {args.num_cams}")
    print(f"[replay] image_size(hw): {args.height}x{args.width}")

    # create rollout agent
    Agent = agent(args)
    interact_num = args.interact_num
    pred_step = args.pred_step
    num_history = args.num_history
    num_frames = args.num_frames
    print(f'rollout with {args.task_type}')


    for val_id_i, text_i, start_idx_i in zip(args.val_id, args.instruction, args.start_idx):
        # read ground truth trajectory informations
        rollout_steps = int((pred_step - 1) * interact_num + 1)
        eef_gt, joint_pos_gt, video_dict, video_latents, instruction = Agent.get_traj_info(val_id_i, start_idx=start_idx_i, steps=rollout_steps)
        text_i = instruction
        print("text_i:",instruction, "eef pose at t=0", eef_gt[0], "joint at t=0", joint_pos_gt[0])

        # create buffers and push first frames to history buffer
        predicted_latents = None
        video_to_save = []
        info_to_save = []
        his_cond = []
        his_joint = []
        his_eef = []
        first_latent = torch.cat([v[0] for v in video_latents], dim=1).unsqueeze(0)
        expected_h = int(args.num_cams * (args.height // 8))
        expected_w = int(args.width // 8)
        assert first_latent.shape == (1, 4, expected_h, expected_w), f"Expected first_latent shape (1, 4, {expected_h}, {expected_w}), got {first_latent.shape}"
        for i in range(Agent.args.num_history*4):
            his_cond.append(first_latent)  # (1, 4, 72, 40)
            his_joint.append(joint_pos_gt[0:1])  # (1, 8)
            his_eef.append(eef_gt[0:1])  # (1, 7)

        # interact loop
        for i in range(interact_num):
            # ground truth video
            start_id = int(i*(pred_step-1))
            end_id = start_id + pred_step
            video_latent_true = [v[start_id:end_id] for v in video_latents]
            
            # prepare input for policy
            joint_first = his_joint[-1][0]
            state_first = his_eef[-1][0]
            if i==0:
                video_first = [v[0] for v in video_dict]
            else:
                video_first = [v[-1] for v in video_dict_pred]
            assert joint_first.ndim == 1 and joint_first.shape[0] >= 7, f"Expected joint_first shape (>=7,), got {joint_first.shape}"
            assert state_first.shape == (7,), f"Expected state_first shape (7,), got {state_first.shape}"
            
            # forward policy
            print("################ policy forward ####################")
            # in the trajectory replay model, we use action recorded in trajetcory
            cartesian_pose = eef_gt[start_id:end_id]  # (pred_step, 7)
            print("cartesian space action", cartesian_pose[0]) # output xyz and gripper for debug
            print("cartesian space action", cartesian_pose[-1]) # output xyz and gripper for debug
            
            print("################ world model forward ################")
            print(f'traj_id:{val_id_i}, interact step: {i}/{interact_num}')
            # retrive history cond and action cond
            history_idx = [0,0,-8,-6,-4,-2]
            his_pose = np.concatenate([his_eef[idx] for idx in history_idx], axis=0)  # (4, 7)
            action_cond = np.concatenate([his_pose, cartesian_pose], axis=0)
            his_cond_input = torch.cat([his_cond[idx] for idx in history_idx], dim=0).unsqueeze(0)
            current_latent = his_cond[-1]  # (1, 4, 72, 40)
            expected_h = int(args.num_cams * (args.height // 8))
            expected_w = int(args.width // 8)
            assert current_latent.shape == (1, 4, expected_h, expected_w), f"Expected current_latent shape (1, 4, {expected_h}, {expected_w}), got {current_latent.shape}"
            assert action_cond.shape == (int(num_history+num_frames), 7), f"Expected action_cond shape ({int(num_history+num_frames)}, 7), got {action_cond.shape}"
            assert his_cond_input.shape == (1, int(num_history), 4, expected_h, expected_w), f"Expected his_cond_input shape (1, {int(num_history)}, 4, {expected_h}, {expected_w}), got {his_cond_input.shape}"
            # forward world model
            videos_cat, true_videos, video_dict_pred, predicted_latents = Agent.forward_wm(action_cond, video_latent_true, current_latent, his_cond=his_cond_input,text=text_i if Agent.args.text_cond else None)

            print("################ record information ################")
            # push current step to history buffer
            his_eef.append(cartesian_pose[pred_step-1:pred_step]) #(1,7)
            his_cond.append(torch.cat([v[pred_step-1] for v in predicted_latents], dim=1).unsqueeze(0))  # (1, 4, 72, 40)
            if i == interact_num - 1:
                video_to_save.append(videos_cat)  # save all frames for the last interaction step
            else:
                video_to_save.append(videos_cat[:pred_step-1]) # last frame is the first frame of next step, so we remove it here
                
        
        # save rollout video and info with parameters
        video = np.concatenate(video_to_save, axis=0)
        task_name = args.task_name
        text_id = text_i.replace(' ', '_').replace(',', '').replace('.', '').replace('\'', '').replace('\"', '')[:30]
        videos_dir = args.val_model_path.split('/')[:-1]
        videos_dir = '/'.join(videos_dir)
        uuid = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_video = f"{args.save_dir}/{task_name}/video/time_{uuid}_traj_{val_id_i}_{start_idx_i}_{pred_step}_{text_id}.mp4"
        os.makedirs(os.path.dirname(filename_video), exist_ok=True)
        mediapy.write_video(filename_video, video, fps=args.fps)
        print(f"Saving video to {filename_video}")
        print("##########################################################################")


# CUDA_VISIBLE_DEVICES=0 python rollout_replay_traj.py
        
        
