# from diffusers import StableVideoDiffusionPipeline
import sys, os
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ctrl_world.models.pipeline_stable_video_diffusion import StableVideoDiffusionPipeline
from ctrl_world.models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline
from ctrl_world.models.unet_spatio_temporal_condition import UNetSpatioTemporalConditionModel
from ctrl_world.models.ctrl_world import CrtlWorld

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from accelerate import Accelerator
import datetime
import os
from accelerate.logging import get_logger
from tqdm.auto import tqdm
import json
from decord import VideoReader, cpu
import swanlab
import mediapy
from ctrl_world.models.ctrl_world import CrtlWorld
from ctrl_world.config import wm_args
import math
import time
import importlib.util
from PIL import Image, ImageDraw


def _parse_eval_metrics(raw_metrics):
    if raw_metrics is None:
        raw_metrics = "ssim,lpips,psnr,fid"
    parts = [m.strip().lower() for m in str(raw_metrics).split(",") if m.strip()]
    if not parts or parts == ["none"]:
        return []
    valid = {"ssim", "lpips", "psnr", "fid"}
    unknown = [m for m in parts if m not in valid]
    if unknown:
        raise ValueError(f"Unknown eval metrics: {unknown}. Valid options: {sorted(valid)}")
    return parts


class ValidationMetricsEvaluator:
    def __init__(self, args, device, logger):
        self.device = device
        self.logger = logger
        self.metrics = _parse_eval_metrics(getattr(args, "eval_metrics", None))
        self.fid_max_frames = int(getattr(args, "fid_max_frames", 256) or 256)
        self._lpips_model = None
        self._fid_metric = None
        self._ssim_fn = None
        self._warned = set()

    def _warn_once(self, key, message):
        if key not in self._warned:
            self.logger.warning(message)
            self._warned.add(key)

    def _init_lpips(self):
        if self._lpips_model is not None:
            return self._lpips_model
        try:
            import lpips

            model = lpips.LPIPS(net="alex").to(self.device)
            model.eval()
            self._lpips_model = model
            return self._lpips_model
        except Exception as exc:
            self._warn_once(
                "lpips_missing",
                f"Skip LPIPS metric because initialization failed: {exc}",
            )
            return None

    def _init_ssim(self):
        if self._ssim_fn is not None:
            return self._ssim_fn
        try:
            from torchmetrics.functional.image import structural_similarity_index_measure

            self._ssim_fn = structural_similarity_index_measure
            return self._ssim_fn
        except Exception as exc:
            self._warn_once(
                "ssim_missing",
                f"Skip SSIM metric because torchmetrics is unavailable: {exc}",
            )
            return None

    def _init_fid(self):
        if self._fid_metric is not None:
            return self._fid_metric
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance

            fid_metric = FrechetInceptionDistance(feature=2048, normalize=True).to(self.device)
            self._fid_metric = fid_metric
            return self._fid_metric
        except Exception as exc:
            self._warn_once(
                "fid_missing",
                f"Skip FID metric because torchmetrics/torch-fidelity is unavailable: {exc}",
            )
            return None

    def compute(self, video_gt, video_pred, prefix="val", metrics=None):
        selected_metrics = self.metrics if metrics is None else list(metrics)
        if not selected_metrics:
            return {}

        # Inputs: [B, T, C, H, W] in [0, 1]
        gt = video_gt.detach().to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
        pred = video_pred.detach().to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
        gt_flat = gt.flatten(0, 1)
        pred_flat = pred.flatten(0, 1)

        metric_values = {}
        if "psnr" in selected_metrics:
            mse = F.mse_loss(pred_flat, gt_flat, reduction="none").flatten(1).mean(dim=1)
            psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-10))
            metric_values[f"{prefix}/psnr"] = float(psnr.mean().item())

        if "ssim" in selected_metrics:
            ssim_fn = self._init_ssim()
            if ssim_fn is not None:
                # Validation generation is called inside Accelerator.autocast().
                # TorchMetrics SSIM estimates local variances with convolutions;
                # autocasting those convolutions to fp16/bf16 causes catastrophic
                # cancellation and severely under-reports SSIM. Keep this metric
                # in fp32 even when model inference uses mixed precision.
                with torch.autocast(device_type=self.device.type, enabled=False):
                    ssim = ssim_fn(
                        pred_flat.float(),
                        gt_flat.float(),
                        data_range=1.0,
                    )
                metric_values[f"{prefix}/ssim"] = float(ssim.item())

        if "lpips" in selected_metrics:
            lpips_model = self._init_lpips()
            if lpips_model is not None:
                with torch.no_grad():
                    lpips_score = lpips_model(pred_flat * 2.0 - 1.0, gt_flat * 2.0 - 1.0)
                metric_values[f"{prefix}/lpips"] = float(lpips_score.mean().item())

        if "fid" in selected_metrics:
            fid_metric = self._init_fid()
            if fid_metric is not None:
                with torch.no_grad():
                    real = gt_flat
                    fake = pred_flat
                    if self.fid_max_frames > 0 and real.shape[0] > self.fid_max_frames:
                        idx = torch.linspace(
                            0, real.shape[0] - 1, steps=self.fid_max_frames, device=real.device
                        ).long()
                        real = real.index_select(0, idx)
                        fake = fake.index_select(0, idx)
                    if real.shape[-2:] != (299, 299):
                        real = F.interpolate(real, size=(299, 299), mode="bilinear", align_corners=False)
                        fake = F.interpolate(fake, size=(299, 299), mode="bilinear", align_corners=False)
                    fid_metric.reset()
                    fid_metric.update(real, real=True)
                    fid_metric.update(fake, real=False)
                    metric_values[f"{prefix}/fid"] = float(fid_metric.compute().item())

        return metric_values

    def compute_per_horizon(self, video_gt, video_pred, prefix="val"):
        """Compute true-future metrics where index 0 is the current frame.

        Ctrl-World predicts ``[current, h1, h2, ...]``. FID is intentionally
        omitted per horizon because each validation video contributes too few
        images for a meaningful per-frame FID estimate.
        """
        if video_gt.ndim != 5 or video_pred.ndim != 5:
            raise ValueError("Expected video tensors shaped [B,T,C,H,W].")
        if video_gt.shape[:2] != video_pred.shape[:2]:
            raise ValueError(
                f"GT/pred video shapes are not horizon-aligned: "
                f"{tuple(video_gt.shape)} vs {tuple(video_pred.shape)}"
            )

        frame_metrics = [name for name in self.metrics if name != "fid"]
        values = {}
        for horizon in range(1, video_gt.shape[1]):
            values.update(
                self.compute(
                    video_gt[:, horizon : horizon + 1],
                    video_pred[:, horizon : horizon + 1],
                    prefix=f"{prefix}/h{horizon}",
                    metrics=frame_metrics,
                )
            )
        return values


def resolve_log_trackers(log_backend):
    backend = str(log_backend).lower()
    if backend == "tensorboard":
        return ["tensorboard"]
    if backend == "wandb":
        # Keep tensorboard enabled whenever wandb logging is requested.
        return ["tensorboard", "wandb"]
    if backend == "both":
        return ["tensorboard", "wandb"]
    if backend == "none":
        return []
    raise ValueError(f"Unsupported log_backend: {log_backend}")


def ensure_tracker_dependencies(trackers):
    missing = []
    if "tensorboard" in trackers and importlib.util.find_spec("tensorboard") is None:
        missing.append("tensorboard")
    if "wandb" in trackers and importlib.util.find_spec("wandb") is None:
        missing.append("wandb")
    if missing:
        missing_str = ", ".join(missing)
        raise ImportError(
            f"Missing tracker dependencies: {missing_str}. "
            f"Please install them before training."
        )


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


def evaluate_validation_loss(model, val_dataloader, args, accelerator, max_batches):
    if max_batches <= 0:
        return None
    losses = []
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_dataloader):
            if batch_idx >= max_batches:
                break
            with accelerator.autocast():
                loss_gen, _ = model(batch)
            avg_loss = accelerator.gather(loss_gen.repeat(args.train_batch_size)).mean()
            losses.append(avg_loss.item())
    model.train()
    if not losses:
        return None
    return float(sum(losses) / len(losses))


def main(args):
    logger = get_logger(__name__, log_level="INFO")
    trackers = resolve_log_trackers(args.log_backend)
    ensure_tracker_dependencies(trackers)
    if "wandb" in trackers:
        swanlab.sync_wandb()
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=trackers if trackers else None,
        project_dir=args.output_dir
    )

    # model and optimizer
    model = CrtlWorld(args)
    if args.ckpt_path is not None:
        print(f"Loading checkpoint from {args.ckpt_path}!")
        state_dict = torch.load(args.ckpt_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=True)
    model.to(accelerator.device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # logs
    if accelerator.is_main_process:
        tag = args.tag
        run_name = getattr(args, "wandb_run_name", None) or f"train_{tag}"
        if trackers:
            init_kwargs = {}
            if "wandb" in trackers:
                init_kwargs["wandb"] = {"name": run_name}
            # Accelerate's TensorBoard tracker writes an extra tiny event file
            # when store_init_configuration(add_hparams) is called.
            tracker_config = {"log_backend": args.log_backend} if "wandb" in trackers else None
            if init_kwargs:
                accelerator.init_trackers(
                    args.wandb_project_name,
                    config=tracker_config,
                    init_kwargs=init_kwargs,
                )
            else:
                accelerator.init_trackers(args.wandb_project_name, config=tracker_config)
        os.makedirs(args.output_dir, exist_ok=True)
        # count parameters num in each part
        num_params = sum(p.numel() for p in model.unet.parameters())
        print(f"Number of parameters in the unet: {num_params/1000000:.2f}M")
        num_params = sum(p.numel() for p in model.vae.parameters())
        print(f"Number of parameters in the vae: {num_params/1000000:.2f}M")
        num_params = sum(p.numel() for p in model.image_encoder.parameters())
        print(f"Number of parameters in the image_encoder: {num_params/1000000:.2f}M")
        num_params = sum(p.numel() for p in model.text_encoder.parameters())
        print(f"Number of parameters in the text_encoder: {num_params/1000000:.2f}M")
        num_params = sum(p.numel() for p in model.action_encoder.parameters())
        print(f"Number of parameters in the action_encoder: {num_params/1000000:.2f}M")

    # train and val datasets
    if getattr(args, "dataset_type", "latent") == "welding_online":
        from ctrl_world.dataset.dataset_welding_online import WeldingOnlineDataset
        train_dataset = WeldingOnlineDataset(args, mode='train')
        val_dataset = WeldingOnlineDataset(args, mode='val')
    else:
        from ctrl_world.dataset.dataset_droid_exp33 import Dataset_mix
        train_dataset = Dataset_mix(args,mode='train')
        val_dataset = Dataset_mix(args,mode='val')
        train_dataset[0]
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=args.train_batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=args.train_batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    # Prepare everything with our accelerator
    model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader
    )
   
    ############################ training ##############################
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    num_train_epochs = math.ceil(args.max_train_steps * args.gradient_accumulation_steps*total_batch_size / len(train_dataloader))
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    logger.info(f"  checkpointing_steps = {args.checkpointing_steps}")
    logger.info(f"  validation_steps = {args.validation_steps}")
    global_step = 0
    forward_step=0
    train_loss = 0.0
    train_grad_norm_sum = 0.0
    train_grad_clip_ratio_sum = 0.0
    grad_log_count = 0
    log_interval_start_time = time.perf_counter()
    best_val_loss = None
    progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")
    metric_evaluator = None
    if accelerator.is_main_process:
        metric_evaluator = ValidationMetricsEvaluator(args, accelerator.device, logger)

    for epoch in range(num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss_gen, _ = model(batch)
                avg_loss = accelerator.gather(loss_gen.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item()/ args.gradient_accumulation_steps
                accelerator.backward(loss_gen)
                params_to_clip = model.parameters()
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                    grad_norm_value = float(grad_norm)
                    train_grad_norm_sum += grad_norm_value
                    if args.max_grad_norm > 0:
                        train_grad_clip_ratio_sum += grad_norm_value / args.max_grad_norm
                    grad_log_count += 1
                optimizer.step()
                optimizer.zero_grad()
                forward_step += 1
            
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                # log loss every 100 steps
                if global_step %100 == 0:
                    log_elapsed = time.perf_counter() - log_interval_start_time
                    metrics = {
                        "train/loss": train_loss / 100,
                        "train/learning_rate": optimizer.param_groups[0]["lr"],
                        "train/samples_per_sec": (100 * total_batch_size) / max(log_elapsed, 1e-6),
                    }
                    if grad_log_count > 0:
                        metrics["train/grad_norm"] = train_grad_norm_sum / grad_log_count
                        metrics["train/grad_clip_ratio"] = train_grad_clip_ratio_sum / grad_log_count
                    progress_bar.set_postfix({"loss": metrics["train/loss"]})
                    if trackers:
                        accelerator.log(metrics, step=global_step)
                    train_loss = 0.0
                    train_grad_norm_sum = 0.0
                    train_grad_clip_ratio_sum = 0.0
                    grad_log_count = 0
                    log_interval_start_time = time.perf_counter()
                # save ckpt every checkpointing_steps
                if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}.pt")
                    torch.save(accelerator.unwrap_model(model).state_dict(), save_path)
                    logger.info(f"Saved checkpoint to {save_path}")
                # generate video every validation_steps
                if global_step % args.validation_steps == 5:
                    val_loss = evaluate_validation_loss(
                        model,
                        val_dataloader,
                        args,
                        accelerator,
                        args.validation_loss_batches,
                    )
                    if val_loss is not None and trackers:
                        accelerator.log({"val/loss": val_loss}, step=global_step)
                    if accelerator.is_main_process:
                        val_gen_metrics = []
                        if val_loss is not None and getattr(args, "save_best_val_checkpoint", False):
                            if best_val_loss is None or val_loss < best_val_loss:
                                best_val_loss = val_loss
                                save_path = os.path.join(args.output_dir, "best_val_loss.pt")
                                torch.save(accelerator.unwrap_model(model).state_dict(), save_path)
                                logger.info(
                                    f"Saved best val checkpoint to {save_path} "
                                    f"(step={global_step}, val_loss={val_loss:.6f})"
                                )
                        model.eval()
                        with accelerator.autocast():
                            for id in range(args.video_num):
                                one_metrics = validate_video_generation(
                                    model,
                                    val_dataset,
                                    args,
                                    global_step,
                                    args.output_dir,
                                    id,
                                    accelerator,
                                    metric_evaluator=metric_evaluator,
                                )
                                if one_metrics:
                                    val_gen_metrics.append(one_metrics)
                        model.train()
                        if trackers and val_gen_metrics:
                            agg_metrics = {}
                            for key in val_gen_metrics[0].keys():
                                vals = [m[key] for m in val_gen_metrics if key in m]
                                if vals:
                                    agg_metrics[key] = float(sum(vals) / len(vals))
                            if agg_metrics:
                                accelerator.log(agg_metrics, step=global_step)
                if global_step >= args.max_train_steps:
                    break
        if global_step >= args.max_train_steps:
            break



def main_val(args):
    accelerator = Accelerator()
    model = CrtlWorld(args)
    # load form val_model_path
    print("load from val_model_path",args.val_model_path)
    model.load_state_dict(torch.load(args.val_model_path))
    model.to(accelerator.device)
    model.eval()
    validate_video_generation(model, None, args, 0, 'output', 0, accelerator, load_from_dataset=False)
    
            

def validate_video_generation(
    model,
    val_dataset,
    args,
    train_steps,
    videos_dir,
    id,
    accelerator,
    load_from_dataset=True,
    metric_evaluator=None,
):
    device = accelerator.device
    pipeline = model.module.pipeline if accelerator.num_processes > 1 else model.pipeline
    num_cams = int(getattr(args, "num_cams", 3))
    videos_row = args.video_num if not args.debug else 1
    videos_col = 2

    # sample from val dataset
    batch_id = list(range(0,len(val_dataset),int(len(val_dataset)/videos_row/videos_col)))
    batch_id = batch_id[int(id*(videos_col)):int((id+1)*(videos_col))]
    batch_list = [val_dataset.__getitem__(id) for id in batch_id]
    if 'latent' in batch_list[0]:
        video_gt = torch.cat([t['latent'].unsqueeze(0) for i,t in enumerate(batch_list)],dim=0).to(device, non_blocking=True)
    else:
        pixels = torch.cat([t['pixel'].unsqueeze(0) for i,t in enumerate(batch_list)],dim=0)
        encode_model = model.module if accelerator.num_processes > 1 else model
        video_gt = encode_model.encode_pixels_to_latents(pixels)
    text = [t['text'] for i,t in enumerate(batch_list)]
    actions = torch.cat([t['action'].unsqueeze(0) for i,t in enumerate(batch_list)],dim=0).to(device, non_blocking=True)
    his_latent_gt, future_latent_ft = video_gt[:,:args.num_history], video_gt[:,args.num_history:]
    current_latent = future_latent_ft[:,0]
    print("image",current_latent.shape, 'action', actions.shape)
    expected_h = int(num_cams * (args.height // 8))
    expected_w = int(args.width // 8)
    assert current_latent.shape[1:] == (4, expected_h, expected_w)
    assert actions.shape[1:] == (int(args.num_frames+args.num_history), args.action_dim)

    # start generate
    with torch.no_grad():
        bsz = actions.shape[0]
        action_latent = model.module.action_encoder(actions, text, model.module.tokenizer, model.module.text_encoder, args.frame_level_cond) if accelerator.num_processes > 1 else model.action_encoder(actions, text, model.tokenizer, model.text_encoder,args.frame_level_cond) # (8, 1, 1024)
        print("action_latent",action_latent.shape)

        _, pred_latents = CtrlWorldDiffusionPipeline.__call__(
            pipeline,
            image=current_latent,
            text=action_latent,
            width=args.width,
            height=int(num_cams * args.height),
            num_frames=args.num_frames,
            history=his_latent_gt,
            num_inference_steps=args.num_inference_steps,
            decode_chunk_size=args.decode_chunk_size,
            max_guidance_scale=args.guidance_scale,
            fps=args.fps,
            motion_bucket_id=args.motion_bucket_id,
            mask=None,
            output_type='latent',
            return_dict=False,
            frame_level_cond=args.frame_level_cond,
            his_cond_zero=args.his_cond_zero,
        )
    
    pred_latents = einops.rearrange(pred_latents, 'b f c (m h) (n w) -> (b m n) f c h w', m=num_cams, n=1)
    video_gt = torch.cat([his_latent_gt, future_latent_ft], dim=1) # (B, 8, 4, 32,32)
    video_gt = einops.rearrange(video_gt, 'b f c (m h) (n w) -> (b m n) f c h w', m=num_cams, n=1)
    
    # decode latent
    if video_gt.shape[2] != 3:
        decoded_video = []
        bsz,frame_num = video_gt.shape[:2]
        video_gt = video_gt.flatten(0,1)
        decode_kwargs = {}
        for i in range(0,video_gt.shape[0],args.decode_chunk_size):
            chunk = video_gt[i:i+args.decode_chunk_size]/pipeline.vae.config.scaling_factor
            decode_kwargs["num_frames"] = chunk.shape[0]
            decoded_video.append(pipeline.vae.decode(chunk, **decode_kwargs).sample)
        video_gt = torch.cat(decoded_video,dim=0)
        video_gt = video_gt.reshape(bsz,frame_num,*video_gt.shape[1:])
        
        decoded_video = []
        bsz,frame_num = pred_latents.shape[:2]
        pred_latents = pred_latents.flatten(0,1)
        decode_kwargs = {}
        for i in range(0,pred_latents.shape[0],args.decode_chunk_size):
            chunk = pred_latents[i:i+args.decode_chunk_size]/pipeline.vae.config.scaling_factor
            decode_kwargs["num_frames"] = chunk.shape[0]
            decoded_video.append(pipeline.vae.decode(chunk, **decode_kwargs).sample)
        videos = torch.cat(decoded_video,dim=0)
        videos = videos.reshape(bsz,frame_num,*videos.shape[1:])
    else:
        videos = pred_latents

    metric_video_gt = video_gt[:, args.num_history: args.num_history + args.num_frames]
    metric_video_pred = videos
    metrics = {}
    if metric_evaluator is not None:
        metrics = metric_evaluator.compute(
            (metric_video_gt / 2.0 + 0.5).clamp(0, 1),
            (metric_video_pred / 2.0 + 0.5).clamp(0, 1),
        )
        metrics.update(
            metric_evaluator.compute_per_horizon(
                (metric_video_gt / 2.0 + 0.5).clamp(0, 1),
                (metric_video_pred / 2.0 + 0.5).clamp(0, 1),
            )
        )

    video_gt = ((video_gt / 2.0 + 0.5).clamp(0, 1)*255)
    # NumPy has no bfloat16 dtype. Keep mixed-precision generation, but convert
    # visualization tensors to fp32 before exporting them to NumPy.
    video_gt = video_gt.detach().float().cpu().numpy().transpose(0,1,3,4,2).astype(np.uint8)
    videos = ((videos / 2.0 + 0.5).clamp(0, 1)*255)
    videos = videos.detach().float().cpu().numpy().transpose(0,1,3,4,2).astype(np.uint8) #(2,16,256,256,3)
    videos = np.concatenate([video_gt[:, :args.num_history],videos],axis=1) #(2,16,512,256,3)
    videos = np.concatenate([video_gt,videos],axis=-3) #(2,16,512,256,3)
    videos = np.concatenate([video for video in videos],axis=-2).astype(np.uint8) # (16,512,256*batch,3)
    if bool(getattr(args, "label_video_rows", True)):
        videos = _overlay_row_labels(
            videos,
            top_label="TARGET (GT)",
            bottom_label="PRED (GT HISTORY + FUTURE)",
        )
    
    os.makedirs(f"{videos_dir}/samples", exist_ok=True)
    filename = f"{videos_dir}/samples/train_steps_{train_steps}_{id}.mp4"
    mediapy.write_video(filename, videos, fps=2)
    return metrics



if __name__ == "__main__":
    # reset parameters with command line
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--svd_model_path', type=str, default=None)
    parser.add_argument('--clip_model_path', type=str, default=None)
    parser.add_argument('--ckpt_path', type=str, default=None)
    parser.add_argument('--dataset_root_path', type=str, default=None)
    parser.add_argument('--dataset_meta_info_path', type=str, default=None)
    parser.add_argument('--dataset_type', type=str, choices=["latent", "welding_online"], default=None)
    parser.add_argument('--train_index_jsonl', type=str, default=None)
    parser.add_argument('--val_index_jsonl', type=str, default=None)
    parser.add_argument('--data_stat_path', type=str, default=None)
    # dataset_names
    parser.add_argument('--dataset_names', type=str, default=None)
    parser.add_argument('--dataset_cfgs', type=str, default=None)
    parser.add_argument('--num_cams', type=int, default=None)
    parser.add_argument('--num_history', type=int, default=None)
    parser.add_argument('--num_frames', type=int, default=None)
    parser.add_argument('--action_dim', type=int, default=None)
    parser.add_argument(
        '--fps',
        type=int,
        default=None,
        help='Video FPS conditioning value; use the converted dataset summary as guidance.',
    )
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--max_bad_sample_retries', type=int, default=None)
    parser.add_argument(
        '--action_cond_key',
        type=str,
        default=None,
        help=(
            'Action condition field in annotation. "auto" uses actions when present '
            'and falls back to legacy absolute EEF pose; use "actions" to require '
            'OpenVLA EEF_POS delta action.'
        ),
    )
    parser.add_argument('--vae_encode_batch_size', type=int, default=None)
    parser.add_argument('--down_sample', type=int, default=None)
    parser.add_argument('--train_batch_size', type=int, default=None)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=None)
    parser.add_argument('--tag', type=str, default=None)
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--validation_loss_batches', type=int, default=None)
    parser.add_argument('--checkpointing_steps', type=int, default=None)
    parser.add_argument('--max_train_steps', type=int, default=None)
    parser.add_argument('--validation_steps', type=int, default=None)
    parser.add_argument('--save_best_val_checkpoint', action='store_true')
    parser.add_argument('--height', type=int, default=None,
                        help='Per-camera image height in pixels (must match dataset video_size[0]).')
    parser.add_argument('--width', type=int, default=None,
                        help='Image width in pixels (must match dataset video_size[1]).')
    parser.add_argument(
        '--label_video_rows',
        type=int,
        default=1,
        help='是否在 samples 视频中标注上下两行语义：1=标注，0=不标注',
    )
    parser.add_argument('--log_backend', type=str, choices=["tensorboard", "wandb", "both", "none"], default=None)
    parser.add_argument(
        '--eval_metrics',
        type=str,
        default=None,
        help='Comma-separated metrics for validation generation: ssim,lpips,psnr,fid. Use "none" to disable.',
    )
    parser.add_argument(
        '--fid_max_frames',
        type=int,
        default=None,
        help='Max number of validation frames per eval call used for FID computation.',
    )
    # welding online dataset skip-frame controls (mirror Dataset_mix defaults)
    parser.add_argument('--welding_skip_choices', type=str, default=None,
                        help='Comma-separated list of skip values for future frames, e.g. "1,2".')
    parser.add_argument('--welding_skip_his_multiplier', type=int, default=None,
                        help='History stride = skip * this multiplier (default 4).')
    parser.add_argument('--welding_skip_his_zero_prob', type=float, default=None,
                        help='Probability of collapsing skip_his to 0 (default 0.15).')
    parser.add_argument('--welding_deterministic_val_skip', type=str, default=None,
                        choices=['true', 'false', '1', '0'],
                        help='If true, val mode uses skip=1, skip_his=skip_his_multiplier for reproducible eval.')
    args_new = parser.parse_args()
    args = wm_args()

    def _coerce_welding_args(new_args):
        if new_args.welding_skip_choices is not None:
            parts = [int(x) for x in str(new_args.welding_skip_choices).split(',') if x.strip()]
            new_args.welding_skip_choices = parts or None
        if new_args.welding_deterministic_val_skip is not None:
            new_args.welding_deterministic_val_skip = (
                str(new_args.welding_deterministic_val_skip).lower() in {'true', '1'}
            )
        return new_args

    args_new = _coerce_welding_args(args_new)

    def merge_args(args, new_args):
        for k, v in new_args.__dict__.items():
            if v is not None:
                args.__dict__[k] = v
        return args
    
    args = merge_args(args, args_new)
    if isinstance(args.ckpt_path, str) and args.ckpt_path.lower() in {"", "none", "null"}:
        args.ckpt_path = None

    if not getattr(args, "exp_name", None):
        now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        args.exp_name = f"{now}_{args.tag}"
    args.output_dir = os.path.join("model_ckpt", args.tag, args.exp_name)
    args.wandb_run_name = args.exp_name

    main(args)

    # CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline accelerate launch --main_process_port 29501 train_wm.py --dataset_root_path dataset_example --dataset_meta_info_path dataset_meta_info
    # CUDA_VISIBLE_DEVICES=0 accelerate launch --main_process_port 29506 unit_test2.py

    # args = Args()
    # from video_dataset.dataset_droid_exp33 import Dataset_mix
    # dataset = Dataset_mix(args,mode='val')
    # from torch.utils.data import DataLoader
    # dataloader = DataLoader(dataset, batch_size=3, shuffle=True, num_workers=2)
    # model = CrtlWorld(args).to('cuda')
    # # print model parameter num
    # num_params = sum(p.numel() for p in model.parameters())
    # print(f"Number of parameters in the model: {num_params/1000000:.2f}M")
    # optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-6)
    # total_elements = sum(p.numel() for group in optimizer.param_groups for p in group['params'])
    # print(f"Total number of learnable parameters: {total_elements}")
    # model.train()
    

    # for batch in dataloader:
    #     print(batch['latent'].shape)
    #     print(batch['text'])
    #     print(batch['action'].shape)

    #     loss,_ = model(batch)
    #     loss.backward()
    #     optimizer.step()
    #     optimizer.zero_grad()
    #     print(loss.item())





    # device = 'cuda'
    # video_encoder = VideoEncoder(hidden_size=1024).to(device)
    # # count the parameters of the model
    # num_params = sum(p.numel() for p in video_encoder.parameters())
    # print(f"Number of parameters in the model: {num_params/1000000:.2f}M")
    # vae_latent = torch.randn(8, 1, 4, 32, 32).to(device)
    # clip_latent = torch.randn(8, 20, 512).to(device)
    # current_img = video_encoder(vae_latent, clip_latent)
    # print(current_img.shape)  # (8, 1, 4, 32, 32)


    # pos_emb = get_2d_sincos_pos_embed(1024, 16)
    # print(pos_emb.shape)  # (256, 1024)
    # clip_emb = get_1d_sincos_pos_embed_from_grid(1024, np.arange(20))
    # print(clip_emb.shape)  # (20, 512)
