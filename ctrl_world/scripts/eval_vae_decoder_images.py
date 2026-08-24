#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLTemporalDecoder
from PIL import Image, ImageDraw
from torchmetrics.functional.image import structural_similarity_index_measure
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ctrl_world.scripts.train_wm_accerl_pt import _load_metadata_entries  # noqa: E402


def _load_decoder_checkpoint(vae: AutoencoderKLTemporalDecoder, path: str) -> Dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "decoder" not in payload:
        raise ValueError(f"{path} is not a decoder checkpoint with key 'decoder'.")
    vae.decoder.load_state_dict(payload["decoder"], strict=True)
    return payload


def _prepare_image(image: np.ndarray, height: int, width: int) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
    x = x / 255.0 * 2.0 - 1.0
    if x.shape[-2:] != (height, width):
        x = F.interpolate(x.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
    return x


def _image_metrics(pred_01: torch.Tensor, gt_01: torch.Tensor, lpips_model: torch.nn.Module | None) -> Dict[str, torch.Tensor]:
    pred = pred_01.float().clamp(0.0, 1.0)
    gt = gt_01.float().clamp(0.0, 1.0)
    mse = F.mse_loss(pred, gt, reduction="none").flatten(1).mean(dim=1)
    with torch.autocast(device_type=pred.device.type, enabled=False):
        ssim = structural_similarity_index_measure(pred, gt, data_range=1.0, reduction="none")
    out = {
        "mse": mse,
        "psnr": 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10)),
        "ssim": ssim.float(),
    }
    if lpips_model is not None:
        with torch.no_grad(), torch.autocast(device_type=pred.device.type, enabled=False):
            out["lpips"] = lpips_model(pred.float() * 2.0 - 1.0, gt.float() * 2.0 - 1.0).flatten().float()
    return out


def _make_lpips(device: torch.device, enabled: bool) -> torch.nn.Module | None:
    if not enabled:
        return None
    import lpips

    model = lpips.LPIPS(net="alex").to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _to_uint8(x_01: torch.Tensor) -> np.ndarray:
    x = (x_01.detach().cpu().clamp(0, 1) * 255.0).round().byte()
    return x.permute(1, 2, 0).numpy()


def _make_sheet(rows: List[Tuple[np.ndarray, np.ndarray, Dict[str, float], str]], output_path: Path, cols: int) -> None:
    if not rows:
        return
    label_h = 24
    h, w = rows[0][0].shape[:2]
    tile_w = w * 3
    tile_h = h + label_h
    cols = max(1, min(cols, len(rows)))
    grid_rows = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, grid_rows * tile_h), "white")
    for idx, (gt, recon, metrics, label) in enumerate(rows):
        diff = np.abs(gt.astype(np.int16) - recon.astype(np.int16)).clip(0, 255).astype(np.uint8)
        tile = Image.new("RGB", (tile_w, tile_h), "white")
        draw = ImageDraw.Draw(tile)
        text = f"{label}  SSIM {metrics['ssim']:.4f}  LPIPS {metrics.get('lpips', float('nan')):.4f}  PSNR {metrics['psnr']:.2f}"
        draw.text((4, 4), text[:170], fill=(0, 0, 0))
        tile.paste(Image.fromarray(gt), (0, label_h))
        tile.paste(Image.fromarray(recon), (w, label_h))
        tile.paste(Image.fromarray(diff), (2 * w, label_h))
        sheet.paste(tile, ((idx % cols) * tile_w, (idx // cols) * tile_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def _build_candidates(entries: List[Dict[str, Any]], num_cams: int) -> List[Tuple[str, int, str]]:
    candidates = []
    cam_keys = ["video"] + (["wrist_video"] if num_cams == 2 else [])
    for entry in entries:
        path = str(entry["path"])
        frame_ids = entry.get("frame_ids") or []
        for frame_id in frame_ids:
            for cam_key in cam_keys:
                candidates.append((path, int(frame_id), cam_key))
    return candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default="/mnt/data/lcx3/AcceRL/tests_dsj/dataset_episode_task_test")
    parser.add_argument("--vae_path", default="/mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model")
    parser.add_argument(
        "--decoder_checkpoint",
        default="/mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/deterministic_full_stage2/best_decoder.pt",
    )
    parser.add_argument("--output_dir", default="/mnt/data/lcx3/Ctrl-World/model_ckpt/vae_decoder_libero/image_eval_task_test")
    parser.add_argument("--num_images", type=int, default=100)
    parser.add_argument("--num_cams", type=int, choices=[1, 2], default=2)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_vis_images", type=int, default=5)
    parser.add_argument("--sheet_cols", type=int, default=5)
    parser.add_argument("--no_lpips", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    entries = _load_metadata_entries(Path(args.dataset_dir))
    candidates = _build_candidates(entries, args.num_cams)
    if len(candidates) < args.num_images:
        raise ValueError(f"Requested {args.num_images} images, but only found {len(candidates)} candidates.")
    rng = random.Random(args.seed)
    sampled = rng.sample(candidates, args.num_images)

    vae = AutoencoderKLTemporalDecoder.from_pretrained(args.vae_path, subfolder="vae")
    checkpoint_meta = _load_decoder_checkpoint(vae, args.decoder_checkpoint)
    vae.to(device)
    vae.eval()
    vae.requires_grad_(False)
    lpips_model = _make_lpips(device, not args.no_lpips)

    cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
    pixels = []
    labels = []
    for path, frame_id, cam_key in sampled:
        if path not in cache:
            cache[path] = torch.load(path, map_location="cpu", weights_only=False)
        sample = cache[path]
        pixels.append(_prepare_image(np.asarray(sample[cam_key])[frame_id], args.height, args.width))
        labels.append(f"{Path(path).stem}:{frame_id}:{cam_key}")

    metrics_rows: List[Dict[str, Any]] = []
    sheet_rows = []
    accum: Dict[str, List[torch.Tensor]] = {"mse": [], "psnr": [], "ssim": [], "lpips": []}
    with torch.no_grad():
        for start in tqdm(range(0, len(pixels), args.batch_size), desc="VAE image eval"):
            batch = torch.stack(pixels[start : start + args.batch_size], dim=0).to(device)
            with torch.autocast(device_type=device.type, enabled=False):
                latents = vae.encode(batch.float()).latent_dist.mode()
                recon = vae.decode(latents, num_frames=1).sample
            gt_01 = (batch / 2.0 + 0.5).clamp(0, 1)
            pred_01 = (recon / 2.0 + 0.5).clamp(0, 1)
            metric_tensors = _image_metrics(pred_01, gt_01, lpips_model)
            for key, value in metric_tensors.items():
                accum.setdefault(key, []).append(value.detach().cpu())

            for local_idx in range(batch.shape[0]):
                row_metrics = {key: float(value[local_idx].detach().cpu()) for key, value in metric_tensors.items()}
                row = {"index": start + local_idx, "source": labels[start + local_idx], **row_metrics}
                metrics_rows.append(row)
                if len(sheet_rows) < args.num_vis_images:
                    sheet_rows.append(
                        (
                            _to_uint8(gt_01[local_idx]),
                            _to_uint8(pred_01[local_idx]),
                            row_metrics,
                            labels[start + local_idx],
                        )
                    )

    summary = {
        "dataset_dir": args.dataset_dir,
        "vae_path": args.vae_path,
        "decoder_checkpoint": args.decoder_checkpoint,
        "checkpoint_global_step": checkpoint_meta.get("global_step"),
        "checkpoint_metrics": checkpoint_meta.get("metrics", {}),
        "num_images": len(metrics_rows),
        "height": args.height,
        "width": args.width,
        "metrics_mean": {
            key: float(torch.cat(value).mean()) for key, value in accum.items() if value
        },
        "metrics_std": {
            key: float(torch.cat(value).std(unbiased=False)) for key, value in accum.items() if value
        },
    }

    with (output_dir / "metrics_per_image.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_rows, handle, indent=2)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    _make_sheet(sheet_rows, output_dir / "comparison_sheet.png", args.sheet_cols)
    print(json.dumps(summary["metrics_mean"], indent=2))
    print(f"Wrote {output_dir / 'comparison_sheet.png'}")
    print(f"Wrote {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
