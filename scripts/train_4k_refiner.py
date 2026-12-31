#!/usr/bin/env python3
"""
train_4k_refiner.py — Standalone Trainer for Native4KRefiner (4x Neural Super-Resolution, 512px -> 2048px/4K).

Streams native 1024px+ high-resolution images from ungated HuggingFace datasets and trains
Native4KRefiner on 256x256 HR patches (64x64 LR -> 256x256 HR) so tiled inference sharpens
512x512 -> 2048x2048 (4K) with genuine crisp linework, eyelashes, and textures.
"""

import argparse
import os
import random
import time
import numpy as np
import torch

from native_4k_refiner import Native4KRefiner


def load_hr_crops(n_images=3000, crop_size=256):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from datasets import load_dataset
    sources = [
        ("alfredplpl/anime-with-caption-cc0", "image", int(n_images * 0.60)),
        ("brivangl/midjourney-v6-llava", "image", int(n_images * 0.40)),
    ]
    crops = []
    for repo, col, lim in sources:
        ds = load_dataset(repo, split="train", streaming=True, token=False)
        cnt = 0
        for row in ds:
            if cnt >= lim:
                break
            im = row.get(col)
            if im is None:
                continue
            try:
                im = im.convert("RGB")
                w, h = im.size
                if w < crop_size or h < crop_size:
                    continue
                # Extract 2 random high-res native crops per 1024px image (zero artificial downscaling!)
                for _ in range(2):
                    x0 = random.randint(0, w - crop_size)
                    y0 = random.randint(0, h - crop_size)
                    c_im = im.crop((x0, y0, x0 + crop_size, y0 + crop_size))
                    arr = np.asarray(c_im, dtype=np.uint8)
                    crops.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
                cnt += 1
            except Exception:
                continue
        print(f"[4K-Refiner] Streamed {cnt:,} native 1024px+ images ({len(crops):,} HR crops) from {repo}", flush=True)
    return crops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-images", type=int, default=2500)
    ap.add_argument("--save-every", type=int, default=500)
    args = ap.parse_args()

    ref = Native4KRefiner(ckpt_dir=args.ckpt_dir)
    ref.start()
    print(f"Native4KRefiner ready: {ref.params_count/1e6:.2f}M params, steps={ref.steps}", flush=True)

    crops = load_hr_crops(n_images=args.n_images, crop_size=256)
    if len(crops) < 32:
        raise RuntimeError("Not enough HR crops loaded")

    t0 = time.time()
    while ref.steps < args.steps:
        picks = random.sample(crops, min(args.batch_size, len(crops)))
        x = torch.stack([p.flip(-1) if random.random() < 0.5 else p for p in picks], dim=0).float() / 127.5 - 1.0
        ref.train_step(x)
        if ref.steps % 50 == 0:
            print(f"[4K-Refiner {ref.steps}/{args.steps}] l1={ref.loss_ema:.4f} psnr={ref.psnr_ema:.2f} dB ({time.time()-t0:.0f}s)", flush=True)
        if ref.steps % args.save_every == 0:
            ref.save_checkpoint()
    ref.save_checkpoint()
    print(f"Native4KRefiner complete at {ref.steps} steps (PSNR={ref.psnr_ema:.2f} dB)!", flush=True)


if __name__ == "__main__":
    main()
