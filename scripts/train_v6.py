#!/usr/bin/env python3
"""
train_v6.py — Standalone 2-Stage Trainer for BioBrain VisualFlowCortex V6 (Native Latent VAE + Scalable DiT).

Usage:
  python3 scripts/train_v6.py --tier 300m --img-size 256 --ckpt-dir /content/drive/MyDrive/BioBrain_Checkpoints
  python3 scripts/train_v6.py --tier 1b   --img-size 512 --ckpt-dir /path/to/ckpts
"""

import argparse
import os
import random
import time

import numpy as np
import torch
from PIL import Image

from visual_cortex import _encode_visual_text, _square, _to_u8_chw, _u8_to_unit, _v1_auto_caption
from visual_cortex_v6 import VAE_WARMUP_STEPS, VisualCortexV6


def load_modern_dataset(img_size=256, cache_path="/content/hai/hf_base_cache_v3.pt"):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if img_size == 256 and os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        items = cached.get("items") or []
        if items:
            print(f"Loaded {len(items):,} modern HQ images from {cache_path} in <1s!", flush=True)
            return items

    from datasets import load_dataset
    sources = [
        ("alfredplpl/anime-with-caption-cc0", "image", ("phi3_caption", "prompt"), "anime girl", "anime girl modern cel shaded full body illustration detailed background", 5000),
        ("none-yet/anime-captions", "image", ("text",), "anime character", "anime character vibrant detailed art illustration", 4000),
        ("brivangl/midjourney-v6-llava", "image", ("prompt", "llava"), "cinematic scene", "cinematic high aesthetic detailed scene", 3000),
        ("jxie/flickr8k", "image", ("caption_0",), "photograph", "photo realistic photograph", 2000),
    ]
    bank = []
    for repo, img_col, txt_cols, short_p, prefix, lim in sources:
        ds = load_dataset(repo, split="train", streaming=True, token=False)
        c_short = _encode_visual_text(short_p, 512, device="cpu")
        cnt = 0
        for row in ds:
            if cnt >= lim:
                break
            im = row.get(img_col)
            if im is None:
                continue
            im_sq = _square(im.convert("RGB"), img_size)
            u_hi = _to_u8_chw(im_sq)
            parts = [(row.get(tc) or "").strip()[:180] for tc in txt_cols if (row.get(tc) or "").strip()]
            cap = f"{prefix} {' '.join(parts)} {_v1_auto_caption(u_hi)}".strip()
            c_vec = _encode_visual_text(cap, 512, device="cpu")
            bank.append((None, u_hi, c_vec, c_short))
            cnt += 1
        print(f"Streamed {cnt:,} images from {repo}", flush=True)
    return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="300m", choices=["150m", "300m", "500m", "1b"])
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--vae-steps", type=int, default=VAE_WARMUP_STEPS)
    ap.add_argument("--dit-steps", type=int, default=50000)
    ap.add_argument("--save-every", type=int, default=500)
    args = ap.parse_args()

    vc = VisualCortexV6(ckpt_dir=args.ckpt_dir, tier=args.tier, img_size=args.img_size)
    vc.start()
    print("VisualCortexV6 initialized:", vc.snapshot(), flush=True)

    bank = load_modern_dataset(img_size=args.img_size)
    if len(bank) < 32:
        raise RuntimeError("Dataset too small to train V6")

    t0 = time.time()
    while vc.vae_steps < args.vae_steps:
        picks = random.sample(bank, vc.vae_batch_size)
        x = torch.stack([_u8_to_unit(p[1].flip(-1) if random.random() < 0.5 else p[1]) for p in picks], dim=0)
        vc.train_vae_step(x)
        if vc.vae_steps % 50 == 0:
            print(f"[VAE {vc.vae_steps}/{args.vae_steps}] rec={vc.vae_loss_ema:.4f} gan_d={vc.gan_d_loss_ema:.4f} z_std={vc.latent_scale:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if vc.vae_steps % args.save_every == 0:
            vc.save_checkpoint()

    vc.save_checkpoint()
    print(f"Stage 1 (NativeLatentVAE) complete at {vc.vae_steps} steps! Starting Stage 2 ({args.tier} Latent DiT)...", flush=True)

    while vc.dit_steps < args.dit_steps:
        picks = random.sample(bank, vc.dit_batch_size)
        x = torch.stack([_u8_to_unit(p[1].flip(-1) if random.random() < 0.5 else p[1]) for p in picks], dim=0)
        c = torch.stack([(p[3] if (len(p) >= 4 and random.random() < 0.40) else p[2]) for p in picks], dim=0)
        vc.train_dit_step(x, c)
        if vc.dit_steps % 50 == 0:
            print(f"[DiT-{args.tier} {vc.dit_steps}/{args.dit_steps}] loss={vc.dit_loss_ema:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vc.dit_steps % args.save_every == 0:
            vc.save_checkpoint()
            im = vc.imagine_v6("anime girl", steps=28, seed=42)
            out_p = os.path.join(args.ckpt_dir, f"v6_{args.tier}_sample_{vc.dit_steps}.png")
            Image.fromarray((im.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(out_p)
            print(f"Saved sample -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
