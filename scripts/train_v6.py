#!/usr/bin/env python3
"""
train_v6.py — Standalone 2-Stage Trainer for BioBrain VisualFlowCortex V6 (Native Latent VAE + Cross-Attention DiT).

Usage:
  python3 scripts/train_v6.py --tier 300m --img-size 256 --ckpt-dir checkpoints --cache-latents
  python3 scripts/train_v6.py --tier 500m --img-size 256 --grad-accum 4 --cache-latents
  python3 scripts/train_v6.py --tier 1b   --img-size 512 --grad-accum 8 --cache-latents
"""

import argparse
import os
import random
import time

import numpy as np
import torch
from PIL import Image

from visual_cortex import _encode_visual_text, _square, _to_u8_chw, _u8_to_unit, _v1_auto_caption
from visual_cortex_v6 import (
    VAE_WARMUP_STEPS,
    VisualCortexV6,
    _compute_psnr_and_edge_fidelity,
    _encode_visual_token_ids,
)


def _ensure_token_ids(item):
    """Attach deterministic token IDs for legacy cache tuples that only stored (None, u8, c_vec, c_short)."""
    if len(item) >= 6:
        return item
    # Legacy cache items don't retain raw caption text; default to minimal valid BOS token sequence
    # while new streamed datasets store full ordered token sequences!
    bos_only = _encode_visual_token_ids("art illustration detailed", device="cpu")
    short_toks = _encode_visual_token_ids("anime illustration", device="cpu")
    if len(item) == 4:
        return (item[0], item[1], item[2], item[3], bos_only, short_toks)
    return (item[0], item[1], item[2], item[2], bos_only, short_toks)


def load_modern_dataset(img_size=256, cache_path=""):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    cand_paths = [p for p in (cache_path, "/content/hai/hf_base_cache_v3.pt") if p]
    for cp in cand_paths:
        if img_size == 256 and os.path.isfile(cp):
            cached = torch.load(cp, map_location="cpu", weights_only=False)
            items = cached.get("items") or []
            if items:
                print(f"Loaded {len(items):,} modern HQ images from {cp} in <1s!", flush=True)
                return [_ensure_token_ids(it) for it in items]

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
        t_short = _encode_visual_token_ids(short_p, device="cpu")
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
            t_vec = _encode_visual_token_ids(cap, device="cpu")
            bank.append((None, u_hi, c_vec, c_short, t_vec, t_short))
            cnt += 1
        print(f"Streamed {cnt:,} images from {repo}", flush=True)
    return bank


def build_latent_cache(vc, bank, batch_size=32):
    """Pre-encode bank images (plus horizontal flips) through frozen VAE for 3-5x faster Stage-2 training."""
    t0 = time.time()
    latents = []
    latents_flip = []
    for i in range(0, len(bank), batch_size):
        chunk = bank[i : i + batch_size]
        x = torch.stack([_u8_to_unit(p[1]) for p in chunk], dim=0)
        xf = x.flip(-1)
        z = vc.encode_latents_batch(x).cpu()
        zf = vc.encode_latents_batch(xf).cpu()
        for j in range(z.shape[0]):
            latents.append(z[j])
            latents_flip.append(zf[j])
    print(f"Pre-encoded {len(latents):,} image latents (+ flips) in {time.time()-t0:.1f}s!", flush=True)
    return latents, latents_flip


def eval_vae(vc, val_bank):
    picks = val_bank[: min(8, len(val_bank))]
    x = torch.stack([_u8_to_unit(p[1]) for p in picks], dim=0).to(vc.device)
    with torch.no_grad():
        vc.vae.eval()
        recon, _, _ = vc.vae(x, deterministic=True)
    return _compute_psnr_and_edge_fidelity(recon, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="300m", choices=["150m", "300m", "500m", "1b"])
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--cache-path", default="")
    ap.add_argument("--vae-steps", type=int, default=VAE_WARMUP_STEPS)
    ap.add_argument("--dit-steps", type=int, default=50000)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--dit-lr", type=float, default=1.5e-4)
    ap.add_argument("--cache-latents", action="store_true", help="Pre-encode Stage-2 VAE latents in RAM for 3-5x speedup")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--polish-decoder-steps", type=int, default=0, help="Fine-tune ONLY the VAE decoder (encoder frozen -> zero DiT drift!)")
    args = ap.parse_args()

    vc = VisualCortexV6(ckpt_dir=args.ckpt_dir, tier=args.tier, img_size=args.img_size)
    vc.dit_base_lr = args.dit_lr
    vc.dit_total_steps = args.dit_steps
    vc.start()
    print("VisualCortexV6 initialized:", vc.snapshot(), flush=True)

    bank = load_modern_dataset(img_size=args.img_size, cache_path=args.cache_path)
    if len(bank) < 32:
        raise RuntimeError("Dataset too small to train V6")

    val_split = bank[:16]
    train_bank = bank[16:] if len(bank) > 64 else bank

    t0 = time.time()
    while vc.vae_steps < args.vae_steps:
        picks = random.sample(train_bank, min(vc.vae_batch_size, len(train_bank)))
        x = torch.stack([_u8_to_unit(p[1].flip(-1) if random.random() < 0.5 else p[1]) for p in picks], dim=0)
        vc.train_vae_step(x)
        if vc.vae_steps % 50 == 0:
            print(
                f"[VAE {vc.vae_steps}/{args.vae_steps}] rec={vc.vae_loss_ema:.4f} "
                f"fft={vc.vae_fft_ema:.4f} gan_d={vc.gan_d_loss_ema:.4f} "
                f"z_std={vc.latent_scale:.3f} ({time.time()-t0:.0f}s)",
                flush=True,
            )
        if vc.vae_steps % args.eval_every == 0:
            psnr, edge_l1 = eval_vae(vc, val_split)
            print(f"  [VAE Val @ {vc.vae_steps}] PSNR={psnr:.2f} dB | Edge-L1={edge_l1:.4f}", flush=True)
        if vc.vae_steps % args.save_every == 0:
            vc.save_checkpoint()

    vc.save_checkpoint()
    if args.polish_decoder_steps > 0:
        psnr0, edge0 = eval_vae(vc, val_split)
        print(f"Starting Decoder-Only VAE Polish ({args.polish_decoder_steps} steps, encoder 100% frozen!) | Before: PSNR={psnr0:.2f} dB Edge-L1={edge0:.4f}", flush=True)
        for p_step in range(1, args.polish_decoder_steps + 1):
            picks = random.sample(train_bank, min(vc.vae_batch_size, len(train_bank)))
            x = torch.stack([_u8_to_unit(p[1].flip(-1) if random.random() < 0.5 else p[1]) for p in picks], dim=0)
            vc.train_vae_decoder_only_step(x)
            if p_step % 250 == 0 or p_step == args.polish_decoder_steps:
                psnr_p, edge_p = eval_vae(vc, val_split)
                print(f"  [VAE-Dec-Polish {p_step}/{args.polish_decoder_steps}] PSNR={psnr_p:.2f} dB | Edge-L1={edge_p:.4f} | rec={vc.vae_loss_ema:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if p_step % 1000 == 0 or p_step == args.polish_decoder_steps:
                vc.save_checkpoint()
        print("Decoder-Only VAE Polish complete! Resuming Stage-2 Latent DiT with 100% intact DiT weights...", flush=True)

    print(f"Stage 1 (NativeLatentVAE) complete at {vc.vae_steps} steps! Starting Stage 2 ({args.tier} CrossAttn Latent DiT)...", flush=True)

    latent_cache = build_latent_cache(vc, train_bank, batch_size=max(8, vc.vae_batch_size)) if args.cache_latents else None
    grad_accum = max(1, int(args.grad_accum))

    while vc.dit_steps < args.dit_steps:
        for acc_i in range(grad_accum):
            idxs = random.sample(range(len(train_bank)), min(vc.dit_batch_size, len(train_bank)))
            flips = [random.random() < 0.5 for _ in idxs]
            use_short = [random.random() < 0.35 for _ in idxs]
            c = torch.stack([train_bank[i][3] if sh else train_bank[i][2] for i, sh in zip(idxs, use_short)], dim=0)
            toks = torch.stack([train_bank[i][5] if sh else train_bank[i][4] for i, sh in zip(idxs, use_short)], dim=0)
            if latent_cache is not None:
                z_list, zf_list = latent_cache
                z0 = torch.stack([zf_list[i] if fl else z_list[i] for i, fl in zip(idxs, flips)], dim=0)
                vc.train_dit_step_latents(z0, c, token_ids=toks, grad_accum=grad_accum, accum_step=acc_i)
            else:
                x = torch.stack([_u8_to_unit(train_bank[i][1].flip(-1) if fl else train_bank[i][1]) for i, fl in zip(idxs, flips)], dim=0)
                vc.train_dit_step(x, c, token_ids=toks, grad_accum=grad_accum, accum_step=acc_i)

        if vc.dit_steps % 50 == 0:
            print(f"[DiT-{args.tier} {vc.dit_steps}/{args.dit_steps}] loss={vc.dit_loss_ema:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vc.dit_steps % args.save_every == 0:
            vc.save_checkpoint()
            im = vc.imagine_v6("anime girl detailed illustration", steps=28, seed=42, n_drafts=2)
            out_p = os.path.join(args.ckpt_dir, f"v6_{args.tier}_sample_{vc.dit_steps}.png")
            Image.fromarray((im.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(out_p)
            print(f"Saved sample -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
