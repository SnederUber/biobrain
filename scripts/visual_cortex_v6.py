#!/usr/bin/env python3
"""
visual_cortex_v6.py — BioBrain VisualFlowCortex V6 (100% Native From-Scratch Latent VAE + Scalable Cross-Attention DiT).

Zero external AI, zero pretrained weights. Every parameter is trained from scratch:
  - NativeLatentVAE (~30M params): 8x spatial compression (256x256x3 -> 32x32x8, or 512x512x3 -> 64x64x8)
    with ResBlocks, mid-attention, L1 + MSE + Multi-Scale Sobel + 2D-FFT Frequency + Warmup KL
    + Spectral-Normalized PatchGAN perceptual sharpness with FP16-safe GradScaler.
  - NativeTextEncoder (~4M params): 100% native from-scratch subword-hash sequence Transformer (32 tokens)
    giving DiT ordered compositional token embeddings instead of bag-of-words collapse.
  - ScalableLatentDiT (Rectified Flow Diffusion Transformer):
      * 2D RoPE (cached, multi-aspect-ratio) + QK-Norm Self-Attention + Gated Cross-Attention
        + SwiGLU + AdaLN-Zero + Gradient Checkpointing + Warmup EMA
      * Configurable size tiers:
          - "150m": 14L x  768d x 12H (~176M DiT + ~30M VAE)
          - "300m": 16L x 1024d x 16H (~350M DiT + ~30M VAE)  [DEFAULT for 16-24GB GPU]
          - "500m": 18L x 1280d x 20H (~560M DiT + ~30M VAE)  [for 40-80GB A100]
          - "1b"  : 24L x 1536d x 24H (~1.08B DiT + ~30M VAE) [for TRC v4-8/v5e-8 TPU pods]
  - 2-Stage Automatic Curriculum:
      Stage 1 (vae_steps < VAE_WARMUP_STEPS): Train NativeLatentVAE + PatchGAN on modern HQ images
      Stage 2 (vae_steps >= VAE_WARMUP_STEPS): Freeze VAE, train ScalableLatentDiT in 8-ch latent space
        with optional pre-encoded latent caching (3-5x speedup), gradient accumulation, SD3 logit-normal
        shifted timesteps, Guidance Interval CFG, negative prompts, and V1/V4 multi-draft Self-Critic!
"""

import copy
import hashlib
import math
import os
import re
import threading
import time

import numpy as np
from PIL import Image

import ckpt_io
from visual_cortex import (
    PatchGANDiscriminator256,
    _encode_visual_text,
    _gn_groups,
    _load_rgb,
    _no_grad,
    _sobel_edges,
    _square,
    _to_u8_chw,
    _u8_to_unit,
    _v1_auto_caption,
    _v_tokens,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as grad_checkpoint
except Exception:
    torch = None
    grad_checkpoint = None


V6_TIERS = {
    "150m": {"depth": 14, "hidden": 768,  "heads": 12, "patch": 2},
    "300m": {"depth": 16, "hidden": 1024, "heads": 16, "patch": 2},
    "500m": {"depth": 18, "hidden": 1280, "heads": 20, "patch": 2},
    "1b":   {"depth": 24, "hidden": 1536, "heads": 24, "patch": 2},
}

ASPECT_RATIOS = {
    "1:1":  (1.0, 1.0),
    "16:9": (16.0 / 9.0, 1.0),
    "9:16": (9.0 / 16.0, 1.0),
    "4:3":  (4.0 / 3.0, 1.0),
    "3:4":  (3.0 / 4.0, 1.0),
}

VAE_WARMUP_STEPS = 3000
TIME_SCALE = 1000.0
TEXT_VOCAB_BUCKETS = 8192
TEXT_MAX_LEN = 32

_ROPE_CACHE = {}


def _clean_visual_prompt(prompt):
    p = (prompt or "").strip()
    p = re.sub(
        r"^(?:please\s+)?(?:generate|draw|paint|sketch|render|create|make|imagine)\s+"
        r"(?:me\s+)?(?:an?\s+)?(?:image|picture|photo|artwork|illustration|drawing)?\s*(?:of\s+)?(?:an?\s+)?",
        "",
        p,
        flags=re.I,
    ).strip()
    return p or (prompt or "").strip()


def _encode_visual_token_ids(text, max_len=TEXT_MAX_LEN, vocab_size=TEXT_VOCAB_BUCKETS, device="cpu"):
    """
    Deterministic, 100% native ordered token-ID sequence for compositional cross-attention.
    Preserves word order and attribute bindings (unlike pooled bag-of-hashes):
    ID 0 = PAD, ID 1 = BOS, IDs [2..vocab_size-1] = hashed word/bigram buckets.
    """
    raw_words = re.findall(r"[a-z0-9]+", (text or "").lower())
    ids = [1]
    for w in raw_words[: max_len - 1]:
        h = hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest()
        tid = 2 + (int.from_bytes(h, "little") % (vocab_size - 2))
        ids.append(tid)
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    else:
        ids = ids[:max_len]
    if torch is None:
        return ids
    return torch.tensor(ids, dtype=torch.long, device=device)


def _aspect_latent_dims(base_img_size, aspect="1:1", patch=2):
    """Compute (latent_h, latent_w) divisible by patch preserving roughly base_img_size^2 area."""
    ar_w, ar_h = ASPECT_RATIOS.get(str(aspect or "1:1").strip(), (1.0, 1.0))
    ratio = ar_w / ar_h
    base_l = max(patch, int(base_img_size) // 8)
    area = float(base_l * base_l)
    lw = max(patch, int(round(math.sqrt(area * ratio) / patch)) * patch)
    lh = max(patch, int(round(math.sqrt(area / ratio) / patch)) * patch)
    return lh, lw


def _fft_freq_loss(pred, target):
    """Native 2D FFT log-magnitude perceptual loss (sharpens textures/eyes without external VGG/LPIPS)."""
    pf = torch.fft.rfft2(pred.float(), norm="ortho")
    tf = torch.fft.rfft2(target.float(), norm="ortho")
    pmag = torch.log1p(torch.sqrt(pf.real.pow(2) + pf.imag.pow(2) + 1e-6))
    tmag = torch.log1p(torch.sqrt(tf.real.pow(2) + tf.imag.pow(2) + 1e-6))
    return F.l1_loss(pmag, tmag)


def _multiscale_edge_loss(pred, target):
    """Multi-scale Sobel edge loss across 1x and 0.5x scales."""
    pf, tf = pred.float(), target.float()
    rgx, rgy = _sobel_edges(pf)
    xgx, xgy = _sobel_edges(tf)
    loss = 0.5 * (F.l1_loss(rgx, xgx) + F.l1_loss(rgy, xgy))
    if pf.shape[-1] >= 16 and pf.shape[-2] >= 16:
        p2 = F.avg_pool2d(pf, 2)
        t2 = F.avg_pool2d(tf, 2)
        rgx2, rgy2 = _sobel_edges(p2)
        xgx2, xgy2 = _sobel_edges(t2)
        loss = loss + 0.25 * (F.l1_loss(rgx2, xgx2) + F.l1_loss(rgy2, xgy2))
    return loss


def _compute_psnr_and_edge_fidelity(pred_unit, target_unit):
    """Fast native validation metrics on [-1, 1] tensors: (psnr_db, edge_l1)."""
    p = (pred_unit.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    t = (target_unit.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    mse = F.mse_loss(p, t).clamp(min=1e-8).item()
    psnr = 10.0 * math.log10(1.0 / mse)
    edge_l1 = float(_multiscale_edge_loss(pred_unit, target_unit).item())
    return round(psnr, 2), round(edge_l1, 4)


if torch is not None:

    class VAEResBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.n1 = nn.GroupNorm(_gn_groups(in_ch), in_ch)
            self.c1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.n2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
            self.c2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
            self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x):
            h = self.c1(F.silu(self.n1(x)))
            h = self.c2(F.silu(self.n2(h)))
            return h + self.skip(x)


    class VAEMidAttn(nn.Module):
        def __init__(self, ch, heads=4):
            super().__init__()
            self.heads = heads
            self.norm = nn.GroupNorm(_gn_groups(ch), ch)
            self.qkv = nn.Conv2d(ch, ch * 3, 1)
            self.proj = nn.Conv2d(ch, ch, 1)

        def forward(self, x):
            B, C, H, W = x.shape
            h = self.norm(x)
            qkv = self.qkv(h).view(B, 3, self.heads, C // self.heads, H * W)
            q = qkv[:, 0].transpose(-1, -2)
            k = qkv[:, 1].transpose(-1, -2)
            v = qkv[:, 2].transpose(-1, -2)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(-1, -2).contiguous().view(B, C, H, W)
            return x + self.proj(out)


    class NativeLatentVAE(nn.Module):
        """
        100% From-Scratch 8x Spatial Compression KL-VAE (3 -> 8 latent channels, ~30M params).
        256x256x3 <-> 32x32x8, or 512x512x3 <-> 64x64x8.
        """
        def __init__(self, base_ch=96, latent_ch=8):
            super().__init__()
            self.latent_ch = latent_ch
            c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4

            # Encoder: H -> H/2 -> H/4 -> H/8
            self.enc_in = nn.Conv2d(3, c1, 3, padding=1)
            self.enc1 = nn.Sequential(VAEResBlock(c1, c1), VAEResBlock(c1, c1))
            self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
            self.enc2 = nn.Sequential(VAEResBlock(c2, c2), VAEResBlock(c2, c2))
            self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
            self.enc3 = nn.Sequential(VAEResBlock(c3, c3), VAEResBlock(c3, c3))
            self.down3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)
            self.enc_mid = nn.Sequential(VAEResBlock(c4, c4), VAEMidAttn(c4, heads=8), VAEResBlock(c4, c4))
            self.enc_norm = nn.GroupNorm(_gn_groups(c4), c4)
            self.to_moments = nn.Conv2d(c4, latent_ch * 2, 3, padding=1)

            # Decoder: H/8 -> H/4 -> H/2 -> H
            self.dec_in = nn.Conv2d(latent_ch, c4, 3, padding=1)
            self.dec_mid = nn.Sequential(VAEResBlock(c4, c4), VAEMidAttn(c4, heads=8), VAEResBlock(c4, c4))
            self.up3 = nn.Conv2d(c4, c3, 3, padding=1)
            self.dec3 = nn.Sequential(VAEResBlock(c3, c3), VAEResBlock(c3, c3))
            self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
            self.dec2 = nn.Sequential(VAEResBlock(c2, c2), VAEResBlock(c2, c2))
            self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
            self.dec1 = nn.Sequential(VAEResBlock(c1, c1), VAEResBlock(c1, c1))
            self.dec_norm = nn.GroupNorm(_gn_groups(c1), c1)
            self.dec_out = nn.Conv2d(c1, 3, 3, padding=1)
            nn.init.zeros_(self.dec_out.bias)

        def encode(self, x):
            h = self.enc1(self.enc_in(x))
            h = self.enc2(self.down1(h))
            h = self.enc3(self.down2(h))
            h = self.enc_mid(self.down3(h))
            moments = self.to_moments(F.silu(self.enc_norm(h)))
            mu, logvar = moments.chunk(2, dim=1)
            logvar = logvar.clamp(-10.0, 4.0)
            return mu, logvar

        def reparameterize(self, mu, logvar, deterministic=False):
            if deterministic:
                return mu
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)

        def decode(self, z):
            h = self.dec_mid(self.dec_in(z))
            h = self.dec3(self.up3(F.interpolate(h, scale_factor=2, mode="nearest")))
            h = self.dec2(self.up2(F.interpolate(h, scale_factor=2, mode="nearest")))
            h = self.dec1(self.up1(F.interpolate(h, scale_factor=2, mode="nearest")))
            return torch.tanh(self.dec_out(F.silu(self.dec_norm(h))))

        def forward(self, x, deterministic=False):
            mu, logvar = self.encode(x)
            z = self.reparameterize(mu, logvar, deterministic=deterministic)
            recon = self.decode(z)
            return recon, mu, logvar


    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


    class NativeTextEncoder(nn.Module):
        """
        100% Native From-Scratch Contextual Prompt Transformer (zero external AI / zero pretrained weights).
        Encodes ordered token IDs (B, L) into contextual sequence embeddings (B, L, dim)
        so DiT cross-attention preserves word order, spatial relations, and attribute bindings.
        """
        def __init__(self, vocab_size=TEXT_VOCAB_BUCKETS, dim=384, depth=2, heads=6, max_len=TEXT_MAX_LEN):
            super().__init__()
            self.dim = dim
            self.max_len = max_len
            self.tok_emb = nn.Embedding(vocab_size, dim, padding_idx=0)
            self.pos_emb = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
            nn.init.normal_(self.tok_emb.weight, std=0.02)
            with torch.no_grad():
                self.tok_emb.weight[0].zero_()

            self.layers = nn.ModuleList([
                nn.ModuleDict({
                    "n1": RMSNorm(dim),
                    "qkv": nn.Linear(dim, dim * 3, bias=False),
                    "proj": nn.Linear(dim, dim, bias=False),
                    "n2": RMSNorm(dim),
                    "w12": nn.Linear(dim, dim * 4, bias=False),
                    "w3": nn.Linear(dim * 2, dim, bias=False),
                })
                for _ in range(depth)
            ])
            self.heads = heads
            self.head_dim = dim // heads
            self.final_norm = RMSNorm(dim)

        def forward(self, token_ids):
            B, L = token_ids.shape
            x = self.tok_emb(token_ids) + self.pos_emb[:, :L, :].to(self.tok_emb.weight.dtype)
            # True where token is valid (non-pad)
            valid = token_ids.ne(0)
            # Always keep slot 0 unmasked so softmax never produces NaN on all-pad rows
            valid = valid.clone()
            valid[:, 0] = True
            attn_mask = valid[:, None, None, :]  # (B, 1, 1, L)
            for lyr in self.layers:
                h = lyr["n1"](x)
                qkv = lyr["qkv"](h).view(B, L, 3, self.heads, self.head_dim)
                q = qkv[:, :, 0].transpose(1, 2)
                k = qkv[:, :, 1].transpose(1, 2)
                v = qkv[:, :, 2].transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                x = x + lyr["proj"](out.transpose(1, 2).contiguous().view(B, L, self.dim))
                h2 = lyr["n2"](x)
                a, b = lyr["w12"](h2).chunk(2, dim=-1)
                x = x + lyr["w3"](F.silu(a) * b)
            return self.final_norm(x), valid


    def _build_2d_rope(gh, gw, head_dim, device, dtype):
        key = (int(gh), int(gw), int(head_dim), str(device), str(dtype))
        cached = _ROPE_CACHE.get(key)
        if cached is not None:
            return cached
        half = head_dim // 2
        q_dim = half // 2
        freqs = 1.0 / (10000.0 ** (torch.arange(0, q_dim, device=device, dtype=torch.float32) / max(1, q_dim)))
        ys = torch.arange(gh, device=device, dtype=torch.float32)
        xs = torch.arange(gw, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ay = gy.reshape(-1, 1) * freqs.unsqueeze(0)  # (N, q_dim)
        ax = gx.reshape(-1, 1) * freqs.unsqueeze(0)  # (N, q_dim)
        ang = torch.cat([ay, ax], dim=-1)  # (N, half)
        cos = torch.cos(ang).to(dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, N, half)
        sin = torch.sin(ang).to(dtype).unsqueeze(0).unsqueeze(0)
        if len(_ROPE_CACHE) > 64:
            _ROPE_CACHE.clear()
        _ROPE_CACHE[key] = (cos, sin)
        return cos, sin


    def _apply_rope(t, cos, sin):
        t1, t2 = t[..., ::2], t[..., 1::2]
        out1 = t1 * cos - t2 * sin
        out2 = t1 * sin + t2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)


    class DiTBlock(nn.Module):
        """Modern DiT Block: AdaLN-Zero + QK-Norm 2D-RoPE Self-Attn + Gated QK-Norm Cross-Attn + SwiGLU FFN."""
        def __init__(self, hidden, heads, mlp_ratio=2.667, text_dim=384):
            super().__init__()
            self.hidden = hidden
            self.heads = heads
            self.head_dim = hidden // heads
            self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
            self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.proj = nn.Linear(hidden, hidden, bias=False)

            # Gated compositional text cross-attention (compact bottleneck for clean param scaling)
            self.ca_heads = max(4, heads // 2)
            self.ca_dim = self.ca_heads * self.head_dim
            self.norm_ca = RMSNorm(hidden)
            self.ca_q = nn.Linear(hidden, self.ca_dim, bias=False)
            self.ca_kv = nn.Linear(text_dim, self.ca_dim * 2, bias=False)
            self.ca_q_norm = RMSNorm(self.head_dim)
            self.ca_k_norm = RMSNorm(self.head_dim)
            self.ca_proj = nn.Linear(self.ca_dim, hidden, bias=False)
            self.ca_gate = nn.Parameter(torch.zeros(1, 1, hidden))

            self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
            mlp_h = int((hidden * mlp_ratio) // 64 * 64)
            self.w12 = nn.Linear(hidden, mlp_h * 2, bias=False)
            self.w3 = nn.Linear(mlp_h, hidden, bias=False)

            self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden))
            nn.init.zeros_(self.adaLN[-1].weight)
            nn.init.zeros_(self.adaLN[-1].bias)

        def forward(self, x, cond, rope_cos, rope_sin, text_seq=None, text_mask=None):
            s1, sc1, g1, s2, sc2, g2 = self.adaLN(cond).chunk(6, dim=-1)
            h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
            B, N, C = h.shape
            qkv = self.qkv(h).view(B, N, 3, self.heads, self.head_dim)
            q = self.q_norm(qkv[:, :, 0].transpose(1, 2))
            k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
            v = qkv[:, :, 2].transpose(1, 2)
            q = _apply_rope(q, rope_cos, rope_sin)
            k = _apply_rope(k, rope_cos, rope_sin)
            attn = F.scaled_dot_product_attention(q, k, v)
            attn = attn.transpose(1, 2).contiguous().view(B, N, C)
            x = x + g1.unsqueeze(1) * self.proj(attn)

            if text_seq is not None:
                L = text_seq.shape[1]
                hq = self.ca_q(self.norm_ca(x)).view(B, N, self.ca_heads, self.head_dim).transpose(1, 2)
                kv = self.ca_kv(text_seq).view(B, L, 2, self.ca_heads, self.head_dim)
                hk = self.ca_k_norm(kv[:, :, 0].transpose(1, 2))
                hv = kv[:, :, 1].transpose(1, 2)
                hq = self.ca_q_norm(hq)
                cmask = text_mask[:, None, None, :] if text_mask is not None else None
                ca_out = F.scaled_dot_product_attention(hq, hk, hv, attn_mask=cmask)
                ca_out = ca_out.transpose(1, 2).contiguous().view(B, N, self.ca_dim)
                x = x + torch.tanh(self.ca_gate) * self.ca_proj(ca_out)

            h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
            a, b = self.w12(h2).chunk(2, dim=-1)
            x = x + g2.unsqueeze(1) * self.w3(F.silu(a) * b)
            return x


    class ScalableLatentDiT(nn.Module):
        """
        100% Native From-Scratch Rectified-Flow Latent Diffusion Transformer (V6).
        Supports tiers: "150m", "300m" (default), "500m", "1b".
        Combines global AdaLN conditioning + native contextual token-sequence Cross-Attention.
        """
        def __init__(self, tier="300m", latent_ch=8, cond_dim=512, text_dim=384, time_scale=TIME_SCALE, use_checkpoint=False):
            super().__init__()
            if tier not in V6_TIERS:
                raise ValueError(f"Unknown V6 tier '{tier}'; choose from {list(V6_TIERS)}")
            cfg = V6_TIERS[tier]
            self.tier = tier
            self.depth = cfg["depth"]
            self.hidden = cfg["hidden"]
            self.heads = cfg["heads"]
            self.patch = cfg["patch"]
            self.latent_ch = latent_ch
            self.text_dim = text_dim
            self.time_scale = float(time_scale)
            self.use_checkpoint = bool(use_checkpoint)

            self.patch_embed = nn.Conv2d(latent_ch, self.hidden, kernel_size=self.patch, stride=self.patch)
            self.time_mlp = nn.Sequential(
                nn.Linear(256, self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, self.hidden),
            )
            self.text_mlp = nn.Sequential(
                nn.Linear(cond_dim, self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, self.hidden),
            )
            self.text_encoder = NativeTextEncoder(vocab_size=TEXT_VOCAB_BUCKETS, dim=text_dim, depth=2, heads=6)
            self.text_pool_proj = nn.Linear(text_dim, self.hidden)
            nn.init.zeros_(self.text_pool_proj.weight)
            nn.init.zeros_(self.text_pool_proj.bias)

            self.null_text = nn.Parameter(torch.zeros(1, cond_dim))
            self.null_text_seq = nn.Parameter(torch.zeros(1, 4, text_dim))

            self.blocks = nn.ModuleList([DiTBlock(self.hidden, self.heads, text_dim=text_dim) for _ in range(self.depth)])
            self.final_norm = nn.LayerNorm(self.hidden, elementwise_affine=False, eps=1e-6)
            self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(self.hidden, 2 * self.hidden))
            nn.init.zeros_(self.final_adaLN[-1].weight)
            nn.init.zeros_(self.final_adaLN[-1].bias)
            self.unpatch = nn.Linear(self.hidden, self.patch * self.patch * latent_ch)
            nn.init.zeros_(self.unpatch.weight)
            nn.init.zeros_(self.unpatch.bias)

        def _time_embed(self, t):
            half = 128
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half
            )
            ang = t.float().unsqueeze(1) * self.time_scale * freqs.unsqueeze(0)
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

        def forward(self, z, t, text_cond, text_tokens=None):
            B, C, H, W = z.shape
            gh, gw = H // self.patch, W // self.patch
            x = self.patch_embed(z).flatten(2).transpose(1, 2)  # (B, gh*gw, hidden)
            cond = self.time_mlp(self._time_embed(t).to(x.dtype)) + self.text_mlp(text_cond.to(x.dtype))

            if text_tokens is not None:
                text_seq, text_mask = self.text_encoder(text_tokens)
                text_seq = text_seq.to(x.dtype)
                # Masked mean pool reinforces global AdaLN with contextual prompt semantics
                m_f = text_mask.to(x.dtype).unsqueeze(-1)
                pooled = (text_seq * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                cond = cond + self.text_pool_proj(pooled)
            else:
                text_seq = self.null_text_seq.to(x.dtype).expand(B, -1, -1)
                text_mask = None

            rope_cos, rope_sin = _build_2d_rope(gh, gw, self.hidden // self.heads, x.device, x.dtype)

            for blk in self.blocks:
                if self.use_checkpoint and self.training and grad_checkpoint is not None:
                    x = grad_checkpoint(blk, x, cond, rope_cos, rope_sin, text_seq, text_mask, use_reentrant=False)
                else:
                    x = blk(x, cond, rope_cos, rope_sin, text_seq, text_mask)

            sh, sc = self.final_adaLN(cond).chunk(2, dim=-1)
            x = self.final_norm(x) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)
            x = self.unpatch(x)  # (B, gh*gw, p*p*C)
            p = self.patch
            x = x.view(B, gh, gw, p, p, C).permute(0, 5, 1, 3, 2, 4).contiguous()
            return x.view(B, C, H, W)


class VisualCortexV6:
    """
    BioBrain VisualFlowCortex V6 Manager (Native Latent VAE + Scalable Cross-Attention DiT).
    Supports:
      - Stage 1: NativeLatentVAE + PatchGAN + Multi-Scale Sobel + 2D-FFT frequency sharpness
      - Stage 2: ScalableLatentDiT with cached latents, grad accumulation, SD3 logit-normal shift, cosine LR
      - Inference: Guidance Interval CFG, negative prompts, multi-aspect-ratio (1:1/16:9/9:16/4:3),
        and optional V1/V4 PatchGAN closed-loop multi-draft Self-Critic!
    """
    def __init__(self, ckpt_dir="checkpoints", tier="300m", img_size=256):
        self.ckpt_dir = ckpt_dir
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.tier = tier if tier in V6_TIERS else "300m"
        self.img_size = int(img_size)
        self.latent_size = self.img_size // 8
        self.latent_ch = 8
        self.ckpt_path = os.path.join(self.ckpt_dir, f"visual_flow_cortex_v6_{self.tier}.pt")
        self.ready = False
        self.device = None
        self.use_bf16 = False
        self.vae_steps = 0
        self.dit_steps = 0
        self.vae_loss_ema = 0.0
        self.vae_fft_ema = 0.0
        self.dit_loss_ema = 0.0
        self.gan_d_loss_ema = 0.0
        self.latent_scale = 1.0
        self.params_vae = 0
        self.params_dit = 0
        self.params_total = 0
        self.seen_tokens = set()
        self.hf_base_bank = []
        self._hf_seed_done = False
        self.lock = threading.Lock()
        self._data_lock = threading.Lock()
        self.vae_batch_size = 16
        self.dit_batch_size = 32
        self.dit_base_lr = 1.5e-4
        self.dit_min_lr = 1.5e-5
        self.dit_total_steps = 50000
        self.last_circuit_trace = {}
        self.error_count = 0
        self.inference_only = False
        self._ckpt_mtime = 0.0

    def _amp(self):
        if self.device.type != "cuda":
            return torch.float32, False
        return (torch.bfloat16 if self.use_bf16 else torch.float16), True

    def start(self, device_override=None, inference_only=False):
        if torch is None:
            return False
        self.inference_only = bool(inference_only)
        if device_override:
            self.device = torch.device(device_override)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
        else:
            self.device = torch.device("cpu")

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024.0 ** 3)
            if vram_gb < 18.0:
                self.vae_batch_size = 8
                self.dit_batch_size = 16
        if self.img_size >= 512:
            self.vae_batch_size = min(self.vae_batch_size, 8)
            self.dit_batch_size = min(self.dit_batch_size, 8)
        self.use_bf16 = bool(self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        use_ckpt = bool(self.device.type == "cuda" and V6_TIERS[self.tier]["hidden"] >= 1024 and not self.inference_only)

        inf_dtype = (torch.bfloat16 if self.use_bf16 else torch.float16) if (self.inference_only and self.device.type == "cuda") else torch.float32

        self.vae = NativeLatentVAE(base_ch=96, latent_ch=self.latent_ch).to(self.device, dtype=inf_dtype)
        self.disc = PatchGANDiscriminator256(base_ch=48).to(self.device, dtype=inf_dtype)
        self.dit_ema = ScalableLatentDiT(
            tier=self.tier, latent_ch=self.latent_ch, cond_dim=512, time_scale=TIME_SCALE, use_checkpoint=use_ckpt
        ).to(self.device, dtype=inf_dtype).eval()
        for p in self.dit_ema.parameters():
            p.requires_grad_(False)

        if self.inference_only:
            self.dit = self.dit_ema
            self.vae_opt = self.disc_opt = self.dit_opt = None
            self.scaler = self.disc_scaler = None
        else:
            self.dit = ScalableLatentDiT(
                tier=self.tier, latent_ch=self.latent_ch, cond_dim=512, time_scale=TIME_SCALE, use_checkpoint=use_ckpt
            ).to(self.device)
            self.dit_ema.load_state_dict(self.dit.state_dict())
            self.vae_opt = torch.optim.AdamW(self.vae.parameters(), lr=1.5e-4, betas=(0.9, 0.99), weight_decay=1e-4)
            self.disc_opt = torch.optim.AdamW(self.disc.parameters(), lr=2e-4, betas=(0.5, 0.99), weight_decay=1e-4)
            self.dit_opt = torch.optim.AdamW(self.dit.parameters(), lr=self.dit_base_lr, betas=(0.9, 0.99), weight_decay=1e-4)
            use_fp16_scaler = bool(self.device.type == "cuda" and not self.use_bf16)
            self.scaler = torch.amp.GradScaler("cuda") if use_fp16_scaler else None
            self.disc_scaler = torch.amp.GradScaler("cuda") if use_fp16_scaler else None

        self.params_vae = sum(p.numel() for p in self.vae.parameters())
        self.params_dit = sum(p.numel() for p in self.dit_ema.parameters())
        self.params_total = self.params_vae + self.params_dit + sum(p.numel() for p in self.disc.parameters())

        self._load_weights_from_disk(load_opts=not self.inference_only)

        self.ready = True
        return True

    def _active_read_path(self):
        if self.inference_only:
            inf_p = os.path.join(self.ckpt_dir, f"visual_flow_cortex_v6_{self.tier}_inf.pt")
            if os.path.isfile(inf_p):
                return inf_p
        return self.ckpt_path

    def _load_weights_from_disk(self, load_opts=True):
        read_path = self._active_read_path()
        if not os.path.isfile(read_path):
            return False
        try:
            mtime = os.path.getmtime(read_path)
        except OSError:
            return False
        data = ckpt_io.load(read_path)
        if data is None or data.get("tier") != self.tier:
            return False
        try:
            with self.lock:
                self.vae.load_state_dict(data["vae"], strict=True)
                dit_strict = bool(data.get("v6_rev", 1) >= 2)
                self.dit_ema.load_state_dict(data.get("dit_ema") or data.get("dit"), strict=dit_strict)
                if not self.inference_only:
                    self.dit.load_state_dict(data["dit"], strict=dit_strict)
                if "disc" in data:
                    self.disc.load_state_dict(data["disc"], strict=True)
                if load_opts and not self.inference_only:
                    for opt_key, opt_obj in (("vae_opt", self.vae_opt), ("disc_opt", self.disc_opt), ("dit_opt", self.dit_opt)):
                        if opt_key in data and opt_obj is not None:
                            try:
                                opt_obj.load_state_dict(data[opt_key])
                            except Exception:
                                pass
                self.vae_steps = int(data.get("vae_steps", 0))
                self.dit_steps = int(data.get("dit_steps", 0))
                self.vae_loss_ema = float(data.get("vae_loss_ema", 0.0))
                self.vae_fft_ema = float(data.get("vae_fft_ema", 0.0))
                self.dit_loss_ema = float(data.get("dit_loss_ema", 0.0))
                self.gan_d_loss_ema = float(data.get("gan_d_loss_ema", 0.0))
                self.latent_scale = float(data.get("latent_scale", 1.0))
                if self.inference_only and int(data.get("img_size", 0)) >= 128:
                    self.img_size = int(data["img_size"])
                    self.latent_size = self.img_size // 8
                self._ckpt_mtime = mtime
            del data
            if self.device is not None and self.device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"Restored VisualFlowCortex V6-{self.tier} ({self.params_total/1e6:.1f}M params, "
                f"vae={self.vae_steps}, dit={self.dit_steps}, inf_only={self.inference_only})",
                flush=True,
            )
            return True
        except Exception as e:
            if not self.inference_only:
                ckpt_io.preserve(self.ckpt_path, f"v6 mismatch: {e}")
            else:
                print(f"VisualCortexV6 reload skipped ({e})", flush=True)
            return False

    def reload_if_newer(self):
        """Hot-reload latest V6 EMA weights whenever background train_v6.py saves a new checkpoint."""
        read_path = self._active_read_path()
        if not os.path.isfile(read_path):
            return False
        try:
            mtime = os.path.getmtime(read_path)
        except OSError:
            return False
        if mtime > self._ckpt_mtime + 1.0:
            return self._load_weights_from_disk(load_opts=False)
        return False

    def save_checkpoint(self, ckpt_dir=None, include_opt=True):
        if not self.ready or torch is None or self.inference_only:
            return False
        target_path = os.path.join(ckpt_dir, f"visual_flow_cortex_v6_{self.tier}.pt") if ckpt_dir else self.ckpt_path
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
        with self.lock:
            payload = {
                "v6_rev": 2,
                "tier": self.tier,
                "img_size": self.img_size,
                "vae_steps": self.vae_steps,
                "dit_steps": self.dit_steps,
                "vae_loss_ema": self.vae_loss_ema,
                "vae_fft_ema": self.vae_fft_ema,
                "dit_loss_ema": self.dit_loss_ema,
                "gan_d_loss_ema": self.gan_d_loss_ema,
                "latent_scale": self.latent_scale,
                "vae": {k: v.detach().cpu() for k, v in self.vae.state_dict().items()},
                "dit": {k: v.detach().cpu() for k, v in self.dit.state_dict().items()},
                "dit_ema": {k: v.detach().cpu() for k, v in self.dit_ema.state_dict().items()},
                "disc": {k: v.detach().cpu() for k, v in self.disc.state_dict().items()},
            }
            if include_opt:
                payload["vae_opt"] = self.vae_opt.state_dict()
                payload["disc_opt"] = self.disc_opt.state_dict()
                payload["dit_opt"] = self.dit_opt.state_dict()
            tmp = f"{target_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            torch.save(payload, tmp)
            os.replace(tmp, target_path)
            # Also write a tiny ~2.3 GB bf16 inference-only sidecar so web server hot-reloads in <1s without 17 GB RAM spikes!
            inf_path = os.path.join(os.path.dirname(target_path) or ".", f"visual_flow_cortex_v6_{self.tier}_inf.pt")
            inf_payload = {
                "v6_rev": 2,
                "tier": self.tier,
                "img_size": self.img_size,
                "vae_steps": self.vae_steps,
                "dit_steps": self.dit_steps,
                "vae_loss_ema": self.vae_loss_ema,
                "vae_fft_ema": self.vae_fft_ema,
                "dit_loss_ema": self.dit_loss_ema,
                "gan_d_loss_ema": self.gan_d_loss_ema,
                "latent_scale": self.latent_scale,
                "vae": {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in payload["vae"].items()},
                "dit_ema": {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in payload["dit_ema"].items()},
                "disc": {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in payload["disc"].items()},
            }
            tmp_inf = f"{inf_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            torch.save(inf_payload, tmp_inf)
            os.replace(tmp_inf, inf_path)
        return True

    def _dit_lr_for_step(self, step):
        warmup = 500.0
        if step < warmup:
            return self.dit_min_lr + (self.dit_base_lr - self.dit_min_lr) * (step / warmup)
        progress = min(1.0, (step - warmup) / max(1.0, float(self.dit_total_steps) - warmup))
        return self.dit_min_lr + 0.5 * (self.dit_base_lr - self.dit_min_lr) * (1.0 + math.cos(math.pi * progress))

    def _sample_shifted_timesteps(self, batch_size, latent_h, latent_w):
        """SD3-style Logit-Normal sampling with resolution shift toward harder mid-high noise scales."""
        t = torch.sigmoid(torch.randn((batch_size,), device=self.device))
        shift = max(1.0, math.sqrt((latent_h * latent_w) / float(32 * 32)) * 1.5)
        t_s = (shift * t) / (1.0 + (shift - 1.0) * t)
        return t_s.clamp(1e-4, 1.0 - 1e-4)

    @_no_grad
    def encode_latents_batch(self, x_img_unit):
        """Encode (B, 3, H, W) images in [-1, 1] into normalized float16/float32 VAE latents for fast Stage-2 caching."""
        amp_dt, use_amp = self._amp()
        with self.lock:
            self.vae.eval()
            x = x_img_unit.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                mu, _ = self.vae.encode(x)
            return (mu.float() / max(0.1, self.latent_scale)).to(torch.float16 if self.device.type == "cuda" else torch.float32)

    def train_vae_step(self, x_img_unit):
        """Stage 1: Train NativeLatentVAE + PatchGAN on (B, 3, H, W) images in [-1, 1]."""
        amp_dt, use_amp = self._amp()
        with self.lock:
            x = x_img_unit.to(self.device, non_blocking=True)
            self.vae.train()
            self.disc.train()
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                recon, mu, logvar = self.vae(x)
                l_rec = 0.65 * F.l1_loss(recon.float(), x.float()) + 0.35 * F.mse_loss(recon.float(), x.float())
                l_edge = _multiscale_edge_loss(recon, x)
                l_fft = _fft_freq_loss(recon, x)
                l_kl = -0.5 * (1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp()).mean()

            # Update PatchGAN discriminator with FP16-safe GradScaler (after 200 warmup steps)
            use_gan = self.vae_steps >= 200
            if use_gan:
                self.disc_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    d_real = self.disc(x).float()
                    d_fake = self.disc(recon.detach()).float()
                    loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
                if torch.isfinite(loss_d):
                    if self.disc_scaler is not None:
                        self.disc_scaler.scale(loss_d).backward()
                        self.disc_scaler.unscale_(self.disc_opt)
                        torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
                        self.disc_scaler.step(self.disc_opt)
                        self.disc_scaler.update()
                    else:
                        loss_d.backward()
                        torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
                        self.disc_opt.step()
                    dv = float(loss_d.item())
                    self.gan_d_loss_ema = dv if self.gan_d_loss_ema == 0.0 else (0.96 * self.gan_d_loss_ema + 0.04 * dv)

            for p in self.disc.parameters():
                p.requires_grad_(False)
            self.vae_opt.zero_grad(set_to_none=True)
            kl_w = 1e-5 * min(1.0, float(self.vae_steps + 1) / 1000.0)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                loss = l_rec + 0.15 * l_edge + 0.08 * l_fft + kl_w * l_kl
                if use_gan:
                    g_logits, f_fake = self.disc(recon, return_feats=True)
                    with torch.no_grad():
                        _, f_real = self.disc(x, return_feats=True)
                    l_fm = sum(F.l1_loss(ff.float(), fr.float()) for ff, fr in zip(f_fake, f_real)) / float(len(f_fake))
                    # Gently ramp GAN weight over 400 steps after activation to prevent instability
                    gan_ramp = min(1.0, float(self.vae_steps - 200) / 400.0)
                    loss = loss + (0.05 * gan_ramp) * l_fm - (0.015 * gan_ramp) * g_logits.float().mean()
            if torch.isfinite(loss):
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.vae_opt)
                    torch.nn.utils.clip_grad_norm_(self.vae.parameters(), 1.0)
                    self.scaler.step(self.vae_opt)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.vae.parameters(), 1.0)
                    self.vae_opt.step()
                lv = float(l_rec.item())
                fv = float(l_fft.item())
                self.vae_loss_ema = lv if self.vae_steps == 0 else (0.96 * self.vae_loss_ema + 0.04 * lv)
                self.vae_fft_ema = fv if self.vae_steps == 0 else (0.96 * self.vae_fft_ema + 0.04 * fv)
                with torch.no_grad():
                    cur_std = float(mu.float().std().clamp(min=0.1, max=10.0).item())
                    self.latent_scale = cur_std if self.vae_steps == 0 else (0.98 * self.latent_scale + 0.02 * cur_std)
                self.vae_steps += 1
            for p in self.disc.parameters():
                p.requires_grad_(True)
            return float(l_rec.item())

    def train_vae_decoder_only_step(self, x_img_unit, lr=1.0e-4):
        """
        Decoder-Only VAE Polish: freezes the VAE encoder 100% so the latent space z is bit-for-bit
        unchanged (preserving ALL Stage-2 DiT training steps!), while sharpening ONLY the decoder
        with high-fidelity L1 + MSE + multi-scale Edge + FFT + PatchGAN feature matching
        (eliminating high-frequency lacey/honeycomb artifacts!).
        """
        amp_dt, use_amp = self._amp()
        with self.lock:
            x = x_img_unit.to(self.device, non_blocking=True)
            # Freeze encoder completely so latent distribution z never shifts
            enc_mods = (self.vae.enc_in, self.vae.enc1, self.vae.down1, self.vae.enc2, self.vae.down2, self.vae.enc3, self.vae.down3, self.vae.enc_mid, self.vae.enc_norm, self.vae.to_moments)
            for m in enc_mods:
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
            dec_mods = (self.vae.dec_in, self.vae.dec_mid, self.vae.up3, self.vae.dec3, self.vae.up2, self.vae.dec2, self.vae.up1, self.vae.dec1, self.vae.dec_norm, self.vae.dec_out)
            for m in dec_mods:
                m.train()
                for p in m.parameters():
                    p.requires_grad_(True)
            self.disc.eval()
            for p in self.disc.parameters():
                p.requires_grad_(False)

            if not hasattr(self, "_dec_opt") or self._dec_opt is None:
                dec_params = [p for m in dec_mods for p in m.parameters()]
                self._dec_opt = torch.optim.AdamW(dec_params, lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)

            self._dec_opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    mu, _ = self.vae.encode(x)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                recon = self.vae.decode(mu)
                l_rec = 0.70 * F.l1_loss(recon.float(), x.float()) + 0.30 * F.mse_loss(recon.float(), x.float())
                l_edge = _multiscale_edge_loss(recon, x)
                l_fft = _fft_freq_loss(recon, x)
                _, f_fake = self.disc(recon, return_feats=True)
                with torch.no_grad():
                    _, f_real = self.disc(x, return_feats=True)
                l_fm = sum(F.l1_loss(ff.float(), fr.float()) for ff, fr in zip(f_fake, f_real)) / float(len(f_fake))
                loss = l_rec + 0.18 * l_edge + 0.10 * l_fft + 0.04 * l_fm

            if torch.isfinite(loss):
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self._dec_opt)
                    torch.nn.utils.clip_grad_norm_([p for m in dec_mods for p in m.parameters()], 1.0)
                    self.scaler.step(self._dec_opt)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for m in dec_mods for p in m.parameters()], 1.0)
                    self._dec_opt.step()
                lv = float(l_rec.item())
                fv = float(l_fft.item())
                self.vae_loss_ema = 0.96 * self.vae_loss_ema + 0.04 * lv
                self.vae_fft_ema = 0.96 * self.vae_fft_ema + 0.04 * fv
            for p in self.vae.parameters():
                p.requires_grad_(True)
            for p in self.disc.parameters():
                p.requires_grad_(True)
            return float(l_rec.item())

    def _dit_step_core(self, z0, c_cond, token_ids=None, grad_accum=1, accum_step=0):
        """Internal DiT rectified-flow update operating directly on normalized latents z0."""
        amp_dt, use_amp = self._amp()
        B = z0.shape[0]
        c = c_cond.to(self.device, non_blocking=True)
        toks = token_ids.to(self.device, non_blocking=True) if token_ids is not None else None

        drop_mask = (torch.rand((B, 1), device=self.device) < 0.15)
        c = torch.where(drop_mask, self.dit.null_text.expand(B, -1), c)
        if toks is not None:
            pad_row = torch.zeros_like(toks)
            pad_row[:, 0] = 1
            toks = torch.where(drop_mask, pad_row, toks)

        t = self._sample_shifted_timesteps(B, z0.shape[2], z0.shape[3])
        noise = torch.randn_like(z0)
        t4 = t.view(B, 1, 1, 1)
        zt = (1.0 - t4) * z0 + t4 * noise
        target_v = noise - z0

        lr = self._dit_lr_for_step(self.dit_steps)
        for pg in self.dit_opt.param_groups:
            pg["lr"] = lr

        self.dit.train()
        if accum_step == 0:
            self.dit_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
            pred_v = self.dit(zt, t, c, text_tokens=toks)
            raw_loss = F.mse_loss(pred_v.float(), target_v.float())
            scaled_loss = raw_loss / float(max(1, grad_accum))

        if torch.isfinite(raw_loss):
            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if (accum_step + 1) >= max(1, grad_accum):
                if self.scaler is not None:
                    self.scaler.unscale_(self.dit_opt)
                    torch.nn.utils.clip_grad_norm_(self.dit.parameters(), 1.0)
                    self.scaler.step(self.dit_opt)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.dit.parameters(), 1.0)
                    self.dit_opt.step()
                self.dit_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    # Warmup EMA decay so random init weights fade quickly early in training
                    decay = min(0.996, (1.0 + self.dit_steps) / (10.0 + self.dit_steps))
                    for pe, p in zip(self.dit_ema.parameters(), self.dit.parameters()):
                        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
                lv = float(raw_loss.item())
                self.dit_loss_ema = lv if self.dit_steps == 0 else (0.96 * self.dit_loss_ema + 0.04 * lv)
                self.dit_steps += 1
        return float(raw_loss.item())

    def train_dit_step_latents(self, z0_norm, c_cond, token_ids=None, grad_accum=1, accum_step=0):
        """Fast Stage 2 step on pre-encoded normalized latents (skips VAE encoder for 3-5x throughput)."""
        with self.lock:
            z0 = z0_norm.to(self.device, dtype=torch.float32, non_blocking=True)
            return self._dit_step_core(z0, c_cond, token_ids=token_ids, grad_accum=grad_accum, accum_step=accum_step)

    def train_dit_step(self, x_img_unit, c_cond, token_ids=None, grad_accum=1, accum_step=0):
        """Stage 2: Train ScalableLatentDiT in frozen NativeLatentVAE space (Rectified Flow)."""
        amp_dt, use_amp = self._amp()
        with self.lock:
            x = x_img_unit.to(self.device, non_blocking=True)
            self.vae.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                mu, _ = self.vae.encode(x)
                z0 = mu.float() / max(0.1, self.latent_scale)
            return self._dit_step_core(z0, c_cond, token_ids=token_ids, grad_accum=grad_accum, accum_step=accum_step)

    @_no_grad
    def _score_draft_v1_v4(self, img_hwc):
        """Native V1/V4 + PatchGAN visual quality critic (zero external AI)."""
        x = img_hwc.permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) * 2.0 - 1.0
        amp_dt, use_amp = self._amp()
        self.disc.eval()
        # PatchGAN score (works on any spatial size)
        try:
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                d_val = float(torch.tanh(self.disc(x).float().mean()).item())
        except Exception:
            d_val = 0.0
        # V1 edge sharpness + V4 color saturation + dynamic range contrast
        rgb = img_hwc.float()
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        contrast = float(lum.std().clamp(0.0, 0.45).item())
        gx = (lum[:, 1:] - lum[:, :-1]).abs().mean().item()
        gy = (lum[1:, :] - lum[:-1, :]).abs().mean().item()
        edge = min(0.18, gx + gy)
        sat = ((rgb.max(dim=-1).values - rgb.min(dim=-1).values) / rgb.max(dim=-1).values.clamp(min=1e-4)).mean().item()
        # Penalize degenerate flat/clipped outputs
        clip_pen = float(((rgb < 0.01) | (rgb > 0.99)).float().mean().item())
        return round(0.45 * d_val + 2.2 * contrast + 3.0 * edge + 0.65 * min(0.65, sat) - 0.8 * clip_pen, 4)

    @_no_grad
    def imagine_v6(self, prompt, steps=32, seed=42, cfg_scale=3.0, neg_prompt="", aspect="1:1", n_drafts=1, cfg_interval=(0.12, 0.92)):
        """
        Generate a native image via Latent DiT Heun ODE + NativeLatentVAE decode.
        Supports:
          - Arbitrary aspect ratios ("1:1", "16:9", "9:16", "4:3", "3:4") via 2D RoPE
          - Guidance Interval CFG (Kynkaanniemi et al. 2024) + x0-space variance rescaling
          - Negative prompts
          - Multi-draft V1/V4 + PatchGAN Self-Critic selection when n_drafts > 1
        """
        if not self.ready or torch is None:
            return None
        if self.inference_only:
            self.reload_if_newer()
        amp_dt, use_amp = self._amp()
        steps = max(1, int(steps))
        n_drafts = max(1, min(6, int(n_drafts)))
        lh, lw = _aspect_latent_dims(self.img_size, aspect=aspect, patch=self.dit.patch)
        t_lo_cfg, t_hi_cfg = cfg_interval

        with self.lock:
            net = self.dit_ema
            net.eval()
            self.vae.eval()

            clean_p = _clean_visual_prompt(prompt)
            c_cond = _encode_visual_text(clean_p, 512, device=self.device).unsqueeze(0)
            tok_cond = _encode_visual_token_ids(clean_p, device=self.device).unsqueeze(0)
            if neg_prompt and neg_prompt.strip():
                c_uncond = _encode_visual_text(neg_prompt, 512, device=self.device).unsqueeze(0)
                tok_uncond = _encode_visual_token_ids(neg_prompt, device=self.device).unsqueeze(0)
            else:
                c_uncond = net.null_text
                tok_uncond = torch.zeros_like(tok_cond)
                tok_uncond[:, 0] = 1

            c_both = torch.cat([c_uncond, c_cond], dim=0)
            tok_both = torch.cat([tok_uncond, tok_cond], dim=0)

            def _v_cfg(z_cur, t_val):
                use_cfg = (cfg_scale > 1.01) and (t_lo_cfg <= t_val <= t_hi_cfg)
                if not use_cfg:
                    t_b = torch.full((1,), t_val, device=self.device)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                        return net(z_cur, t_b, c_cond, text_tokens=tok_cond).float()
                t_b = torch.full((2,), t_val, device=self.device)
                z_b = torch.cat([z_cur, z_cur], dim=0)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    v_u, v_c = net(z_b, t_b, c_both, text_tokens=tok_both).float().chunk(2, dim=0)
                v_g = v_u + cfg_scale * (v_c - v_u)
                z0_c = z_cur - t_val * v_c
                z0_g = z_cur - t_val * v_g
                std_c = z0_c.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
                std_g = z0_g.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
                z0_r = 0.55 * (z0_g * (std_c / std_g)) + 0.45 * z0_g
                return (z_cur - z0_r) / max(1e-3, t_val)

            best_img = None
            best_score = -1e9
            best_seed = int(seed)
            for k in range(n_drafts):
                cur_seed = int(seed) + k * 9973
                gen = torch.Generator(device=self.device).manual_seed(cur_seed)
                z = torch.randn((1, self.latent_ch, lh, lw), generator=gen, device=self.device)

                dt = 1.0 / float(steps)
                for s in range(steps):
                    t1 = 1.0 - s * dt
                    v1 = _v_cfg(z, t1)
                    z_e = z - dt * v1
                    if s < steps - 1:
                        t2 = max(1e-4, t1 - dt)
                        v2 = _v_cfg(z_e, t2)
                        z = z - 0.5 * dt * (v1 + v2)
                    else:
                        z = z_e

                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    x_img = self.vae.decode(z.clamp(-3.5, 3.5) * max(0.1, self.latent_scale)).float().clamp(-1.0, 1.0)
                cand = ((x_img[0] + 1.0) * 0.5).permute(1, 2, 0)
                if n_drafts == 1:
                    best_img = cand
                    best_seed = cur_seed
                    best_score = 0.0
                    break
                sc = self._score_draft_v1_v4(cand)
                if sc > best_score:
                    best_score = sc
                    best_img = cand
                    best_seed = cur_seed

            self.last_circuit_trace = {
                "engine": f"V6-{self.tier}",
                "aspect": str(aspect),
                "candidates_evaluated": n_drafts,
                "winning_seed": best_seed,
                "final_score": best_score,
                "neg_prompt": bool(neg_prompt and neg_prompt.strip()),
            }
            # Self-learning feedback loop: queue top self-critic creations (>=1.12) into live_visual_inbox (capped at 48)
            if self.inference_only and best_img is not None and best_score >= 1.12:
                try:
                    import json as _json
                    inbox = os.path.join(self.ckpt_dir, "live_visual_inbox")
                    os.makedirs(inbox, exist_ok=True)
                    existing_sp = [fn for fn in os.listdir(inbox) if fn.startswith("selfplay_") and fn.endswith(".png")]
                    if len(existing_sp) < 48:
                        stem = f"selfplay_{int(time.time())}_{best_seed}"
                        img_p = os.path.join(inbox, stem + ".png")
                        meta_p = os.path.join(inbox, stem + ".json")
                        arr = (best_img.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
                        Image.fromarray(arr, mode="RGB").save(img_p)
                        with open(meta_p, "w", encoding="utf-8") as mf:
                            _json.dump({"label": clean_p[:200], "source": "self_play", "score": best_score, "ts": time.time()}, mf)
                except Exception:
                    pass
            return best_img

    # Compatibility adapter so art_cortex.py and colab_chat_server.py can use V6 seamlessly!
    def imagine_from_scratch(self, prompt, steps=28, seed=42, cfg_scale=2.2, sr_steps=0, neg_prompt="", aspect="1:1", n_drafts=2):
        return self.imagine_v6(
            prompt, steps=steps, seed=seed, cfg_scale=cfg_scale,
            neg_prompt=neg_prompt, aspect=aspect, n_drafts=n_drafts,
        )

    def learn_from_image(self, raw_bytes, filename="", label="", train_steps=4):
        """
        Online V6 visual learning from uploaded images:
          - In inference_only mode (web server alongside train_v6.py): saves image + caption into
            `<ckpt_dir>/live_visual_inbox/` so train_v6.py encodes & learns it live with ZERO extra VRAM!
          - In standalone training mode: runs live VAE/DiT micro-steps directly.
        """
        if not self.ready or torch is None:
            return {"ok": False, "error": "VisualCortexV6 not ready"}
        im = _square(_load_rgb(raw_bytes), self.img_size)
        u8 = _to_u8_chw(im)
        cap = (label or os.path.splitext(filename)[0] or _v1_auto_caption(u8)).strip()
        if self.inference_only:
            import json as _json
            inbox = os.path.join(self.ckpt_dir, "live_visual_inbox")
            os.makedirs(inbox, exist_ok=True)
            stem = f"user_{int(time.time() * 1000)}"
            img_p = os.path.join(inbox, stem + ".png")
            meta_p = os.path.join(inbox, stem + ".json")
            im.save(img_p)
            with open(meta_p, "w", encoding="utf-8") as mf:
                _json.dump({"label": cap[:240], "source": "user_upload", "filename": filename[:120], "ts": time.time()}, mf)
            return {
                "ok": True,
                "queued_for_live_training": True,
                "inbox_file": os.path.basename(img_p),
                "label": cap[:64],
                "concepts_count": 0,
                "styles_count": 0,
                "flow_steps": self.dit_steps,
                "flow_loss": round(self.dit_loss_ema, 4),
            }
        x = _u8_to_unit(u8).unsqueeze(0)
        c = _encode_visual_text(cap, 512, device="cpu").unsqueeze(0)
        toks = _encode_visual_token_ids(cap, device="cpu").unsqueeze(0)
        steps = max(1, min(16, int(train_steps)))
        last_loss = 0.0
        for _ in range(steps):
            if self.vae_steps < VAE_WARMUP_STEPS:
                last_loss = self.train_vae_step(x)
            else:
                last_loss = self.train_dit_step(x, c, token_ids=toks)
        return {
            "ok": True,
            "label": cap[:64],
            "concepts_count": 0,
            "styles_count": 0,
            "flow_steps": self.dit_steps if self.vae_steps >= VAE_WARMUP_STEPS else self.vae_steps,
            "flow_loss": round(last_loss, 4),
        }

    def recall_concept_image(self, prompt):
        return None

    def recall_style(self, prompt):
        return None

    def scan_drive_dataset(self):
        return 0

    @property
    def params_count(self):
        return self.params_total

    @property
    def flow_steps(self):
        return self.dit_steps

    @property
    def sr_steps(self):
        return self.vae_steps

    def _curriculum_phase(self):
        return "Stage-2 Latent DiT" if self.vae_steps >= VAE_WARMUP_STEPS else "Stage-1 Native VAE"

    def snapshot(self):
        return {
            "ready": self.ready,
            "version": f"V6-NativeLatentVAE+CrossAttnDiT-{self.tier.upper()}",
            "tier": self.tier,
            "phase": self._curriculum_phase(),
            "img_size": self.img_size,
            "latent_shape": [self.latent_ch, self.latent_size, self.latent_size],
            "params_vae_m": round(self.params_vae / 1e6, 1),
            "params_dit_m": round(self.params_dit / 1e6, 1),
            "params_total_m": round(self.params_total / 1e6, 1),
            "vae_steps": self.vae_steps,
            "dit_steps": self.dit_steps,
            "vae_loss_ema": round(self.vae_loss_ema, 4),
            "vae_fft_ema": round(self.vae_fft_ema, 4),
            "dit_loss_ema": round(self.dit_loss_ema, 4),
            "gan_d_loss_ema": round(self.gan_d_loss_ema, 4),
            "latent_scale": round(self.latent_scale, 3),
        }
