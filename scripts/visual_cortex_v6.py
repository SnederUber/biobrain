#!/usr/bin/env python3
"""
visual_cortex_v6.py — BioBrain VisualFlowCortex V6 (100% Native From-Scratch Latent VAE + Scalable DiT).

Zero external AI, zero pretrained weights. Every parameter is trained from scratch:
  - NativeLatentVAE (~30M params): 8x spatial compression (256x256x3 -> 32x32x8, or 512x512x3 -> 64x64x8)
    with ResBlocks, mid-attention, L1+MSE+Sobel+KL + Spectral-Normalized PatchGAN perceptual sharpness.
  - ScalableLatentDiT (Rectified Flow Diffusion Transformer):
      * 2D RoPE + QK-Norm + SwiGLU + AdaLN-Zero + Gradient Checkpointing + EMA
      * Configurable size tiers:
          - "150m": 16L x  768d x 12H (~145M DiT + ~30M VAE)
          - "300m": 20L x 1024d x 16H (~310M DiT + ~30M VAE)  [DEFAULT for 16-24GB GPU]
          - "500m": 24L x 1280d x 20H (~520M DiT + ~30M VAE)  [for 40-80GB A100]
          - "1b"  : 28L x 1536d x 24H (~1.02B DiT + ~30M VAE) [for TRC v4-8/v5e-8 TPU pods]
  - 2-Stage Automatic Curriculum:
      Stage 1 (vae_steps < VAE_WARMUP_STEPS): Train NativeLatentVAE + PatchGAN on 14k modern HQ images
      Stage 2 (vae_steps >= VAE_WARMUP_STEPS): Freeze VAE, train ScalableLatentDiT in 8-ch latent space!
"""

import copy
import math
import os
import queue
import random
import threading
import time

import numpy as np
from PIL import Image

import ckpt_io
from visual_cortex import (
    PatchGANDiscriminator256,
    _encode_visual_text,
    _gn_groups,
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

VAE_WARMUP_STEPS = 3000
TIME_SCALE = 1000.0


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


    def _build_2d_rope(gh, gw, head_dim, device, dtype):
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
        return cos, sin


    def _apply_rope(t, cos, sin):
        t1, t2 = t[..., ::2], t[..., 1::2]
        out1 = t1 * cos - t2 * sin
        out2 = t1 * sin + t2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)


    class DiTBlock(nn.Module):
        """Modern DiT Block: AdaLN-Zero + QK-Norm + 2D RoPE + SwiGLU FFN."""
        def __init__(self, hidden, heads, mlp_ratio=2.667):
            super().__init__()
            self.hidden = hidden
            self.heads = heads
            self.head_dim = hidden // heads
            self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
            self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.proj = nn.Linear(hidden, hidden, bias=False)

            self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
            mlp_h = int((hidden * mlp_ratio) // 64 * 64)
            self.w12 = nn.Linear(hidden, mlp_h * 2, bias=False)
            self.w3 = nn.Linear(mlp_h, hidden, bias=False)

            self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden))
            nn.init.zeros_(self.adaLN[-1].weight)
            nn.init.zeros_(self.adaLN[-1].bias)

        def forward(self, x, cond, rope_cos, rope_sin):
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

            h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
            a, b = self.w12(h2).chunk(2, dim=-1)
            x = x + g2.unsqueeze(1) * self.w3(F.silu(a) * b)
            return x


    class ScalableLatentDiT(nn.Module):
        """
        100% Native From-Scratch Rectified-Flow Latent Diffusion Transformer (V6).
        Supports tiers: "150m", "300m" (default), "500m", "1b".
        """
        def __init__(self, tier="300m", latent_ch=8, cond_dim=512, time_scale=TIME_SCALE, use_checkpoint=False):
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
            self.null_text = nn.Parameter(torch.zeros(1, cond_dim))

            self.blocks = nn.ModuleList([DiTBlock(self.hidden, self.heads) for _ in range(self.depth)])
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

        def forward(self, z, t, text_cond):
            B, C, H, W = z.shape
            gh, gw = H // self.patch, W // self.patch
            x = self.patch_embed(z).flatten(2).transpose(1, 2)  # (B, gh*gw, hidden)
            cond = self.time_mlp(self._time_embed(t).to(x.dtype)) + self.text_mlp(text_cond.to(x.dtype))
            rope_cos, rope_sin = _build_2d_rope(gh, gw, self.hidden // self.heads, x.device, x.dtype)

            for blk in self.blocks:
                if self.use_checkpoint and self.training and grad_checkpoint is not None:
                    x = grad_checkpoint(blk, x, cond, rope_cos, rope_sin, use_reentrant=False)
                else:
                    x = blk(x, cond, rope_cos, rope_sin)

            sh, sc = self.final_adaLN(cond).chunk(2, dim=-1)
            x = self.final_norm(x) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)
            x = self.unpatch(x)  # (B, gh*gw, p*p*C)
            p = self.patch
            x = x.view(B, gh, gw, p, p, C).permute(0, 5, 1, 3, 2, 4).contiguous()
            return x.view(B, C, H, W)


class VisualCortexV6:
    """
    BioBrain VisualFlowCortex V6 Manager (Native Latent VAE + Scalable 150M/300M/500M/1B DiT).
    Standalone trainer & inference engine with safe ckpt_io persistence and 2-stage curriculum.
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
        self.error_count = 0

    def _amp(self):
        if self.device.type != "cuda":
            return torch.float32, False
        return (torch.bfloat16 if self.use_bf16 else torch.float16), True

    def start(self, device_override=None):
        if torch is None:
            return False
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
        self.use_bf16 = bool(self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        use_ckpt = bool(self.device.type == "cuda" and V6_TIERS[self.tier]["hidden"] >= 1024)

        self.vae = NativeLatentVAE(base_ch=96, latent_ch=self.latent_ch).to(self.device)
        self.disc = PatchGANDiscriminator256(base_ch=48).to(self.device)
        self.dit = ScalableLatentDiT(
            tier=self.tier, latent_ch=self.latent_ch, cond_dim=512, time_scale=TIME_SCALE, use_checkpoint=use_ckpt
        ).to(self.device)
        self.dit_ema = copy.deepcopy(self.dit).eval()
        for p in self.dit_ema.parameters():
            p.requires_grad_(False)

        self.vae_opt = torch.optim.AdamW(self.vae.parameters(), lr=1.5e-4, betas=(0.9, 0.99), weight_decay=1e-4)
        self.disc_opt = torch.optim.AdamW(self.disc.parameters(), lr=2e-4, betas=(0.5, 0.99), weight_decay=1e-4)
        self.dit_opt = torch.optim.AdamW(self.dit.parameters(), lr=1.5e-4, betas=(0.9, 0.99), weight_decay=1e-4)
        self.scaler = torch.amp.GradScaler("cuda") if (self.device.type == "cuda" and not self.use_bf16) else None

        self.params_vae = sum(p.numel() for p in self.vae.parameters())
        self.params_dit = sum(p.numel() for p in self.dit.parameters())
        self.params_total = self.params_vae + self.params_dit + sum(p.numel() for p in self.disc.parameters())

        data = ckpt_io.load(self.ckpt_path)
        if data is not None and data.get("tier") == self.tier:
            try:
                self.vae.load_state_dict(data["vae"], strict=True)
                self.dit.load_state_dict(data["dit"], strict=True)
                self.dit_ema.load_state_dict(data.get("dit_ema", data["dit"]), strict=True)
                if "disc" in data:
                    self.disc.load_state_dict(data["disc"], strict=True)
                self.vae_steps = int(data.get("vae_steps", 0))
                self.dit_steps = int(data.get("dit_steps", 0))
                self.vae_loss_ema = float(data.get("vae_loss_ema", 0.0))
                self.dit_loss_ema = float(data.get("dit_loss_ema", 0.0))
                self.latent_scale = float(data.get("latent_scale", 1.0))
                print(
                    f"Restored VisualFlowCortex V6-{self.tier} ({self.params_total/1e6:.1f}M params, "
                    f"vae={self.vae_steps}, dit={self.dit_steps})",
                    flush=True,
                )
            except Exception as e:
                ckpt_io.preserve(self.ckpt_path, f"v6 mismatch: {e}")

        self.ready = True
        return True

    def save_checkpoint(self):
        if not self.ready or torch is None:
            return False
        with self.lock:
            payload = {
                "tier": self.tier,
                "img_size": self.img_size,
                "vae_steps": self.vae_steps,
                "dit_steps": self.dit_steps,
                "vae_loss_ema": self.vae_loss_ema,
                "dit_loss_ema": self.dit_loss_ema,
                "latent_scale": self.latent_scale,
                "vae": {k: v.detach().cpu() for k, v in self.vae.state_dict().items()},
                "dit": {k: v.detach().cpu() for k, v in self.dit.state_dict().items()},
                "dit_ema": {k: v.detach().cpu() for k, v in self.dit_ema.state_dict().items()},
                "disc": {k: v.detach().cpu() for k, v in self.disc.state_dict().items()},
            }
            tmp = f"{self.ckpt_path}.{os.getpid()}.tmp"
            torch.save(payload, tmp)
            os.replace(tmp, self.ckpt_path)
        return True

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
                rgx, rgy = _sobel_edges(recon.float())
                xgx, xgy = _sobel_edges(x.float())
                l_edge = 0.5 * (F.l1_loss(rgx, xgx) + F.l1_loss(rgy, xgy))
                l_kl = -0.5 * (1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp()).mean()

            # Update PatchGAN discriminator (after 200 warmup steps)
            use_gan = self.vae_steps >= 200
            if use_gan:
                self.disc_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    d_real = self.disc(x).float()
                    d_fake = self.disc(recon.detach()).float()
                    loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
                if torch.isfinite(loss_d):
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
                    self.disc_opt.step()
                    dv = float(loss_d.item())
                    self.gan_d_loss_ema = dv if self.gan_d_loss_ema == 0.0 else (0.96 * self.gan_d_loss_ema + 0.04 * dv)

            for p in self.disc.parameters():
                p.requires_grad_(False)
            self.vae_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                loss = l_rec + 0.15 * l_edge + 1e-5 * l_kl
                if use_gan:
                    g_logits, f_fake = self.disc(recon, return_feats=True)
                    with torch.no_grad():
                        _, f_real = self.disc(x, return_feats=True)
                    l_fm = sum(F.l1_loss(ff.float(), fr.float()) for ff, fr in zip(f_fake, f_real)) / float(len(f_fake))
                    loss = loss + 0.05 * l_fm - 0.015 * g_logits.float().mean()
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
                self.vae_loss_ema = lv if self.vae_steps == 0 else (0.96 * self.vae_loss_ema + 0.04 * lv)
                # Track running latent std for clean unit-variance DiT normalization
                with torch.no_grad():
                    cur_std = float(mu.float().std().clamp(min=0.1, max=10.0).item())
                    self.latent_scale = cur_std if self.vae_steps == 0 else (0.98 * self.latent_scale + 0.02 * cur_std)
                self.vae_steps += 1
            for p in self.disc.parameters():
                p.requires_grad_(True)
            return float(l_rec.item())

    def train_dit_step(self, x_img_unit, c_cond):
        """Stage 2: Train ScalableLatentDiT in frozen NativeLatentVAE space (Rectified Flow)."""
        amp_dt, use_amp = self._amp()
        with self.lock:
            x = x_img_unit.to(self.device, non_blocking=True)
            c = c_cond.to(self.device, non_blocking=True)
            B = x.shape[0]
            self.vae.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                mu, _ = self.vae.encode(x)
                z0 = mu.float() / max(0.1, self.latent_scale)

            drop_mask = (torch.rand((B, 1), device=self.device) < 0.15)
            c = torch.where(drop_mask, self.dit.null_text.expand(B, -1), c)

            t = torch.sigmoid(torch.randn((B,), device=self.device))
            noise = torch.randn_like(z0)
            t4 = t.view(B, 1, 1, 1)
            zt = (1.0 - t4) * z0 + t4 * noise
            target_v = noise - z0

            # Warmup LR over 500 steps
            if self.dit_steps < 500:
                lr = 1e-5 + (1.5e-4 - 1e-5) * (self.dit_steps / 500.0)
                for pg in self.dit_opt.param_groups:
                    pg["lr"] = lr

            self.dit.train()
            self.dit_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                pred_v = self.dit(zt, t, c)
                loss = F.mse_loss(pred_v.float(), target_v.float())
            if torch.isfinite(loss):
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.dit_opt)
                    torch.nn.utils.clip_grad_norm_(self.dit.parameters(), 1.0)
                    self.scaler.step(self.dit_opt)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.dit.parameters(), 1.0)
                    self.dit_opt.step()
                with torch.no_grad():
                    decay = 0.995
                    for pe, p in zip(self.dit_ema.parameters(), self.dit.parameters()):
                        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
                lv = float(loss.item())
                self.dit_loss_ema = lv if self.dit_steps == 0 else (0.96 * self.dit_loss_ema + 0.04 * lv)
                self.dit_steps += 1
            return float(loss.item())

    @_no_grad
    def imagine_v6(self, prompt, steps=32, seed=42, cfg_scale=3.0):
        """Generate a native 256x256 (or 512x512) image via Latent DiT Heun ODE + NativeLatentVAE decode."""
        if not self.ready or torch is None:
            return None
        amp_dt, use_amp = self._amp()
        steps = max(1, int(steps))
        with self.lock:
            net = self.dit_ema
            net.eval()
            self.vae.eval()
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            z = torch.randn((1, self.latent_ch, self.latent_size, self.latent_size), generator=gen, device=self.device)
            c_cond = _encode_visual_text(prompt, 512, device=self.device).unsqueeze(0)
            c_both = torch.cat([net.null_text, c_cond], dim=0)

            def _v_cfg(z_cur, t_val):
                t_b = torch.full((2,), t_val, device=self.device)
                z_b = torch.cat([z_cur, z_cur], dim=0)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    v_u, v_c = net(z_b, t_b, c_both).float().chunk(2, dim=0)
                v_g = v_u + cfg_scale * (v_c - v_u)
                z0_c = z_cur - t_val * v_c
                z0_g = z_cur - t_val * v_g
                std_c = z0_c.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
                std_g = z0_g.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
                z0_r = 0.55 * (z0_g * (std_c / std_g)) + 0.45 * z0_g
                return (z_cur - z0_r) / max(1e-3, t_val)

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
                x_img = self.vae.decode(z * max(0.1, self.latent_scale)).float().clamp(-1.0, 1.0)
            return ((x_img[0] + 1.0) * 0.5).permute(1, 2, 0)

    def snapshot(self):
        return {
            "ready": self.ready,
            "version": f"V6-NativeLatentVAE+DiT-{self.tier.upper()}",
            "tier": self.tier,
            "img_size": self.img_size,
            "latent_shape": [self.latent_ch, self.latent_size, self.latent_size],
            "params_vae_m": round(self.params_vae / 1e6, 1),
            "params_dit_m": round(self.params_dit / 1e6, 1),
            "params_total_m": round(self.params_total / 1e6, 1),
            "vae_steps": self.vae_steps,
            "dit_steps": self.dit_steps,
            "vae_loss_ema": round(self.vae_loss_ema, 4),
            "dit_loss_ema": round(self.dit_loss_ema, 4),
            "gan_d_loss_ema": round(self.gan_d_loss_ema, 4),
            "latent_scale": round(self.latent_scale, 3),
        }
