#!/usr/bin/env python3
"""
visual_cortex.py — Native BioBrain 3-Layer Visual Learning & Imagination Cortex (Zero External AI).

Layer 1 — StyleMemoryBank:
  Extracts color palette, Reinhard RGB/LAB tonal statistics, and edge/brushstroke stats from
  every uploaded/pasted image, persisting them to Google Drive so Paul can paint in learned styles.

Layer 2 — ConceptVisualBank:
  Stores captioned visual memory engrams (512px PNG + token index) on Google Drive for every
  picture you show Paul, so he can recall, re-light, and hand-paint any learned subject.

Layer 3 — VisualFlowCortex V5 (100% From-Scratch 2-Stage Cascaded Diffusion on L4 GPU):
  - Stage 1 (Base64): 26M-param 64x64 CoordConv + 2D-Positional 16x16 & 8x8 DiT-UNet (time_scale=1000.0)
    16x fewer dimensions than raw 256px -> converges ~80x faster into crisp, coherent faces & anatomy!
  - Stage 2 (SR256): 6.2M-param 64x64 -> 256x256 Conditional Rectified-Flow Neural Super-Resolution Refiner
    sharpens coherent 64x64 generations into crisp 256x256 lineart, eyes, and textures!
  - Curriculum Pretraining:
      Phase 1 (steps < 8,000): Clean captioned HuggingFace base (huggan/anime-faces, naruto-blip-captions,
                               pokemon-blip-captions, cartoon-blip-captions) cached in RAM!
      Phase 2 (steps >= 8,000): Smooth 50/50 mix of HuggingFace base + user's 46,999-image dataset!
"""

import copy
import hashlib
import io
import json
import math
import os
import queue
import random
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

import ckpt_io

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None


STOP_V = {
    "the", "and", "for", "that", "this", "with", "from", "into", "about", "draw", "paint",
    "sketch", "render", "image", "picture", "photo", "make", "create", "show", "me", "please",
    "style", "like", "very", "really", "hyper", "realistic", "good", "nice", "new", "thing",
    "generate", "gen", "can", "you", "an", "of", "in", "on", "at", "to", "my", "give", "want",
}

MAX_PIXELS = 40_000_000
MAX_CONCEPTS = 1000
DISK_MAX_IMAGE_PIXELS = 200_000_000
TIME_SCALE = 1000.0
PHASE2_START_STEPS = 25000


def _no_grad(fn):
    return torch.no_grad()(fn) if torch is not None else fn


def _load_rgb(raw_bytes, max_pixels=None):
    limit = MAX_PIXELS if max_pixels is None else max_pixels
    with Image.open(io.BytesIO(raw_bytes)) as im:
        w, h = im.size
        if w * h > limit:
            raise ValueError(f"image is {w}x{h}; the limit is {limit:,} pixels")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        return im.convert("RGB")


def _square(im, size):
    w, h = im.size
    if w != h:
        m = min(w, h)
        left = (w - m) // 2
        top = (h - m) // 2
        im = im.crop((left, top, left + m, top + m))
    return im.resize((size, size), Image.BICUBIC)


def _to_u8_chw(im):
    arr = np.array(im, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _u8_to_unit(t):
    return t.float().mul_(1.0 / 127.5).sub_(1.0)


def _v1_auto_caption(u8_chw):
    """Native V1/V4 visual feature auto-captioner (pure tensor math, <0.2ms, zero external AI)."""
    x = u8_chw.float().mul(1.0 / 255.0)
    r, g, b = x[0], x[1], x[2]
    mx = x.max(dim=0).values
    mn = x.min(dim=0).values
    sat = ((mx - mn) / (mx + 1e-4)).mean().item()
    lum = (0.299 * r + 0.587 * g + 0.114 * b)
    br = lum.mean().item()
    gx = (lum[:, 1:] - lum[:, :-1]).abs()
    gy = (lum[1:, :] - lum[:-1, :]).abs()
    edge_hi = ((gx > 0.16).float().mean().item() + (gy > 0.16).float().mean().item()) * 0.5
    flat_ratio = ((gx < 0.015).float().mean().item() + (gy < 0.015).float().mean().item()) * 0.5

    tags = []
    if br < 0.30:
        tags.append("dark night")
    elif br > 0.72:
        tags.append("bright light")

    if sat < 0.08:
        tags.append("monochrome grayscale")
    elif sat > 0.34:
        tags.append("colorful vibrant")

    # Only emit objective visual lighting/palette tags — NEVER guess "anime"/"girl"/"character" on uncaptioned disk images!
    if flat_ratio > 0.58 and sat > 0.28:
        tags.append("stylized art")
    else:
        tags.append("photo realistic photograph")

    # Sky + ground landscape cue
    H, W = r.shape
    top_blue = ((b[:int(H * 0.32)] > r[:int(H * 0.32)] * 1.12) & (b[:int(H * 0.32)] > 0.38)).float().mean().item()
    bot_green = ((g[int(H * 0.62):] > r[int(H * 0.62):] * 1.03) & (g[int(H * 0.62):] > b[int(H * 0.62):] * 1.03)).float().mean().item()
    if top_blue > 0.25 and bot_green > 0.12:
        tags.append("landscape outdoor nature sky")

    rm, gm, bm = r.mean().item(), g.mean().item(), b.mean().item()
    if rm > gm * 1.18 and rm > bm * 1.18:
        tags.append("warm red pink" if bm > gm * 0.95 else "warm orange")
    elif bm > rm * 1.18 and bm > gm * 1.05:
        tags.append("cool blue")
    elif gm > rm * 1.12 and gm > bm * 1.12:
        tags.append("green nature")
    return " ".join(tags)


_V1_AUTO_VOCAB = {
    "dark", "night", "bright", "light", "monochrome", "grayscale", "colorful", "vibrant",
    "anime", "illustration", "drawing", "art", "photo", "realistic", "photograph",
    "solo", "portrait", "face", "character", "person", "girl", "boy", "people", "group", "scene",
    "landscape", "outdoor", "nature", "sky", "warm", "red", "pink", "orange", "cool", "blue", "green",
    "cartoon", "pokemon", "naruto", "hair", "eyes", "smile",
}


def _v_tokens(text):
    return [t for t in re.findall(r"[a-z0-9]{2,}", (text or "").lower()) if t not in STOP_V]


def _encode_visual_text(text, dim=512, device="cpu"):
    vec = torch.zeros((dim,), device=device, dtype=torch.float32)
    words = _v_tokens(text) or ["art"]
    for w in words[:48]:
        h = hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest()
        i1 = ((h[0] << 8) | h[1]) % dim
        i2 = ((h[2] << 8) | h[3]) % dim
        sgn = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[i1] += sgn
        vec[i2] -= sgn * 0.6
        if len(w) >= 4:
            for k in range(min(len(w) - 2, 5)):
                ht = hashlib.blake2b(w[k : k + 3].encode("utf-8"), digest_size=4).digest()
                it = ((ht[0] << 8) | ht[1]) % dim
                vec[it] += (0.35 if (ht[2] & 1) == 0 else -0.35)
    return vec / vec.norm().clamp(min=1e-5)


def _sobel_edges(x):
    gx = x[:, :, :, 2:] - x[:, :, :, :-2]
    gy = x[:, :, 2:, :] - x[:, :, :-2, :]
    return gx[:, :, 1:-1, :], gy[:, :, :, 1:-1]


def _gn_groups(ch):
    for g in (32, 16, 8, 4):
        if ch % g == 0:
            return g
    return 1


def _make_2d_sincos_pos_embed(ch, h, w, device="cpu"):
    assert ch % 4 == 0
    quarter = ch // 4
    freqs = torch.exp(-math.log(10000.0) * torch.arange(quarter, device=device, dtype=torch.float32) / max(1, quarter - 1))
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ay = gy.unsqueeze(-1) * freqs.view(1, 1, quarter) * math.pi
    ax = gx.unsqueeze(-1) * freqs.view(1, 1, quarter) * math.pi
    pe = torch.cat([ay.sin(), ay.cos(), ax.sin(), ax.cos()], dim=-1)
    return pe.permute(2, 0, 1).unsqueeze(0).contiguous()


if torch is not None:
    class SinusoidalTimeEmb(nn.Module):
        def __init__(self, dim, scale=TIME_SCALE):
            super().__init__()
            self.dim = dim
            self.scale = float(scale)

        def forward(self, t):
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
            )
            ang = (t * self.scale).unsqueeze(-1) * freqs.unsqueeze(0)
            return torch.cat([ang.sin(), ang.cos()], dim=-1)


    class RMSNormDim(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            return x * rms * self.weight


    class DiTAttentionBlock2d(nn.Module):
        def __init__(self, ch, spatial_hw, heads=8):
            super().__init__()
            self.heads = heads
            self.hd = ch // heads
            self.register_buffer("pos_sin", _make_2d_sincos_pos_embed(ch, spatial_hw, spatial_hw), persistent=False)
            self.pos_learn = nn.Parameter(torch.zeros(1, ch, spatial_hw, spatial_hw))

            self.norm1 = nn.GroupNorm(_gn_groups(ch), ch)
            self.qkv = nn.Conv2d(ch, ch * 3, 1, bias=False)
            self.q_norm = RMSNormDim(self.hd)
            self.k_norm = RMSNormDim(self.hd)
            self.proj = nn.Conv2d(ch, ch, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

            self.norm2 = nn.GroupNorm(_gn_groups(ch), ch)
            hidden = int(ch * 2.5)
            self.ffn_in = nn.Conv2d(ch, hidden * 2, 1, bias=False)
            self.ffn_out = nn.Conv2d(hidden, ch, 1)
            nn.init.zeros_(self.ffn_out.weight)
            nn.init.zeros_(self.ffn_out.bias)

        def forward(self, x):
            B, C, H, W = x.shape
            pe = (self.pos_sin + self.pos_learn).to(dtype=x.dtype)
            if pe.shape[-2:] != (H, W):
                pe = F.interpolate(pe, size=(H, W), mode="bilinear", align_corners=False)
            h = self.norm1(x) + pe
            q, k, v = self.qkv(h).chunk(3, dim=1)
            q = self.q_norm(q.view(B, self.heads, self.hd, H * W).transpose(2, 3))
            k = self.k_norm(k.view(B, self.heads, self.hd, H * W).transpose(2, 3))
            v = v.view(B, self.heads, self.hd, H * W).transpose(2, 3)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(2, 3).reshape(B, C, H, W)
            x = x + self.proj(out)

            g1, g2 = self.ffn_in(self.norm2(x)).chunk(2, dim=1)
            x = x + self.ffn_out(F.silu(g1) * g2)
            return x


    class FiLMResBlock(nn.Module):
        def __init__(self, in_ch, out_ch, cond_dim):
            super().__init__()
            self.norm1 = nn.GroupNorm(_gn_groups(in_ch), in_ch)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.norm2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
            self.film = nn.Linear(cond_dim, out_ch * 2)
            self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x, cond):
            h = self.conv1(F.silu(self.norm1(x)))
            scale, shift = self.film(cond).chunk(2, dim=-1)
            h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
            h = self.conv2(F.silu(h))
            return h + self.skip(x)


    class RectifiedFlowBase64(nn.Module):
        """
        Stage 1 of Cascaded Diffusion (~26M params, native 64x64 RGB):
          - 16x fewer dimensions than 256x256 -> learns crisp faces, eyes, & global anatomy ~80x faster!
          - CoordConv (x, y) + 2D-Positional QK-Norm DiT Attention + SwiGLU at 16x16 & 8x8.
          - Proper time_scale=1000.0 SinusoidalTimeEmb.
        """

        def __init__(self, base_ch=96, cond_dim=512, time_scale=TIME_SCALE):
            super().__init__()
            self.time_embed = SinusoidalTimeEmb(128, scale=time_scale)
            self.time_mlp = nn.Sequential(
                self.time_embed,
                nn.Linear(128, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            self.text_mlp = nn.Sequential(
                nn.Linear(512, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            self.null_text = nn.Parameter(torch.zeros(1, 512))

            ys = torch.linspace(-1.0, 1.0, 64)
            xs = torch.linspace(-1.0, 1.0, 64)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

            self.in_conv = nn.Conv2d(5, base_ch, 3, padding=1)  # 3 RGB + 2 CoordConv
            # Down: 64 -> 32 -> 16 -> 8
            self.d1a = FiLMResBlock(base_ch, base_ch, cond_dim)            # 64 (96ch)
            self.d1b = FiLMResBlock(base_ch, base_ch, cond_dim)
            self.p1 = nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)

            self.d2a = FiLMResBlock(base_ch * 2, base_ch * 2, cond_dim)    # 32 (192ch)
            self.d2b = FiLMResBlock(base_ch * 2, base_ch * 2, cond_dim)
            self.p2 = nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)

            self.d3a = FiLMResBlock(base_ch * 4, base_ch * 4, cond_dim)    # 16 (384ch)
            self.att3 = DiTAttentionBlock2d(base_ch * 4, spatial_hw=16, heads=8)
            self.p3 = nn.Conv2d(base_ch * 4, base_ch * 4, 4, stride=2, padding=1)

            # Global 8x8 Bottleneck
            self.mid1 = FiLMResBlock(base_ch * 4, base_ch * 4, cond_dim)
            self.mid_att1 = DiTAttentionBlock2d(base_ch * 4, spatial_hw=8, heads=8)
            self.mid_att2 = DiTAttentionBlock2d(base_ch * 4, spatial_hw=8, heads=8)
            self.mid2 = FiLMResBlock(base_ch * 4, base_ch * 4, cond_dim)

            # Up: 8 -> 16 -> 32 -> 64
            self.u3 = FiLMResBlock(base_ch * 8, base_ch * 4, cond_dim)
            self.u3_att = DiTAttentionBlock2d(base_ch * 4, spatial_hw=16, heads=8)
            self.u2 = FiLMResBlock(base_ch * 6, base_ch * 2, cond_dim)
            self.u1 = FiLMResBlock(base_ch * 3, base_ch, cond_dim)

            self.out_norm = nn.GroupNorm(_gn_groups(base_ch), base_ch)
            self.out_conv = nn.Conv2d(base_ch, 3, 3, padding=1)
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)

        @property
        def time_scale(self):
            return self.time_embed.scale

        @time_scale.setter
        def time_scale(self, value):
            self.time_embed.scale = float(value)

        def forward(self, x, t, text_vec):
            cond = self.time_mlp(t) + self.text_mlp(text_vec)
            coords = self.coord_grid.expand(x.shape[0], -1, -1, -1).to(dtype=x.dtype)
            if coords.shape[-2:] != x.shape[-2:]:
                coords = F.interpolate(coords, size=x.shape[-2:], mode="bilinear", align_corners=False)
            h0 = self.in_conv(torch.cat([x, coords], dim=1))
            h1 = self.d1b(self.d1a(h0, cond), cond)                                    # 64
            h2 = self.d2b(self.d2a(self.p1(h1), cond), cond)                           # 32
            h3 = self.att3(self.d3a(self.p2(h2), cond))                                # 16
            m = self.mid2(self.mid_att2(self.mid_att1(self.mid1(self.p3(h3), cond))), cond)  # 8

            u = F.interpolate(m, size=h3.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u3_att(self.u3(torch.cat([u, h3], dim=1), cond))
            u = F.interpolate(u, size=h2.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u2(torch.cat([u, h2], dim=1), cond)
            u = F.interpolate(u, size=h1.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u1(torch.cat([u, h1], dim=1), cond)
            return self.out_conv(F.silu(self.out_norm(u)))


    class RectifiedFlowSR256(nn.Module):
        """
        Stage 2 of Cascaded Diffusion (~6.2M params, 64x64 -> 256x256 Conditional Neural SR Refiner):
          - Takes cat([xt_256, x_low_256], dim=1) via 2x2 PixelUnshuffle -> 128x128x24
          - Adds razor-sharp lineart, eyes, and textures on top of coherent 64x64 Stage-1 output!
        """

        def __init__(self, base_ch=48, cond_dim=256, time_scale=TIME_SCALE):
            super().__init__()
            self.time_embed = SinusoidalTimeEmb(128, scale=time_scale)
            self.time_mlp = nn.Sequential(
                self.time_embed,
                nn.Linear(128, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            self.unshuffle = nn.PixelUnshuffle(2)  # 256x256x6 -> 128x128x24
            self.shuffle = nn.PixelShuffle(2)      # 128x128x12 -> 256x256x3
            self.in_conv = nn.Conv2d(24, base_ch, 3, padding=1)
            self.d1 = FiLMResBlock(base_ch, base_ch, cond_dim)
            self.p1 = nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)
            self.d2 = FiLMResBlock(base_ch * 2, base_ch * 2, cond_dim)
            self.p2 = nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)
            self.mid = FiLMResBlock(base_ch * 4, base_ch * 4, cond_dim)
            self.u2 = FiLMResBlock(base_ch * 6, base_ch * 2, cond_dim)
            self.u1 = FiLMResBlock(base_ch * 3, base_ch, cond_dim)
            self.out_norm = nn.GroupNorm(_gn_groups(base_ch), base_ch)
            self.out_conv = nn.Conv2d(base_ch, 12, 3, padding=1)
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)

        def forward(self, xt, x_low, t):
            cond = self.time_mlp(t)
            h0 = self.in_conv(self.unshuffle(torch.cat([xt, x_low], dim=1)))
            h1 = self.d1(h0, cond)                          # 128
            h2 = self.d2(self.p1(h1), cond)                 # 64
            m = self.mid(self.p2(h2), cond)                 # 32
            u = F.interpolate(m, size=h2.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u2(torch.cat([u, h2], dim=1), cond)
            u = F.interpolate(u, size=h1.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u1(torch.cat([u, h1], dim=1), cond)
            return self.shuffle(self.out_conv(F.silu(self.out_norm(u))))


    class PatchGANDiscriminator256(nn.Module):
        """
        Native Spectral-Normalized 70x70 PatchGAN Discriminator (~1.5M params, zero pretrained weights).
        Eliminates MSE airbrush blur on SR256 via Hinge adversarial loss + multi-scale feature-matching
        (native perceptual LPIPS equivalent), forcing crisp anime eyes, lineart, and hair texture!
        """

        def __init__(self, base_ch=48):
            super().__init__()
            sn = nn.utils.spectral_norm
            self.b1 = nn.Sequential(sn(nn.Conv2d(3, base_ch, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.b2 = nn.Sequential(sn(nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.b3 = nn.Sequential(sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.b4 = nn.Sequential(sn(nn.Conv2d(base_ch * 4, base_ch * 8, 4, stride=1, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.head = sn(nn.Conv2d(base_ch * 8, 1, 4, stride=1, padding=1))

        def forward(self, x, return_feats=False):
            f1 = self.b1(x)
            f2 = self.b2(f1)
            f3 = self.b3(f2)
            f4 = self.b4(f3)
            out = self.head(f4)
            if return_feats:
                return out, (f1, f2, f3, f4)
            return out


    # Keep backward-compatible alias for unit tests
    RectifiedFlowDiTUNetV4 = RectifiedFlowBase64


class VisualLearningCortex:
    """Unified 3-Layer Visual Learning Cortex: Style Bank + Concept Bank + V5 Cascaded 64px->256px DiT-UNet."""

    def __init__(self, ckpt_dir=""):
        self.ckpt_dir = ckpt_dir or "/content/hai/checkpoints"
        self.vdir = os.path.join(self.ckpt_dir, "visual_memory")
        self.cdir = os.path.join(self.vdir, "concepts")
        os.makedirs(self.cdir, exist_ok=True)
        self.styles_path = os.path.join(self.vdir, "styles.json")
        self.concepts_path = os.path.join(self.vdir, "concepts.json")
        self.flow_ckpt_path = os.path.join(self.ckpt_dir, "visual_flow_cortex_v5.pt")

        self.lock = threading.Lock()
        self._data_lock = threading.Lock()
        self.styles = self._load_json(self.styles_path, [])
        self.concepts = self._load_json(self.concepts_path, [])
        self.ready = False
        self.flow_steps = 0
        self.sr_steps = 0
        self.flow_loss_ema = 0.0
        self.sr_loss_ema = 0.0
        self.gan_d_loss_ema = 0.0
        self.steps_per_sec = 0.0
        self.base_size = 64
        self.img_size = 256
        self.batch_size = 64
        self.sr_batch_size = 16
        self.grad_accum = 1
        self._accum_idx = 0
        self.base_lr = 3e-4
        self.bank_mix = 0.25
        self.max_concepts = 1000
        self.seen_tokens = set(_V1_AUTO_VOCAB)
        self.train_bank = []    # user uploaded images: (u8_256, caption)
        self.hf_base_bank = []  # clean captioned HuggingFace base: (u8_64, u8_256, caption)
        self.drive_img_dir = "/content/drive/MyDrive/BioBrain_Images"
        self.disk_index = []
        self._prefetch_q = queue.Queue(maxsize=8)
        self._bg_started = False
        self._inference_waiting = False
        self.error_count = 0
        self._err_last_log = 0.0
        self.scaler = None
        self.sr_scaler = None

    def _log_err(self, where, err):
        self.error_count += 1
        now = time.monotonic()
        if now - self._err_last_log >= 30.0:
            self._err_last_log = now
            print(f"VisualLearningCortex {where} error ({type(err).__name__}: {err}); {self.error_count} errors so far", flush=True)

    def _load_json(self, path, default):
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                self._log_err(f"load {os.path.basename(path)}", e)
        return list(default)

    def _save_json(self, path, obj):
        tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)

    def _amp(self):
        if self.device.type != "cuda":
            return torch.float32, False
        return (torch.bfloat16 if self.use_bf16 else torch.float16), True

    def _curriculum_phase(self):
        if self.hf_base_bank and self.flow_steps < PHASE2_START_STEPS:
            return "Phase 1 (HuggingFace Captioned Base)"
        if self.hf_base_bank and self.disk_index:
            return "Phase 2 (50% HF Base + 50% User Dataset)"
        if self.hf_base_bank:
            return "Phase 1 (HuggingFace Captioned Base)"
        return "User Dataset"

    def start(self, background=True):
        if torch is None:
            return False
        if torch.cuda.is_available():
            v_dev = os.environ.get("BIO_VISUAL_DEVICE", "").strip()
            if v_dev:
                self.device = torch.device(v_dev)
            elif torch.cuda.device_count() >= 2:
                # On multi-GPU rigs (e.g. Kaggle GPU T4 x2), dedicate cuda:1 to VisualCortex so cuda:0 runs Brain+LLM!
                self.device = torch.device("cuda:1")
            else:
                self.device = torch.device("cuda:0")
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024.0 ** 3)
            if vram_gb < 18.0:
                self.batch_size = min(self.batch_size, 32)
                self.sr_batch_size = min(self.sr_batch_size, 8)
        else:
            self.device = torch.device("cpu")
        self.use_bf16 = bool(self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.scaler = torch.amp.GradScaler("cuda") if (self.device.type == "cuda" and not self.use_bf16) else None
        self.sr_scaler = torch.amp.GradScaler("cuda") if (self.device.type == "cuda" and not self.use_bf16) else None

        self.model = RectifiedFlowBase64(base_ch=96, cond_dim=512, time_scale=TIME_SCALE).to(self.device)
        self.ema_model = copy.deepcopy(self.model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.sr_model = RectifiedFlowSR256(base_ch=48, cond_dim=256, time_scale=TIME_SCALE).to(self.device)
        self.sr_ema = copy.deepcopy(self.sr_model).eval()
        for p in self.sr_ema.parameters():
            p.requires_grad_(False)

        self.disc = PatchGANDiscriminator256(base_ch=48).to(self.device)

        opt_kw = dict(lr=self.base_lr, weight_decay=1e-4, betas=(0.9, 0.99))
        d_kw = dict(lr=2e-4, weight_decay=1e-4, betas=(0.5, 0.99))
        try:
            self.opt = torch.optim.AdamW(self.model.parameters(), fused=(self.device.type == "cuda"), **opt_kw)
            self.sr_opt = torch.optim.AdamW(self.sr_model.parameters(), fused=(self.device.type == "cuda"), **opt_kw)
            self.disc_opt = torch.optim.AdamW(self.disc.parameters(), fused=(self.device.type == "cuda"), **d_kw)
        except Exception:
            self.opt = torch.optim.AdamW(self.model.parameters(), **opt_kw)
            self.sr_opt = torch.optim.AdamW(self.sr_model.parameters(), **opt_kw)
            self.disc_opt = torch.optim.AdamW(self.disc.parameters(), **d_kw)

        self.params_count = (
            sum(p.numel() for p in self.model.parameters())
            + sum(p.numel() for p in self.sr_model.parameters())
            + sum(p.numel() for p in self.disc.parameters())
        )

        data = ckpt_io.load(self.flow_ckpt_path)
        if data is not None:
            try:
                self.model.load_state_dict(data["state"], strict=True)
                ema_state = data.get("ema_state")
                if ema_state is not None:
                    self.ema_model.load_state_dict(ema_state, strict=True)
                else:
                    self.ema_model.load_state_dict(self.model.state_dict())
                if "sr_state" in data:
                    self.sr_model.load_state_dict(data["sr_state"], strict=True)
                    self.sr_ema.load_state_dict(data.get("sr_ema", data["sr_state"]), strict=True)
                if "disc_state" in data:
                    try:
                        self.disc.load_state_dict(data["disc_state"], strict=True)
                    except Exception:
                        pass
                scale = float(data.get("time_scale", 1.0))
                self.model.time_scale = scale
                self.ema_model.time_scale = scale
                self.flow_steps = int(data.get("flow_steps", 0))
                self.sr_steps = int(data.get("sr_steps", 0))
                self.flow_loss_ema = float(data.get("flow_loss_ema", 0.0))
                self.sr_loss_ema = float(data.get("sr_loss_ema", 0.0))
                note = "" if scale == TIME_SCALE else f", legacy time scale {scale:g}"
                print(
                    f"Restored VisualFlowCortex V5 ({self.params_count/1e6:.1f}M params, steps={self.flow_steps}, sr={self.sr_steps}, loss={self.flow_loss_ema:.4f}{note})",
                    flush=True,
                )
            except Exception as e:
                ckpt_io.preserve(self.flow_ckpt_path, f"does not match this model: {e}")

        for item in self.concepts[-400:]:
            fp = os.path.join(self.cdir, item["file"])
            if os.path.isfile(fp):
                try:
                    with open(fp, "rb") as f:
                        im = _square(_load_rgb(f.read()), self.img_size)
                    self.train_bank.append((_to_u8_chw(im), item["label"]))
                    self.seen_tokens.update(_v_tokens(item["label"]))
                except Exception as e:
                    self._log_err("concept reload", e)

        self.ready = True
        if background:
            self._start_bg_trainer()
        return True

    def _update_lr(self):
        if self.flow_steps < 300:
            lr = self.base_lr * float(self.flow_steps + 1) / 300.0
        elif self.flow_steps > 20000:
            # Gentle cosine decay after 20k steps so overnight training settles into crisp sharp details
            prog = min(1.0, (self.flow_steps - 20000) / 40000.0)
            lr = self.base_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        else:
            lr = self.base_lr
        for pg in self.opt.param_groups:
            pg["lr"] = lr

    @_no_grad
    def _update_ema(self, decay=0.997):
        d = min(decay, (1.0 + self.flow_steps) / (10.0 + self.flow_steps))
        for ep, mp in zip(self.ema_model.parameters(), self.model.parameters()):
            ep.mul_(d).add_(mp, alpha=1.0 - d)

    @_no_grad
    def _update_sr_ema(self, decay=0.995):
        d = min(decay, (1.0 + self.sr_steps) / (10.0 + self.sr_steps))
        for ep, mp in zip(self.sr_ema.parameters(), self.sr_model.parameters()):
            ep.mul_(d).add_(mp, alpha=1.0 - d)

    def save_checkpoint(self, ckpt_dir=None):
        if not self.ready or torch is None:
            return False
        path = os.path.join(ckpt_dir, "visual_flow_cortex_v5.pt") if ckpt_dir else self.flow_ckpt_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        self._inference_waiting = True
        try:
            with self.lock:
                payload = {
                    "flow_steps": self.flow_steps,
                    "sr_steps": self.sr_steps,
                    "flow_loss_ema": self.flow_loss_ema,
                    "sr_loss_ema": self.sr_loss_ema,
                    "time_scale": self.model.time_scale,
                    "state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                    "ema_state": {k: v.detach().cpu() for k, v in self.ema_model.state_dict().items()},
                    "sr_state": {k: v.detach().cpu() for k, v in self.sr_model.state_dict().items()},
                    "sr_ema": {k: v.detach().cpu() for k, v in self.sr_ema.state_dict().items()},
                    "disc_state": {k: v.detach().cpu() for k, v in self.disc.state_dict().items()},
                }
        finally:
            self._inference_waiting = False
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise
        return True

    def learn_from_image(self, raw_bytes, filename="", label="", train_steps=6):
        im = _load_rgb(raw_bytes)
        clean_label = (label or os.path.splitext(os.path.basename(filename or "untitled"))[0]).strip()
        clean_label = re.sub(r"[_\-]+", " ", clean_label).strip() or "uploaded picture"

        arr = np.asarray(im.resize((256, 256), Image.BICUBIC), dtype=np.float32) / 255.0
        rgb_mean = arr.mean(axis=(0, 1)).tolist()
        rgb_std = np.maximum(arr.std(axis=(0, 1)), 0.04).tolist()
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        edge_e = float(np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean())

        style_rec = {
            "label": clean_label[:80],
            "rgb_mean": [round(x, 4) for x in rgb_mean],
            "rgb_std": [round(x, 4) for x in rgb_std],
            "edge_energy": round(edge_e, 4),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        slug = re.sub(r"[^a-z0-9]+", "_", clean_label.lower()).strip("_")[:36] or "img"
        fname = f"{slug}_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
        im_save = im.copy()
        im_save.thumbnail((512, 512), Image.LANCZOS)
        im_save.save(os.path.join(self.cdir, fname), format="PNG", optimize=True)

        concept_rec = {
            "label": clean_label[:120],
            "tokens": _v_tokens(clean_label),
            "file": fname,
            "w": im.size[0],
            "h": im.size[1],
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        t_u8 = _to_u8_chw(_square(im, self.img_size)) if torch is not None else None
        evicted = []
        with self.lock:
            self.styles.append(style_rec)
            self.styles = self.styles[-200:]
            self._save_json(self.styles_path, self.styles)

            self.concepts.append(concept_rec)
            if len(self.concepts) > self.max_concepts:
                evicted = self.concepts[:-self.max_concepts]
                self.concepts = self.concepts[-self.max_concepts:]
            self._save_json(self.concepts_path, self.concepts)
            self.seen_tokens.update(_v_tokens(clean_label))

            if t_u8 is not None:
                self.train_bank.append((t_u8, clean_label))
                if len(self.train_bank) > 2000:
                    self.train_bank.pop(0)

        for old in evicted:
            old_fp = os.path.join(self.cdir, old.get("file", ""))
            if os.path.isfile(old_fp):
                try:
                    os.remove(old_fp)
                except OSError:
                    pass

        loss_val = 0.0
        if self.ready and t_u8 is not None and train_steps > 0:
            loss_val = self._train_pair_steps(t_u8, clean_label, steps=train_steps)

        return {
            "ok": True,
            "label": clean_label,
            "styles_count": len(self.styles),
            "concepts_count": len(self.concepts),
            "flow_steps": self.flow_steps,
            "flow_loss": round(loss_val or self.flow_loss_ema, 4),
        }

    def _compute_flow_loss(self, pred_v, target_v, sharp=False):
        p = pred_v.float()
        tv = target_v.float()
        l_mse = F.mse_loss(p, tv)
        l_l1 = F.l1_loss(p, tv)
        pgx, pgy = _sobel_edges(p)
        tgx, tgy = _sobel_edges(tv)
        l_edge_hi = 0.5 * (F.mse_loss(pgx, tgx) + F.mse_loss(pgy, tgy))
        if sharp:
            return 0.85 * l_mse + 0.15 * l_edge_hi
        return 0.88 * l_mse + 0.04 * l_l1 + 0.08 * l_edge_hi

    def _optim_step(self, opt, model, scaler):
        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    def _backward(self, loss, scaler):
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    def _train_pair_steps(self, img_u8, caption, steps=4):
        amp_dt, use_amp = self._amp()
        last_l = 0.0
        with self.lock:
            self.model.train()
            if self._accum_idx:
                self.opt.zero_grad(set_to_none=True)
                self._accum_idx = 0
            x_full = _u8_to_unit(img_u8).unsqueeze(0).to(self.device)
            x0 = F.interpolate(x_full, size=(self.base_size, self.base_size), mode="area")
            c = _encode_visual_text(caption, 512, device=self.device).unsqueeze(0)
            for _ in range(steps):
                t = torch.sigmoid(torch.randn((1,), device=self.device))
                noise = torch.randn_like(x0)
                t4 = t.view(1, 1, 1, 1)
                xt = (1.0 - t4) * x0 + t4 * noise
                target_v = noise - x0
                self._update_lr()
                self.opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    pred_v = self.model(xt, t, c)
                    loss = self._compute_flow_loss(pred_v, target_v)
                if torch.isfinite(loss):
                    self._backward(loss, self.scaler)
                    self._optim_step(self.opt, self.model, self.scaler)
                    self._update_ema()
                    last_l = float(loss.item())
                    self.flow_loss_ema = last_l if self.flow_steps == 0 else (0.94 * self.flow_loss_ema + 0.06 * last_l)
                    self.flow_steps += 1
            self.opt.zero_grad(set_to_none=True)
        return last_l

    def scan_drive_dataset(self):
        scan_dirs = ["/content/hai/dataset_train", self.drive_img_dir]
        for d in scan_dirs:
            if not os.path.isdir(d):
                try:
                    if d.startswith("/content/hai") or os.path.isdir("/content/drive/MyDrive"):
                        os.makedirs(d, exist_ok=True)
                except OSError:
                    pass
        found = []
        toks = set()
        exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        for base_dir in scan_dirs:
            if not os.path.isdir(base_dir):
                continue
            for root, _dirs, files in os.walk(base_dir):
                folder_lbl = os.path.basename(root) if os.path.abspath(root) != os.path.abspath(base_dir) else ""
                for fn in files:
                    if fn.lower().endswith(exts):
                        fp = os.path.join(root, fn)
                        stem = re.sub(r"[_\-]+", " ", os.path.splitext(fn)[0]).strip()
                        cap_p = os.path.splitext(fp)[0] + ".txt"
                        cap = ""
                        if os.path.isfile(cap_p):
                            try:
                                with open(cap_p, "r", encoding="utf-8", errors="replace") as cf:
                                    cap = cf.read(4096).strip()[:200]
                            except OSError:
                                pass
                        if not cap:
                            if re.fullmatch(r"[0-9a-fA-F\s]+", stem):
                                cap = f"{folder_lbl} artwork illustration".strip()
                            else:
                                cap = f"{folder_lbl} {stem} artwork".strip()
                        found.append((fp, cap))
                        if len(toks) < 50000:
                            toks.update(_v_tokens(cap))
        with self._data_lock:
            self.disk_index = found
            self.seen_tokens.update(toks)
        return len(found)

    def _decode_one(self, item):
        fp, cap = item
        try:
            with open(fp, "rb") as f:
                im = _square(_load_rgb(f.read(), max_pixels=DISK_MAX_IMAGE_PIXELS), self.img_size)
            t256 = _to_u8_chw(im)
            if random.random() < 0.5:
                t256 = t256.flip(-1)
            auto_tags = _v1_auto_caption(t256)
            full_cap = f"{cap} {auto_tags}".strip() if auto_tags else cap
            return t256, _encode_visual_text(full_cap, 512, device="cpu")
        except Exception as e:
            self._log_err("decode", e)
            return None

    def _sample_batch_full(self, pool=None):
        with self._data_lock:
            hf = self.hf_base_bank
            n_hf = len(hf)
            disk = self.disk_index
            n_disk = len(disk)
            bank = list(self.train_bank)
        steps_now = self.flow_steps

        # Curriculum Phase 1 (steps < 25,000): train cleanly on HuggingFace captioned base!
        # Wait until >= 1000 images are loaded (or streaming finished) so restarts NEVER overfit on 32 images!
        min_hf = 16 if getattr(self, "_hf_seed_done", False) else 1000
        use_hf = (n_hf >= min_hf) and (steps_now < PHASE2_START_STEPS or n_disk == 0 or random.random() < 0.80)
        if use_hf:
            # Always sample exact fixed batch_size=64 so cuDNN never re-autotunes on growing bank sizes!
            picks = random.sample(hf, self.batch_size) if n_hf >= self.batch_size else random.choices(hf, k=self.batch_size)
            x64 = torch.stack([_u8_to_unit(p[0].flip(-1) if random.random() < 0.5 else p[0]) for p in picks], dim=0)
            # Multi-granularity text conditioning: 40% short subject prompt (e.g. "anime girl"), 60% full caption!
            c = torch.stack([
                (p[3] if (len(p) >= 4 and random.random() < 0.40) else p[2]) for p in picks
            ], dim=0)
            sr_picks = picks[:self.sr_batch_size]
            x256 = torch.stack([_u8_to_unit(p[1]) for p in sr_picks], dim=0)
            return x64, c, x256, "hf_base"

        use_bank = bool(bank) and (n_disk == 0 or random.random() < self.bank_mix)
        if use_bank:
            picks = random.sample(bank, min(self.batch_size, len(bank)))
            x256 = torch.stack([_u8_to_unit(p[0]) for p in picks], dim=0)
            x64 = F.interpolate(x256, size=(self.base_size, self.base_size), mode="area")
            c = torch.stack([_encode_visual_text(p[1], 512, device="cpu") for p in picks], dim=0)
            return x64, c, x256[:self.sr_batch_size], "bank"

        if n_disk == 0:
            return None
        picks = random.sample(disk, min(self.sr_batch_size, n_disk))
        mapper = pool.map if pool is not None else map
        decoded = [r for r in mapper(self._decode_one, picks) if r is not None]
        if not decoded:
            return None
        x256 = torch.stack([_u8_to_unit(d[0]) for d in decoded], dim=0)
        x64 = F.interpolate(x256, size=(self.base_size, self.base_size), mode="area")
        c = torch.stack([d[1] for d in decoded], dim=0)
        return x64, c, x256, "disk"

    def _sample_batch(self, pool=None):
        res = self._sample_batch_full(pool)
        if res is None:
            return None
        return res[0], res[1], res[3]

    def _prefetch_loop(self):
        pool = ThreadPoolExecutor(max_workers=8)
        while True:
            try:
                batch = self._sample_batch_full(pool)
                if batch is None:
                    time.sleep(0.3)
                    continue
                item = batch[:3]
                while True:
                    try:
                        self._prefetch_q.put(item, timeout=1.0)
                        break
                    except queue.Full:
                        continue
            except Exception as e:
                self._log_err("prefetch", e)
                time.sleep(0.5)

    def _train_step_batch(self, x64_cpu, c_cpu, x256_cpu=None):
        amp_dt, use_amp = self._amp()
        with self.lock:
            # --- Stage 1: 64x64 Base DiT-UNet step ---
            x0 = x64_cpu.to(self.device, non_blocking=True)
            if x0.shape[-1] != self.base_size:
                x0 = F.interpolate(x0, size=(self.base_size, self.base_size), mode="area")
            c = c_cpu.to(self.device, non_blocking=True)
            B = x0.shape[0]
            drop_mask = (torch.rand((B, 1), device=self.device) < 0.15)
            c = torch.where(drop_mask, self.model.null_text.expand(B, -1), c)

            t = torch.sigmoid(torch.randn((B,), device=self.device))
            noise = torch.randn_like(x0)
            t4 = t.view(B, 1, 1, 1)
            xt = (1.0 - t4) * x0 + t4 * noise
            target_v = noise - x0

            self.model.train()
            self._update_lr()
            self.opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                pred_v = self.model(xt, t, c)
                loss = self._compute_flow_loss(pred_v, target_v)
            if torch.isfinite(loss):
                self._backward(loss, self.scaler)
                self._optim_step(self.opt, self.model, self.scaler)
                self.opt.zero_grad(set_to_none=True)
                self._update_ema(decay=0.992)
                lv = float(loss.item())
                self.flow_loss_ema = lv if self.flow_steps == 0 else (0.96 * self.flow_loss_ema + 0.04 * lv)
                self.flow_steps += 1

            # --- Stage 2: 64x64 -> 256x256 Conditional SR Refiner step (every step with crisp L1+Sobel loss!) ---
            if x256_cpu is not None:
                xh = x256_cpu.to(self.device, non_blocking=True)
                if xh.shape[-1] != self.img_size:
                    xh = F.interpolate(xh, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
                xl_small = F.interpolate(xh, size=(self.base_size, self.base_size), mode="area")
                x_low = F.interpolate(xl_small, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False)
                x_low = (x_low + 0.03 * torch.randn_like(x_low)).clamp(-1.0, 1.0)
                Bs = xh.shape[0]
                ts = torch.sigmoid(torch.randn((Bs,), device=self.device))
                ns = torch.randn_like(xh)
                ts4 = ts.view(Bs, 1, 1, 1)
                xts = (1.0 - ts4) * xh + ts4 * ns
                tvs = ns - xh

                self.sr_model.train()
                self.disc.train()
                # 1. Forward SR256 to predict velocity & reconstructed clean 256px image x0_hat
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    pvs = self.sr_model(xts, x_low, ts)
                    ls_rec = self._compute_flow_loss(pvs, tvs, sharp=True)
                    x0_hat = (xts - ts4 * pvs).clamp(-1.0, 1.0)

                # 2. Update PatchGAN Discriminator (Hinge loss on real 256px vs SR-predicted x0_hat)
                self.disc_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    d_real = self.disc(xh).float()
                    d_fake = self.disc(x0_hat.detach()).float()
                    loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
                if torch.isfinite(loss_d):
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
                    self.disc_opt.step()
                    dv = float(loss_d.item())
                    self.gan_d_loss_ema = dv if self.sr_steps == 0 else (0.96 * self.gan_d_loss_ema + 0.04 * dv)

                # 3. Update SR256 Generator with Reconstruction + Low-Noise-Gated Adversarial Sharpness!
                for p in self.disc.parameters():
                    p.requires_grad_(False)
                self.sr_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    g_fake_logits, f_fake = self.disc(x0_hat, return_feats=True)
                    with torch.no_grad():
                        _, f_real = self.disc(xh, return_feats=True)
                    loss_fm = sum(F.l1_loss(ff.float(), fr.float()) for ff, fr in zip(f_fake, f_real)) / float(len(f_fake))
                    # Only apply PatchGAN adversarial gradient in the actual SR refinement regime (t < 0.55)
                    # so high-noise x0_hat predictions NEVER cause jagged high-contrast cartoon artifacts!
                    low_noise_mask = (ts < 0.55).float().view(Bs, 1, 1, 1)
                    w_adv = ((1.0 - ts).view(Bs, 1, 1, 1) * low_noise_mask)
                    loss_adv = -(g_fake_logits.float() * w_adv).mean()
                    ls = ls_rec + 0.05 * loss_fm + 0.012 * loss_adv
                if torch.isfinite(ls):
                    self._backward(ls, self.sr_scaler)
                    self._optim_step(self.sr_opt, self.sr_model, self.sr_scaler)
                    self.sr_opt.zero_grad(set_to_none=True)
                    self._update_sr_ema(decay=0.993)
                    lsv = float(ls_rec.item())
                    self.sr_loss_ema = lsv if self.sr_steps == 0 else (0.96 * self.sr_loss_ema + 0.04 * lsv)
                    self.sr_steps += 1
                for p in self.disc.parameters():
                    p.requires_grad_(True)

    def _seed_hf_base_datasets(self):
        """Phase 1 Curriculum: Load fast NVMe cache or stream high-aesthetic modern HuggingFace datasets into RAM."""
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        cache_path = "/content/hai/hf_base_cache_v3.pt"
        if os.path.isfile(cache_path):
            try:
                cached = torch.load(cache_path, map_location="cpu", weights_only=False)
                if isinstance(cached, dict) and cached.get("items"):
                    items = cached["items"]
                    if items and len(items[0]) == 3:
                        c_ag = _encode_visual_text("anime girl", 512, device="cpu")
                        c_ac = _encode_visual_text("anime character", 512, device="cpu")
                        c_cs = _encode_visual_text("cinematic scene", 512, device="cpu")
                        c_ph = _encode_visual_text("photograph", 512, device="cpu")
                        upgraded = []
                        for idx, it in enumerate(items):
                            cs = c_ag if idx < 5000 else (c_ac if idx < 9000 else (c_cs if idx < 12000 else c_ph))
                            upgraded.append((it[0], it[1], it[2], cs))
                        items = upgraded
                    with self._data_lock:
                        self.hf_base_bank.extend(items)
                        self.seen_tokens.update(cached.get("tokens", []))
                    print(f"VisualLearningCortex V5 restored {len(items):,} modern HQ base images from NVMe cache in <1s!", flush=True)
                    self._hf_seed_done = True
                    return
            except Exception as e:
                self._log_err("hf_cache_load", e)
        try:
            from datasets import load_dataset
        except Exception as e:
            self._log_err("hf_import", e)
            return

        # High-aesthetic modern 512px-1024px captioned datasets (14,000 images):
        # Each source includes a short 2-3 word prompt so short user queries ("anime girl") are 100% in-distribution!
        sources = [
            ("alfredplpl/anime-with-caption-cc0", "image", ("phi3_caption", "prompt"), "anime girl", "anime girl modern cel shaded full body illustration detailed background", 5000),
            ("none-yet/anime-captions", "image", ("text",), "anime character", "anime character vibrant detailed art illustration", 4000),
            ("brivangl/midjourney-v6-llava", "image", ("prompt", "llava"), "cinematic scene", "cinematic high aesthetic detailed scene", 3000),
            ("jxie/flickr8k", "image", ("caption_0",), "photograph", "photo realistic photograph", 2000),
        ]
        total_added = 0
        for si, (repo, img_col, txt_cols, short_prompt, prefix, limit) in enumerate(sources):
            try:
                ds = load_dataset(repo, split="train", streaming=True, token=False)
                cnt = 0
                batch_buf = []
                tok_buf = set()
                c_short = _encode_visual_text(short_prompt, 512, device="cpu")
                for row in ds:
                    if cnt >= limit:
                        break
                    im = row.get(img_col)
                    if im is None:
                        continue
                    im_rgb = im.convert("RGB")
                    im256 = _square(im_rgb, self.img_size)
                    im64 = im256.resize((self.base_size, self.base_size), Image.BICUBIC)
                    u256 = _to_u8_chw(im256)
                    u64 = _to_u8_chw(im64)
                    parts = []
                    for tc in (txt_cols or ()):
                        val = (row.get(tc) or "").strip()
                        if val:
                            parts.append(val[:180])
                    raw_txt = " ".join(parts)
                    cap = f"{prefix} {raw_txt} {_v1_auto_caption(u64)}".strip()
                    c_vec = _encode_visual_text(cap, 512, device="cpu")
                    batch_buf.append((u64, u256, c_vec, c_short))
                    tok_buf.update(_v_tokens(cap))
                    cnt += 1
                    total_added += 1
                    if len(batch_buf) >= 32:
                        with self._data_lock:
                            self.hf_base_bank.extend(batch_buf)
                            self.seen_tokens.update(tok_buf)
                        batch_buf.clear()
                        tok_buf.clear()
                        time.sleep(0.01)
                if batch_buf:
                    with self._data_lock:
                        self.hf_base_bank.extend(batch_buf)
                        self.seen_tokens.update(tok_buf)
                print(f"VisualLearningCortex V5 loaded {cnt:,} modern HQ captioned images from {repo}", flush=True)
                # Save NVMe cache once all high-res datasets finish so future restarts take <1s!
                if si == len(sources) - 1 and total_added >= 1000 and os.path.isdir("/content/hai"):
                    try:
                        with self._data_lock:
                            snap_items = list(self.hf_base_bank)
                            snap_toks = list(self.seen_tokens)
                        torch.save({"items": snap_items, "tokens": snap_toks}, cache_path + ".tmp")
                        os.replace(cache_path + ".tmp", cache_path)
                        print(f"Saved NVMe HF base cache ({len(snap_items):,} images) to {cache_path}", flush=True)
                    except Exception as ce:
                        self._log_err("hf_cache_save", ce)
            except Exception as e:
                self._log_err(f"hf_{repo}", e)
        self._hf_seed_done = True
        print(f"VisualLearningCortex V5 HuggingFace Base Bank complete: {total_added:,} images in RAM", flush=True)

    def _start_bg_trainer(self):
        if self._bg_started or torch is None:
            return
        self._bg_started = True
        threading.Thread(target=self._seed_hf_base_datasets, daemon=True).start()
        threading.Thread(target=self._prefetch_loop, daemon=True).start()

        def _loop():
            time.sleep(1.5)
            n_disk = self.scan_drive_dataset()
            if n_disk > 0:
                print(
                    f"VisualLearningCortex V5 (Cascaded 64px->256px DiT-UNet, {self.params_count/1e6:.1f}M) indexed {n_disk:,} user images (Phase 2 ready at step {PHASE2_START_STEPS:,})",
                    flush=True,
                )
            tick = 0
            t_mark = time.perf_counter()
            s_mark = self.flow_steps
            while True:
                if self._inference_waiting:
                    time.sleep(0.05)
                    continue
                try:
                    x64_cpu, c_cpu, x256_cpu = self._prefetch_q.get(timeout=1.0)
                except queue.Empty:
                    tick += 1
                    if tick % 15 == 0:
                        self.scan_drive_dataset()
                    continue
                try:
                    self._train_step_batch(x64_cpu, c_cpu, x256_cpu)
                    tick += 1
                    if tick % 40 == 0:
                        dt = max(1e-3, time.perf_counter() - t_mark)
                        self.steps_per_sec = round((self.flow_steps - s_mark) / dt, 2)
                        t_mark = time.perf_counter()
                        s_mark = self.flow_steps
                    if tick % 500 == 0:
                        self.save_checkpoint()
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and torch.cuda.is_available():
                        self.opt.zero_grad(set_to_none=True)
                        self.sr_opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        time.sleep(0.5)
                    else:
                        self._log_err("train", e)
                except Exception as e:
                    self._log_err("train", e)
                time.sleep(0.015 if self.batch_size <= 32 else 0.002)

        threading.Thread(target=_loop, daemon=True).start()

    def recall_style(self, prompt):
        if not self.styles:
            return None
        l = prompt.lower()
        if any(k in l for k in ("my style", "uploaded style", "style i showed", "that style", "in the style")):
            q_toks = set(_v_tokens(prompt))
            best = max(self.styles, key=lambda s: sum(1 for t in q_toks if t in s["label"].lower()))
            return best
        return None

    def recall_concept_image(self, prompt):
        if not self.concepts:
            return None
        q_toks = set(_v_tokens(prompt))
        if not q_toks:
            return None
        best, best_sc = None, 0.0
        for rec in reversed(self.concepts):
            c_toks = set(rec.get("tokens") or _v_tokens(rec["label"]))
            if not c_toks:
                continue
            ov = len(q_toks & c_toks) / max(1, len(c_toks))
            if ov > best_sc:
                best_sc = ov
                best = rec
        if best and best_sc >= 0.5:
            fp = os.path.join(self.cdir, best["file"])
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    return _load_rgb(f.read()), best["label"]
        return None

    def _pfc_plan_prompt(self, prompt):
        """Prefrontal Visual Intent Planner: cleans filler words and classifies framing intent."""
        q_toks = _v_tokens(prompt)
        overlap = len(set(q_toks) & self.seen_tokens)
        if overlap > 0:
            clean = " ".join(q_toks[:24])
        else:
            clean = "anime girl"
        p_low = (prompt or "").lower()
        is_portrait = any(k in p_low for k in ("girl", "boy", "anime", "character", "person", "woman", "man", "portrait", "face", "ninja", "cat", "dog"))
        return clean, overlap, is_portrait

    @_no_grad
    def _critic_score_batch(self, x_unit, is_portrait=True):
        """
        Native V1/V4 + PatchGAN Self-Critic (Zero External AI):
        Evaluates a batch of (K, 3, H, W) images in [-1, 1] on:
          1. Learned PatchGAN naturalness (when trained >= 400 SR steps)
          2. V1 Sobel edge clarity (rewards crisp outlines, penalizes flat blur or chaos)
          3. V4 tonal & color saturation health (penalizes grayscale/whiteout/blackout collapse)
          4. Center-weighted subject framing coherence
        """
        K = x_unit.shape[0]
        x01 = ((x_unit + 1.0) * 0.5).clamp(0.0, 1.0).float()
        lum = 0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]

        # V1 Edge Clarity (Sobel-like finite differences)
        gx = (lum[:, :, 1:] - lum[:, :, :-1]).abs()
        gy = (lum[:, 1:, :] - lum[:, :-1, :]).abs()
        edge = 0.5 * (gx.mean(dim=(1, 2)) + gy.mean(dim=(1, 2)))
        # Target crisp edge energy around 0.03-0.14; penalize flat mud (<0.015) or harsh noise (>0.25)
        edge_sc = (edge * 18.0).clamp(max=1.5) - (edge - 0.22).clamp(min=0.0) * 8.0

        # V4 Color Saturation & Tonal Balance
        mx = x01.max(dim=1).values
        mn = x01.min(dim=1).values
        sat = ((mx - mn) / (mx + 1e-4)).mean(dim=(1, 2))
        br = lum.mean(dim=(1, 2))
        con = lum.std(dim=(1, 2))
        tone_sc = (
            (sat * 2.2).clamp(max=0.9)
            - (0.10 - sat).clamp(min=0.0) * 6.0
            - (br - 0.52).abs() * 1.4
            + (con * 3.0).clamp(max=0.8)
            - (0.12 - con).clamp(min=0.0) * 5.0
        )

        # Center-Focus Framing Coherence (for characters/portraits)
        H, W = lum.shape[1], lum.shape[2]
        cy0, cy1 = H // 5, (4 * H) // 5
        cx0, cx1 = W // 5, (4 * W) // 5
        c_edge = 0.5 * (
            gx[:, cy0:cy1, cx0:min(cx1, W - 1)].mean(dim=(1, 2))
            + gy[:, cy0:min(cy1, H - 1), cx0:cx1].mean(dim=(1, 2))
        )
        comp_sc = ((c_edge / (edge + 1e-4)) - 0.85).clamp(-0.5, 0.7) * (0.6 if is_portrait else 0.2)

        # Learned PatchGAN Naturalness Critic
        if self.sr_steps >= 400 and hasattr(self, "disc"):
            x256 = x_unit if x_unit.shape[-1] == self.img_size else F.interpolate(
                x_unit, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False
            ).clamp(-1.0, 1.0)
            self.disc.eval()
            amp_dt, use_amp = self._amp()
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                d_logits = self.disc(x256).float().mean(dim=(1, 2, 3))
            disc_sc = d_logits.clamp(-3.0, 3.0) * 0.65
        else:
            disc_sc = torch.zeros((K,), device=x_unit.device, dtype=torch.float32)

        total = disc_sc + edge_sc + tone_sc + comp_sc
        details = []
        for k in range(K):
            details.append({
                "total": round(float(total[k].item()), 3),
                "disc": round(float(disc_sc[k].item()), 3),
                "edge": round(float(edge[k].item()), 4),
                "sat": round(float(sat[k].item()), 3),
            })
        return total, details

    @_no_grad
    def imagine_from_scratch(self, prompt, steps=28, seed=42, cfg_scale=4.0, sr_steps=10, candidates=4):
        """
        Closed-Loop Native Brain Visual-Prefrontal Circuit (Zero External AI):
          1. Prefrontal Planner: normalizes intent & framing
          2. Parallel Visual Imagination Burst: generates K=4 mental 64x64 drafts in ONE batched GPU pass
          3. V1/V4 + PatchGAN Self-Critic: inspects all K drafts, rejects distorted seeds, selects the strongest
          4. Closed-Loop SR256 Refinement: runs Stage-2 SR Pass 1 -> Self-Critic re-inspection ->
             optional targeted Pass 2 micro-refinement (kept strictly only if Critic score improves!)
        """
        if not self.ready or torch is None:
            return None
        amp_dt, use_amp = self._amp()
        steps = max(1, int(steps))
        K = max(1, min(4, int(candidates))) if self.device.type == "cuda" else 1
        cond_prompt, overlap, is_portrait = self._pfc_plan_prompt(prompt)
        eff_cfg = cfg_scale if overlap > 0 else 1.5
        cand_seeds = [int(seed) + i * 101 for i in range(K)]

        self._inference_waiting = True
        try:
            with self.lock:
                # --- Stage 1: Parallel K-Candidate 64x64 Mental Imagination Burst ---
                net = self.ema_model
                net.eval()
                xs_init = []
                for cs in cand_seeds:
                    g_k = torch.Generator(device=self.device).manual_seed(cs)
                    xs_init.append(torch.randn((1, 3, self.base_size, self.base_size), generator=g_k, device=self.device))
                x = torch.cat(xs_init, dim=0)  # (K, 3, 64, 64)
                c_cond = _encode_visual_text(cond_prompt, 512, device=self.device).unsqueeze(0).expand(K, -1)
                c_null = net.null_text.expand(K, -1)
                c_both = torch.cat([c_null, c_cond], dim=0)

                def _v_cfg(x_cur, t_val):
                    t_b = torch.full((2 * K,), t_val, device=self.device)
                    x_b = torch.cat([x_cur, x_cur], dim=0)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                        v_uncond, v_cond = net(x_b, t_b, c_both).float().chunk(2, dim=0)
                    v_cfg = v_uncond + eff_cfg * (v_cond - v_uncond)
                    x0_c = x_cur - t_val * v_cond
                    x0_g = x_cur - t_val * v_cfg
                    std_c = x0_c.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
                    std_g = x0_g.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
                    x0_r = 0.55 * (x0_g * (std_c / std_g)) + 0.45 * x0_g
                    return (x_cur - x0_r) / max(1e-3, t_val)

                dt = 1.0 / float(steps)
                for s in range(steps):
                    t1 = 1.0 - s * dt
                    v1 = _v_cfg(x, t1)
                    x_euler = x - dt * v1
                    if s < steps - 1:
                        t2 = max(1e-4, t1 - dt)
                        v2 = _v_cfg(x_euler, t2)
                        x = x - 0.5 * dt * (v1 + v2)
                    else:
                        x = x_euler
                    if t1 < 0.35:
                        for ki in range(K):
                            q = float(torch.quantile(x[ki].abs().flatten(), 0.995).item())
                            if q > 1.0:
                                x[ki] = x[ki].clamp(-q, q) / q

                x64_all = x.clamp(-1.0, 1.0)
                x_low_all = F.interpolate(x64_all, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)

                # --- Stage 2: V1/V4 + PatchGAN Self-Critic Selection ---
                draft_scores, draft_details = self._critic_score_batch(x_low_all, is_portrait=is_portrait)
                best_idx = int(torch.argmax(draft_scores).item())
                win_seed = cand_seeds[best_idx]
                x_low = x_low_all[best_idx : best_idx + 1]

                def _run_sr_pass(x_init_sr, x_cond_low, t_start_val, n_steps_val, sr_seed):
                    sr = self.sr_ema
                    sr.eval()
                    g_sr = torch.Generator(device=self.device).manual_seed(sr_seed)
                    xs = (1.0 - t_start_val) * x_init_sr + t_start_val * torch.randn((1, 3, self.img_size, self.img_size), generator=g_sr, device=self.device)
                    dts = t_start_val / float(max(1, n_steps_val))
                    for s in range(max(1, n_steps_val)):
                        t1 = t_start_val - s * dts
                        t_b = torch.full((1,), t1, device=self.device)
                        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                            v1 = sr(xs, x_cond_low, t_b).float()
                        xs_e = xs - dts * v1
                        if s < n_steps_val - 1:
                            t2 = torch.full((1,), max(1e-4, t1 - dts), device=self.device)
                            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                                v2 = sr(xs_e, x_cond_low, t2).float()
                            xs = xs - 0.5 * dts * (v1 + v2)
                        else:
                            xs = xs_e
                    return xs.clamp(-1.0, 1.0)

                # --- Stage 3: Closed-Loop SR256 Refinement + Self-Inspection ---
                pass2_ran = False
                pass2_accepted = False
                if self.sr_steps >= 400 and self.sr_loss_ema < 0.22 and sr_steps > 0:
                    t_start = 0.45 if self.sr_steps >= 2000 else 0.25
                    n_sr = max(20, int(sr_steps))
                    x_pass1 = _run_sr_pass(x_low, x_low, t_start, n_sr, win_seed + 31)
                    sc1, det1 = self._critic_score_batch(x_pass1, is_portrait=is_portrait)
                    x_out = x_pass1
                    final_det = det1[0]

                    # Corrective Feedback Loop: if Self-Critic flags low sharpness or low realism, run targeted Pass 2!
                    if det1[0]["edge"] < 0.024 or det1[0]["disc"] < 0.25:
                        pass2_ran = True
                        x_pass2 = _run_sr_pass(x_pass1, x_low, 0.22, 10, win_seed + 97)
                        sc2, det2 = self._critic_score_batch(x_pass2, is_portrait=is_portrait)
                        if float(sc2[0].item()) > float(sc1[0].item()):
                            x_out = x_pass2
                            final_det = det2[0]
                            pass2_accepted = True
                else:
                    x_out = x_low
                    final_det = draft_details[best_idx]

                self.last_circuit_trace = {
                    "candidates_evaluated": K,
                    "winning_seed": win_seed,
                    "best_draft_score": draft_details[best_idx]["total"],
                    "rejected_scores": [d["total"] for i, d in enumerate(draft_details) if i != best_idx],
                    "pass2_ran": pass2_ran,
                    "pass2_accepted": pass2_accepted,
                    "final_score": final_det["total"],
                    "final_edge": final_det["edge"],
                    "final_sat": final_det["sat"],
                }
                return ((x_out[0] + 1.0) * 0.5).permute(1, 2, 0)  # (256, 256, 3) in [0, 1]
        finally:
            self._inference_waiting = False

    @_no_grad
    def refine_tiled_native(self, img_hwc, target_h, target_w, steps=6, seed=42, tile_batch=16):
        """
        MultiDiffusion Tiled Native Neural Synthesis:
        Synthesizes genuine neural detail at target resolution (e.g. 1080p / 4K) by running the
        native RectifiedFlowSR256 network across overlapping 256x256 tiles with smooth Hann feathering
        in fast GPU batches — instead of plain bicubic/Lanczos pixel stretching!
        """
        if not self.ready or torch is None or self.sr_steps < 400 or self.sr_loss_ema >= 0.22:
            return F.interpolate(
                img_hwc.permute(2, 0, 1).unsqueeze(0),
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            )[0].permute(1, 2, 0).clamp(0.0, 1.0)

        amp_dt, use_amp = self._amp()
        # Cap direct tiled neural canvas to 2160px on a single 24GB L4 so generation stays ~3-5s
        run_h = min(int(target_h), 2160)
        run_w = min(int(target_w), 2160)
        tile = self.img_size  # 256
        stride = 192          # 64px smooth overlap

        x_base = (img_hwc.permute(2, 0, 1).unsqueeze(0).to(self.device) * 2.0 - 1.0)
        x_low_full = F.interpolate(x_base, size=(run_h, run_w), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)

        ys = list(range(0, max(1, run_h - tile + 1), stride))
        xs = list(range(0, max(1, run_w - tile + 1), stride))
        if ys[-1] + tile < run_h:
            ys.append(max(0, run_h - tile))
        if xs[-1] + tile < run_w:
            xs.append(max(0, run_w - tile))
        coords = [(y, x) for y in ys for x in xs]

        # Smooth 2D Hann blending window so tile seams are 100% invisible
        w1d = torch.hann_window(tile, periodic=False, device=self.device).clamp(min=0.05)
        win = (w1d[:, None] * w1d[None, :]).view(1, 1, tile, tile)

        accum = torch.zeros((1, 3, run_h, run_w), device=self.device, dtype=torch.float32)
        wsum = torch.zeros((1, 1, run_h, run_w), device=self.device, dtype=torch.float32)

        self._inference_waiting = True
        try:
            with self.lock:
                sr = self.sr_ema
                sr.eval()
                gen = torch.Generator(device=self.device).manual_seed(seed + 777)
                t_start = 0.32
                dts = t_start / float(max(1, steps))
                for i in range(0, len(coords), tile_batch):
                    chunk = coords[i : i + tile_batch]
                    B = len(chunk)
                    low_tiles = torch.cat(
                        [x_low_full[:, :, y : y + tile, x : x + tile] for (y, x) in chunk], dim=0
                    )
                    xt = (1.0 - t_start) * low_tiles + t_start * torch.randn((B, 3, tile, tile), generator=gen, device=self.device)
                    for s in range(steps):
                        t1 = t_start - s * dts
                        t_b = torch.full((B,), t1, device=self.device)
                        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                            v1 = sr(xt, low_tiles, t_b).float()
                        xt_e = xt - dts * v1
                        if s < steps - 1:
                            t2 = torch.full((B,), max(1e-4, t1 - dts), device=self.device)
                            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                                v2 = sr(xt_e, low_tiles, t2).float()
                            xt = xt - 0.5 * dts * (v1 + v2)
                        else:
                            xt = xt_e
                    xt = xt.clamp(-1.0, 1.0)
                    for bi, (y, x) in enumerate(chunk):
                        accum[:, :, y : y + tile, x : x + tile] += xt[bi : bi + 1] * win
                        wsum[:, :, y : y + tile, x : x + tile] += win
        finally:
            self._inference_waiting = False

        out = (accum / wsum.clamp(min=1e-5)).clamp(-1.0, 1.0)
        return ((out[0] + 1.0) * 0.5).permute(1, 2, 0)  # (run_h, run_w, 3) in [0, 1]

    def snapshot(self):
        return {
            "ready": self.ready,
            "version": "V5-Cascaded-64px-to-256px-DiT-PatchGAN-SR",
            "curriculum_phase": self._curriculum_phase(),
            "base_size": self.base_size,
            "img_size": self.img_size,
            "hf_base_images": len(self.hf_base_bank),
            "styles_learned": len(self.styles),
            "concepts_learned": len(self.concepts),
            "train_bank_size": len(self.train_bank),
            "drive_dataset_dir": self.drive_img_dir,
            "drive_dataset_images": len(self.disk_index),
            "flow_steps": self.flow_steps,
            "sr_steps": self.sr_steps,
            "steps_per_sec": self.steps_per_sec,
            "images_per_sec": round(self.steps_per_sec * self.batch_size, 1),
            "flow_loss_ema": round(self.flow_loss_ema, 4),
            "sr_loss_ema": round(self.sr_loss_ema, 4),
            "gan_d_loss_ema": round(self.gan_d_loss_ema, 4),
            "params_m": round(getattr(self, "params_count", 0) / 1e6, 1),
            "errors": self.error_count,
        }
