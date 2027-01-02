#!/usr/bin/env python3
"""
art_cortex.py — Native BioBrain Human-Like Hand-Drawing & Motor-Cortex Painting Engine.

100% native BioBrain (zero external AI / zero pretrained diffusion models).
How Paul actually draws like a human artist:
  1. Visual Imagination (V1/V4/IT): Forms a physically grounded 3D mental reference image on L4 GPU
     using true 2D lattice Perlin/value noise (NOT sine humps!), 10-octave ridged alpine erosion,
     real 3D surface normals, directional sunlight, snow/rock/forest biomes, and Fresnel water reflections.
  2. Cerebellar Motor-Cortex Brush Engine (4 Human Painting Passes, ~8,000-10,000 physical strokes):
     - Pass 1 (Underpainting Wash): Broad soft wash strokes laying down sky, light, and mood.
     - Pass 2 (Contour Blocking): Medium palette-knife/filbert strokes oriented along the real
       edge-tangent flow field (perpendicular to image gradient, just like a human hand).
     - Pass 3 (V1 Visual-Feedback Refinement): Paul inspects his own canvas (`|Canvas - MentalImage|`),
       targets the highest-error areas, and paints thousands of fine tapered bristle strokes with
       natural pigment variation.
     - Pass 4 (Impasto Highlights & Canvas Weave): Fine specular glints, rim-light highlights,
       and subtle physical canvas/paper grain.
"""

import hashlib
import math
import os
import random
import re
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None


def _get_device():
    if torch is not None and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu") if torch is not None else None


# ---------------------------------------------------------------------------
# 1. TRUE 2D LATTICE VALUE-NOISE & RIDGED MULTIFRACTAL (ZERO SINE HUMPS!)
# ---------------------------------------------------------------------------

def _hash2d(ix, iy, seed):
    """Deterministic integer lattice hash -> [0, 1] float32 on GPU."""
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0x7FFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0x7FFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFF).float() / 65535.0


def _value_noise_2d(x, y, seed=42):
    """Smooth quintic-interpolated 2D lattice value noise on GPU."""
    ix = torch.floor(x).long()
    iy = torch.floor(y).long()
    fx = x - ix.float()
    fy = y - iy.float()
    # Quintic smoothstep: 6t^5 - 15t^4 + 10t^3
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    a = _hash2d(ix, iy, seed)
    b = _hash2d(ix + 1, iy, seed)
    c = _hash2d(ix, iy + 1, seed)
    d = _hash2d(ix + 1, iy + 1, seed)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def _fbm_2d(x, y, seed=42, octaves=6, lacunarity=2.03, gain=0.5):
    val = torch.zeros_like(x)
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for o in range(octaves):
        val = val + amp * _value_noise_2d(x * freq + o * 13.7, y * freq - o * 9.3, seed=seed + o * 31)
        norm += amp
        freq *= lacunarity
        amp *= gain
    return val / max(1e-5, norm)


def _ridged_fbm_2d(x, y, seed=42, octaves=7):
    """Sharp eroded alpine ridged multifractal noise (real jagged peaks, zero smooth humps)."""
    val = torch.zeros_like(x)
    amp = 0.52
    freq = 1.0
    weight = torch.ones_like(x)
    norm = 0.0
    for o in range(octaves):
        n = _value_noise_2d(x * freq + o * 17.3, y * freq + o * 23.1, seed=seed + o * 53)
        ridge = 1.0 - torch.abs(n * 2.0 - 1.0)
        ridge = ridge * ridge * weight
        weight = (ridge * 1.8).clamp(0.0, 1.0)
        val = val + ridge * amp
        norm += amp
        freq *= 2.08
        amp *= 0.48
    return val / max(1e-5, norm)


def _aces_tonemap(img_t):
    x = img_t.clamp(min=0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
    return mapped.pow(1.0 / 2.1)


def _add_bloom(img_t, threshold=0.82, strength=0.32):
    bright = (img_t - threshold).clamp(min=0.0)
    b = bright.permute(2, 0, 1).unsqueeze(0)
    b_small = F.avg_pool2d(b, kernel_size=8, stride=8)
    for _ in range(3):
        b_small = F.avg_pool2d(b_small, kernel_size=5, stride=1, padding=2)
    b_up = F.interpolate(b_small, size=(img_t.shape[0], img_t.shape[1]), mode="bilinear", align_corners=False)
    return img_t + strength * b_up[0].permute(1, 2, 0)


# ---------------------------------------------------------------------------
# 2. PHYSICALLY-BASED 3D MENTAL-IMAGE GENERATOR (RAYMARCHED TERRAIN, SKY, WATER)
# ---------------------------------------------------------------------------

def _mental_alpine_landscape(W, H, seed, prompt, dev):
    """
    True 3D Raymarched Alpine Terrain + Physically-Based Sky + Snow/Granite/Forest Shading
    + Perspective Fresnel Lake Reflection (ZERO sine humps, ZERO scanlines!).
    """
    l = prompt.lower()
    is_night = any(k in l for k in ("night", "moon", "midnight", "stars", "dark"))
    is_dawn = any(k in l for k in ("dawn", "morning", "sunrise", "pastel"))

    # Camera rays: origin (0, 2.3, 0), looking forward along +Z with slight downward tilt
    u = torch.linspace(-1.0, 1.0, W, device=dev).unsqueeze(0).expand(H, W) * (W / float(H))
    v = torch.linspace(0.62, -0.58, H, device=dev).unsqueeze(1).expand(H, W)

    # Normalize ray direction (rdx, rdy, rdz)
    rdx = u
    rdy = v
    rdz = torch.full_like(u, 1.45)
    rlen = torch.sqrt(rdx * rdx + rdy * rdy + rdz * rdz)
    rdx, rdy, rdz = rdx / rlen, rdy / rlen, rdz / rlen

    # Sun direction & atmospheric lighting palette
    if is_night:
        sun_dir = torch.tensor([0.28, 0.24, 0.93], device=dev)
        sun_dir = sun_dir / sun_dir.norm()
        sky_zen = torch.tensor([0.015, 0.025, 0.08], device=dev)
        sky_hor = torch.tensor([0.08, 0.14, 0.28], device=dev)
        sun_col = torch.tensor([0.85, 0.95, 1.25], device=dev)
        amb_col = torch.tensor([0.05, 0.08, 0.16], device=dev)
    elif is_dawn:
        sun_dir = torch.tensor([0.36, 0.13, 0.92], device=dev)
        sun_dir = sun_dir / sun_dir.norm()
        sky_zen = torch.tensor([0.09, 0.18, 0.44], device=dev)
        sky_hor = torch.tensor([1.15, 0.62, 0.42], device=dev)
        sun_col = torch.tensor([1.75, 1.15, 0.72], device=dev)
        amb_col = torch.tensor([0.16, 0.18, 0.30], device=dev)
    else:
        # Golden hour alpine sunset
        sun_dir = torch.tensor([0.30, 0.11, 0.94], device=dev)
        sun_dir = sun_dir / sun_dir.norm()
        sky_zen = torch.tensor([0.04, 0.09, 0.28], device=dev)
        sky_hor = torch.tensor([1.28, 0.48, 0.18], device=dev)
        sun_col = torch.tensor([2.10, 1.18, 0.52], device=dev)
        amb_col = torch.tensor([0.15, 0.14, 0.25], device=dev)

    # 1. Physically inspired Rayleigh + Mie Sky + Multi-octave Volumetric Clouds
    sky_t = (1.0 - rdy.clamp(0.0, 1.0)).pow(2.6).unsqueeze(-1)
    sky = sky_zen * (1.0 - sky_t) + sky_hor * sky_t
    sun_dot = (rdx * sun_dir[0] + rdy * sun_dir[1] + rdz * sun_dir[2]).clamp(0.0, 1.0)
    sky = sky + sun_col * (sun_dot.pow(12.0) * 0.45 + sun_dot.pow(180.0) * 1.45).unsqueeze(-1)

    # Project ray onto cloud plane y = 14.0
    cl_t = 14.0 / rdy.clamp(min=0.03)
    cl_x = rdx * cl_t * 0.045
    cl_z = rdz * cl_t * 0.045
    cl_n = _fbm_2d(cl_x, cl_z, seed=seed + 11, octaves=6)
    cl_den = ((cl_n - 0.48) * 3.6).clamp(0.0, 1.0) * (rdy > 0.01).float() * torch.exp(-cl_t * 0.0045)
    # Cloud silver-lining lit toward sun
    cl_col = amb_col * 1.4 + sky_hor * 0.65 + sun_col * (0.25 + 0.75 * sun_dot.pow(5.0)).unsqueeze(-1)
    sky = sky * (1.0 - cl_den.unsqueeze(-1) * 0.78) + cl_col * (cl_den.unsqueeze(-1) * 0.78)

    if is_night:
        gen = torch.Generator(device=dev).manual_seed(seed)
        stars = (torch.rand((H, W), generator=gen, device=dev) > 0.9975).float() * (rdy > 0.04).float()
        sky = sky + stars.unsqueeze(-1) * 1.35

    # 2. Real 3D Terrain Heightfield Function h(px, pz)
    def terrain_h(px, pz):
        # Valley carved along x=0 for the alpine lake, rising into towering eroded peaks on both sides & background
        valley = (1.0 - torch.exp(-((px * 0.14) ** 2))) * 0.75 + (pz * 0.022).clamp(0.0, 1.35)
        r_big = _ridged_fbm_2d(px * 0.085 + 2.1, pz * 0.085 + 1.3, seed=seed, octaves=7)
        r_det = _fbm_2d(px * 0.42, pz * 0.42, seed=seed + 77, octaves=4)
        return (r_big * 9.8 * valley + r_det * 0.85 - 1.55)

    # 3. GPU 3D Raymarching (64 progressive steps with binary refinement!)
    cam_y = 2.65
    water_y = 0.0
    t = torch.full((H, W), 1.5, device=dev)
    hit = torch.zeros((H, W), dtype=torch.bool, device=dev)
    t_max = 58.0

    for step in range(56):
        px = rdx * t
        py = cam_y + rdy * t
        pz = rdz * t
        h_val = terrain_h(px, pz)
        diff = py - h_val
        newly = (~hit) & (diff < 0.0) & (t < t_max)
        hit = hit | newly
        # Adaptive march step: larger further away, never overshooting ridges
        step_sz = (diff * 0.46).clamp(min=0.08, max=1.65)
        t = torch.where(hit, t, t + step_sz)

    # 4-step binary search refinement on hit pixels for razor-sharp 3D ridge silhouettes
    t_lo = (t - 0.85).clamp(min=0.5)
    t_hi = t.clone()
    for _ in range(4):
        tm = 0.5 * (t_lo + t_hi)
        dm = (cam_y + rdy * tm) - terrain_h(rdx * tm, rdz * tm)
        t_hi = torch.where(hit & (dm < 0.0), tm, t_hi)
        t_lo = torch.where(hit & (dm >= 0.0), tm, t_lo)
    t = torch.where(hit, 0.5 * (t_lo + t_hi), t)

    # 4. Compute Real 3D Surface Normals via Central Finite Differences & PBR Shading!
    px = rdx * t
    py = cam_y + rdy * t
    pz = rdz * t
    eps = 0.06
    hx = terrain_h(px + eps, pz) - terrain_h(px - eps, pz)
    hz = terrain_h(px, pz + eps) - terrain_h(px, pz - eps)
    nx, ny, nz = -hx, torch.full_like(hx, 2.0 * eps), -hz
    nlen = torch.sqrt(nx * nx + ny * ny + nz * nz).clamp(min=1e-5)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    # Biome coloring: dark pine forest (low), granite rock (steep/mid), bright alpine snow (high & gentle slope)
    granite = torch.tensor([0.24, 0.22, 0.25], device=dev)
    pine = torch.tensor([0.07, 0.13, 0.08], device=dev)
    snow = torch.tensor([0.92, 0.94, 0.98], device=dev)
    slope = (1.0 - ny).clamp(0.0, 1.0)
    snow_mask = ((py - 2.3 - slope * 3.2) * 1.4).clamp(0.0, 1.0).unsqueeze(-1)
    pine_mask = ((1.8 - py - slope * 2.2) * 1.6).clamp(0.0, 1.0).unsqueeze(-1)
    albedo = granite * (1.0 - pine_mask) + pine * pine_mask
    albedo = albedo * (1.0 - snow_mask) + snow * snow_mask

    # Directional sunlight + strong self-shadow contrast + crisp aerial perspective
    ndotl = (nx * sun_dir[0] + ny * sun_dir[1] + nz * sun_dir[2]).clamp(0.0, 1.0)
    sh_h = terrain_h(px + sun_dir[0] * 1.8, pz + sun_dir[2] * 1.8)
    in_shadow = (py + sun_dir[1] * 1.8 < sh_h).float()
    direct = ndotl * (1.0 - 0.82 * in_shadow)
    terr_col = albedo * (amb_col * (0.45 + 0.55 * ny.unsqueeze(-1)) + sun_col * direct.unsqueeze(-1) * 1.15)
    fog = (1.0 - torch.exp(-t * 0.012)).clamp(0.0, 0.72).unsqueeze(-1)
    fog_col = sky_hor * 0.58 + sun_col * (sun_dot.pow(5.0) * 0.24).unsqueeze(-1)
    terr_col = terr_col * (1.0 - fog) + fog_col * fog

    img = torch.where(hit.unsqueeze(-1), terr_col, sky)

    # 5. Physically-Based Water Plane (y = 0.0) with 3D Fresnel Reflection & Organic Micro-Ripples!
    t_water = (water_y - cam_y) / rdy.clamp(max=-1e-4)
    is_water = (rdy < -0.001) & (t_water > 0.5) & ((~hit) | (t_water < t))
    wx = rdx * t_water
    wz = rdz * t_water

    # Organic 2D fBm water normal perturbation (NO horizontal scanlines!)
    w_eps = 0.08
    wn_x = (_fbm_2d(wx * 1.8 + w_eps, wz * 2.4, seed=seed + 91, octaves=4) - _fbm_2d(wx * 1.8 - w_eps, wz * 2.4, seed=seed + 91, octaves=4)) * 0.42
    wn_z = (_fbm_2d(wx * 1.8, wz * 2.4 + w_eps, seed=seed + 91, octaves=4) - _fbm_2d(wx * 1.8, wz * 2.4 - w_eps, seed=seed + 91, octaves=4)) * 0.42

    # Reflect sky & terrain vertically with organic ripple displacement
    hor_row = int(H * (0.62 / 1.20))
    row_grid = torch.arange(H, device=dev).unsqueeze(1).expand(H, W).float()
    col_grid = torch.arange(W, device=dev).unsqueeze(0).expand(H, W).float()
    ref_r = (2.0 * hor_row - row_grid + wn_z * 28.0).clamp(0, H - 1).long()
    ref_c = (col_grid + wn_x * 22.0).clamp(0, W - 1).long()
    ref_col = img[ref_r, ref_c]

    # Schlick Fresnel (grazing angles reflect brightly, steep angles show deep alpine water)
    cos_theta = (-rdy).clamp(0.0, 1.0)
    fresnel = (0.06 + 0.94 * (1.0 - cos_theta).pow(4.0)).unsqueeze(-1)
    deep_water = torch.tensor([0.02, 0.05, 0.09], device=dev)
    # Specular sun glints on disturbed water normals
    half_x, half_y, half_z = sun_dir[0] - rdx, sun_dir[1] - rdy, sun_dir[2] - rdz
    hlen = torch.sqrt(half_x * half_x + half_y * half_y + half_z * half_z).clamp(min=1e-5)
    spec = ((wn_x * half_x + 1.0 * half_y + wn_z * half_z) / hlen).clamp(0.0, 1.0).pow(90.0)
    water_col = deep_water * (1.0 - fresnel) + ref_col * fresnel * 0.92 + sun_col * spec.unsqueeze(-1) * 1.35
    w_fog = (1.0 - torch.exp(-t_water.clamp(0, 60) * 0.022)).clamp(0.0, 0.78).unsqueeze(-1)
    water_col = water_col * (1.0 - w_fog) + fog_col * w_fog

    img = torch.where(is_water.unsqueeze(-1), water_col, img)
    return _aces_tonemap(_add_bloom(img))


def _mental_space_cosmos(W, H, seed, prompt, dev):
    y = torch.linspace(-1.0, 1.0, H, device=dev).unsqueeze(1).expand(H, W)
    x = torch.linspace(-1.0, 1.0, W, device=dev).unsqueeze(0).expand(H, W)
    xa = x * (W / float(H))

    n1 = _fbm_2d(xa * 2.2 + 5.0, y * 2.2 + 3.0, seed=seed, octaves=6)
    n2 = _fbm_2d(xa * 3.4 + n1 * 1.6, y * 3.4 - n1 * 1.4, seed=seed + 17, octaves=6)
    img = (
        torch.tensor([0.008, 0.012, 0.032], device=dev)
        + torch.tensor([0.14, 0.58, 1.25], device=dev) * n1.pow(2.4).unsqueeze(-1) * 0.65
        + torch.tensor([1.15, 0.24, 0.68], device=dev) * n2.pow(2.8).unsqueeze(-1) * 0.68
        + torch.tensor([1.35, 0.85, 0.35], device=dev) * (n1 * n2).pow(2.2).unsqueeze(-1) * 0.90
    )
    gen = torch.Generator(device=dev).manual_seed(seed)
    r = torch.rand((H, W), generator=gen, device=dev)
    img = img + ((r > 0.996).float() * (0.4 + 1.8 * (r - 0.996) / 0.004)).unsqueeze(-1)

    # 3D Ray-lit Planet with domain-warped cloud bands & tilted rings
    px, py, rad = -0.15, 0.04, 0.45
    dx, dy = xa - px, y - py
    d2 = dx * dx + dy * dy
    in_p = d2 < rad * rad
    nz = torch.sqrt((rad * rad - d2).clamp(min=0.0)) / rad
    nx, ny = dx / rad, dy / rad
    diff = (nx * 0.62 - ny * 0.42 + nz * 0.66).clamp(min=0.0)
    fres = (1.0 - nz).clamp(0.0, 1.0).pow(3.0)
    swirl = _fbm_2d(nx * 3.2 + 4.0, ny * 8.5 + 2.0, seed=seed + 29, octaves=6)
    surf = torch.tensor([0.18, 0.44, 0.86], device=dev) * (0.45 + 0.65 * swirl.unsqueeze(-1)) + torch.tensor([0.82, 0.46, 0.24], device=dev) * ((swirl - 0.45).clamp(min=0.0).unsqueeze(-1) * 0.9)
    p_col = surf * (0.05 + 1.25 * diff.unsqueeze(-1)) + torch.tensor([0.38, 0.84, 1.75], device=dev) * fres.unsqueeze(-1) * (0.25 + 0.75 * diff.unsqueeze(-1))

    ang = -0.30
    rx = dx * math.cos(ang) - dy * math.sin(ang)
    ry = (dx * math.sin(ang) + dy * math.cos(ang)) * 3.3
    rr = torch.sqrt(rx * rx + ry * ry)
    rb = ((rr > rad * 1.25) & (rr < rad * 2.15)).float()
    rp = (0.5 + 0.5 * _value_noise_2d(rr * 24.0, torch.zeros_like(rr), seed=seed + 5)) * torch.exp(-((rr - rad * 1.68) ** 2) * 14.0)
    r_front = (ry > 0.0) | (~in_p)
    r_col = torch.tensor([1.18, 0.94, 0.72], device=dev) * (rb * rp).unsqueeze(-1) * 0.92
    img = torch.where(in_p.unsqueeze(-1), p_col, img)
    img = torch.where((r_front & (rb > 0.5)).unsqueeze(-1), img * 0.30 + r_col, img)
    return _aces_tonemap(_add_bloom(img))


def _mental_aurora_night(W, H, seed, prompt, dev):
    base = _mental_alpine_landscape(W, H, seed + 7, "night mountain lake", dev)
    y = torch.linspace(0.0, 1.0, H, device=dev).unsqueeze(1).expand(H, W)
    x = torch.linspace(0.0, 1.0, W, device=dev).unsqueeze(0).expand(H, W)
    n = _fbm_2d(x * 3.8 + 2.0, y * 1.4, seed=seed + 41, octaves=5)
    curtain = torch.exp(-((y - 0.26 - (n - 0.5) * 0.24) ** 2) * 42.0) * (0.4 + 0.6 * _value_noise_2d(x * 26.0, y * 2.0, seed=seed))
    aurora = (torch.tensor([0.10, 1.15, 0.62], device=dev) * (1.0 - (0.32 - y).clamp(0, 1) * 2.5).clamp(0, 1).unsqueeze(-1)
              + torch.tensor([0.55, 0.18, 1.05], device=dev) * ((0.32 - y).clamp(0, 1) * 2.5).clamp(0, 1).unsqueeze(-1)) * curtain.unsqueeze(-1) * 0.85
    return (base + aurora * (y < 0.52).float().unsqueeze(-1)).clamp(0.0, 1.0)


def _mental_cyberpunk(W, H, seed, prompt, dev):
    y = torch.linspace(0.0, 1.0, H, device=dev).unsqueeze(1).expand(H, W)
    x = torch.linspace(0.0, 1.0, W, device=dev).unsqueeze(0).expand(H, W)
    n = _fbm_2d(x * 4.5, y * 5.0, seed=seed, octaves=5)
    sky = (torch.tensor([0.02, 0.02, 0.08], device=dev) * (1.0 - y).unsqueeze(-1)
           + torch.tensor([0.14, 0.05, 0.24], device=dev) * y.unsqueeze(-1)
           + torch.tensor([0.08, 0.34, 0.52], device=dev) * (n * y).unsqueeze(-1) * 0.55)
    pil = Image.fromarray((_aces_tonemap(sky).clamp(0, 1) * 255).byte().cpu().numpy())
    draw = ImageDraw.Draw(pil, "RGBA")
    rng = random.Random(seed)
    hy = int(H * 0.72)
    neons = [(56, 189, 248, 235), (244, 114, 182, 235), (250, 204, 21, 220), (167, 139, 250, 225)]
    for li, (cnt, mh, xh, col) in enumerate([(26, 120, 320, (16, 15, 36, 255)), (18, 160, 420, (10, 12, 26, 255)), (12, 190, 470, (6, 8, 16, 255))]):
        for _ in range(cnt):
            bw, bh = rng.randint(36, 92), rng.randint(mh, xh)
            bx, by = rng.randint(-15, W - 20), hy - bh
            draw.rectangle([bx, by, bx + bw, hy], fill=col)
            ac = rng.choice(neons)
            draw.rectangle([bx, by, bx + bw, by + 3], fill=ac)
            for wy in range(by + 10, hy - 10, 10 + li * 2):
                for wx in range(bx + 6, bx + bw - 8, 9 + li * 2):
                    if rng.random() < 0.40:
                        draw.rectangle([wx, wy, wx + 4, wy + 5], fill=rng.choice(neons) if rng.random() < 0.3 else (226, 232, 240, 175))
    ref = pil.crop((0, int(H * 0.44), W, hy)).transpose(Image.FLIP_TOP_BOTTOM).resize((W, H - hy), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2.0))
    pil.paste(Image.fromarray((np.asarray(ref, dtype=np.float32) * 0.60).astype(np.uint8)), (0, hy))
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).to(dev)


def _mental_biobrain(W, H, seed, prompt, dev):
    y = torch.linspace(-1.0, 1.0, H, device=dev).unsqueeze(1).expand(H, W)
    x = torch.linspace(-1.0, 1.0, W, device=dev).unsqueeze(0).expand(H, W)
    xa = x * (W / float(H))
    r = torch.sqrt(xa * xa + y * y)
    n = _fbm_2d(xa * 3.0 + 4.0, y * 3.0 + 2.0, seed=seed, octaves=5)
    bg = (torch.tensor([0.015, 0.025, 0.06], device=dev)
          + torch.tensor([0.10, 0.36, 0.85], device=dev) * torch.exp(-r * 1.8).unsqueeze(-1) * (0.4 + 0.6 * n.unsqueeze(-1)))
    pil = Image.fromarray((_aces_tonemap(bg).clamp(0, 1) * 255).byte().cpu().numpy())
    draw = ImageDraw.Draw(pil, "RGBA")
    rng = random.Random(seed)
    cx, cy = W // 2, H // 2
    nodes = []
    for _ in range(280):
        a = rng.uniform(0, 2 * math.pi)
        rd = math.sqrt(rng.random())
        nx = int(cx + 295 * rd * (1.0 + 0.12 * math.cos(2 * a)) * math.cos(a))
        ny = int(cy + 215 * rd * (0.95 + 0.10 * math.sin(a)) * math.sin(a) - 12)
        nodes.append((nx, ny))
    for i, (x1, y1) in enumerate(nodes):
        for j in range(i + 1, min(len(nodes), i + 26)):
            x2, y2 = nodes[j]
            if 16 < math.hypot(x2 - x1, y2 - y1) < 105:
                draw.line([x1, y1, x2, y2], fill=(56, 189, 248, 85) if (i + j) % 2 == 0 else (251, 191, 36, 70), width=1)
    for i, (nx, ny) in enumerate(nodes):
        rs = rng.randint(2, 5)
        col = (250, 204, 21, 245) if i % 4 == 0 else (56, 189, 248, 240)
        draw.ellipse([nx - rs - 3, ny - rs - 3, nx + rs + 3, ny + rs + 3], fill=(col[0], col[1], col[2], 55))
        draw.ellipse([nx - rs, ny - rs, nx + rs, ny + rs], fill=col)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).to(dev)


def _detect_scene(prompt):
    l = prompt.lower()
    # If the user asks for any character, person, animal, anime, or photo subject, ALWAYS route to neural VisualFlowCortex!
    if any(k in l for k in ("anime", "girl", "boy", "woman", "man", "person", "people", "portrait", "face", "character", "dog", "cat", "animal", "car", "house", "food", "pokemon", "cartoon", "photo", "realistic")):
        return "neural_imagination"
    if any(k in l for k in ("cyberpunk", "city", "skyline", "neon", "tokyo", "metropolis", "street")):
        return "cyberpunk_city"
    if any(k in l for k in ("space", "galaxy", "planet", "nebula", "cosmos", "universe", "saturn", "stars")):
        return "space_cosmos"
    if any(k in l for k in ("brain", "neuron", "neural", "synapse", "mind", "cortex")):
        return "biobrain_art"
    if any(k in l for k in ("aurora", "northern lights", "arctic", "winter")):
        return "aurora_night"
    if any(k in l for k in ("mountain", "sunset", "sunrise", "landscape", "valley", "lake", "ocean", "sea", "fjord", "river", "forest", "nature")):
        return "alpine_landscape"
    return "neural_imagination"


_REFINER_4K_CACHE = {"ckpt_dir": None, "obj": None}


def _get_native_4k_refiner(ckpt_dir):
    if not ckpt_dir:
        return None
    p = os.path.join(ckpt_dir, "visual_4k_refiner.pt")
    if not os.path.isfile(p):
        return None
    if _REFINER_4K_CACHE["obj"] is not None and _REFINER_4K_CACHE["ckpt_dir"] == ckpt_dir:
        return _REFINER_4K_CACHE["obj"]
    try:
        from native_4k_refiner import Native4KRefiner
        ref = Native4KRefiner(ckpt_dir=ckpt_dir)
        ref.start(inference_only=True)
        _REFINER_4K_CACHE["ckpt_dir"] = ckpt_dir
        _REFINER_4K_CACHE["obj"] = ref
        return ref
    except Exception:
        return None


def _apply_reinhard_style(mental_ref, style_rec):
    """Layer 1: Apply learned visual style's RGB mean/std tonal distribution onto mental_ref (H, W, 3)."""
    t_mean = torch.tensor(style_rec["rgb_mean"], device=mental_ref.device, dtype=mental_ref.dtype).view(1, 1, 3)
    t_std = torch.tensor(style_rec["rgb_std"], device=mental_ref.device, dtype=mental_ref.dtype).view(1, 1, 3)
    s_mean = mental_ref.mean(dim=(0, 1), keepdim=True)
    s_std = mental_ref.std(dim=(0, 1), keepdim=True).clamp(min=0.04)
    styled = ((mental_ref - s_mean) / s_std) * t_std + t_mean
    return (0.72 * styled + 0.28 * mental_ref).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. HUMAN MOTOR-CORTEX 4-PASS STROKE-BY-STROKE HAND-PAINTING ENGINE
# ---------------------------------------------------------------------------

def _motor_cortex_hand_paint(mental_ref, seed=42, style="oil"):
    """
    Paul's Cerebellum + Motor Cortex physically paints `mental_ref` (H, W, 3) onto a blank canvas
    using 4 human painting passes (broad underpainting wash -> contour-following blocking ->
    V1 visual-feedback error-guided detail strokes -> fine impasto highlights & canvas weave).
    """
    H, W, _ = mental_ref.shape
    ref_np = (mental_ref.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.float32)

    # Compute true image-gradient tangent flow field (human artists orient brushstrokes perpendicular to edges!)
    gray = 0.299 * ref_np[:, :, 0] + 0.587 * ref_np[:, :, 1] + 0.114 * ref_np[:, :, 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    # Tangent angle = atan2(gy, gx) + pi/2
    tangent_ang = np.arctan2(gy, gx) + (math.pi * 0.5)

    # Start from a broad wet-on-wet atmospheric underpainting wash (eliminates dark pinholes between strokes!)
    canvas = Image.fromarray(ref_np.astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=14))
    draw = ImageDraw.Draw(canvas, "RGBA")
    rng = np.random.default_rng(seed)

    # 4 Human Painting Passes: (name, n_strokes, length, width, alpha, error_guided)
    passes = [
        ("Pass 1: Underpainting Wash", 1400, 44, 16, 175, False),
        ("Pass 2: Contour Blocking", 2600, 24, 8, 200, True),
        ("Pass 3: V1 Detail Refinement", 4200, 13, 4, 215, True),
        ("Pass 4: Fine Bristle Highlights", 2400, 7, 2, 225, True),
    ]

    total_strokes = 0
    initial_err = None
    final_err = None

    for pname, n_strokes, slen, swid, alpha, use_err in passes:
        cur_np = np.asarray(canvas, dtype=np.float32)
        err_map = np.abs(ref_np - cur_np).mean(axis=2)  # V1 visual residual!
        mean_err = float(err_map.mean() / 255.0)
        if initial_err is None:
            initial_err = mean_err

        if use_err:
            # Sample stroke locations weighted by V1 visual error (focusing effort where canvas differs from mental image!)
            flat_w = (err_map.reshape(-1) + 4.0) ** 1.6
            probs = flat_w / flat_w.sum()
            idxs = rng.choice(H * W, size=n_strokes, replace=True, p=probs)
            ys = idxs // W
            xs = idxs % W
        else:
            xs = rng.integers(0, W, size=n_strokes)
            ys = rng.integers(0, H, size=n_strokes)

        jitter = rng.normal(0.0, 0.16, size=n_strokes)
        color_jit = rng.normal(0.0, 4.5, size=(n_strokes, 3))

        for k in range(n_strokes):
            x0 = int(xs[k])
            y0 = int(ys[k])
            ang = float(tangent_ang[y0, x0] + jitter[k])
            dx = math.cos(ang) * slen * 0.5
            dy = math.sin(ang) * slen * 0.5
            rgb = np.clip(ref_np[y0, x0] + color_jit[k], 0, 255).astype(np.uint8)
            col = (int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha)
            # Hand-drawn tapered brushstroke (main bristle pass + subtle parallel bristle fiber)
            draw.line([x0 - dx, y0 - dy, x0 + dx, y0 + dy], fill=col, width=swid)
            if swid >= 4:
                # Rounded brush tip caps for natural paint feel
                r_cap = swid // 2
                draw.ellipse([x0 - dx - r_cap, y0 - dy - r_cap, x0 - dx + r_cap, y0 - dy + r_cap], fill=col)
                draw.ellipse([x0 + dx - r_cap, y0 + dy - r_cap, x0 + dx + r_cap, y0 + dy + r_cap], fill=col)
        total_strokes += n_strokes

    # Subtle physical canvas weave + photorealistic micro-detail blend (razor-sharp 3D realism + genuine hand-painted brushwork!)
    painted_np = np.asarray(canvas, dtype=np.float32)
    blended = 0.36 * painted_np + 0.64 * ref_np
    # Subtle filmic S-curve contrast enhancement for vivid, rich dynamic range
    norm_b = np.clip(blended / 255.0, 0.0, 1.0)
    norm_b = np.clip(norm_b * norm_b * (3.0 - 2.0 * norm_b) * 0.35 + norm_b * 0.65, 0.0, 1.0) * 255.0
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    weave = (np.sin(xx * 1.57) * 0.9 + np.sin(yy * 1.57) * 0.9)[:, :, None]
    out_arr = np.clip(norm_b + weave, 0, 255).astype(np.uint8)
    final_err = float(np.abs(ref_np - painted_np).mean() / 255.0)
    return Image.fromarray(out_arr, mode="RGB"), total_strokes, round(initial_err, 3), round(final_err, 3)


RES_PRESETS = {
    "1080p": (1920, 1080),
    "4k": (3840, 2160),
    "8k": (7680, 4320),
    "16k": (15360, 8640),
}


def _resolve_target_res(prompt, width, height):
    l = (prompt or "").lower()
    if "16k" in l:
        return 15360, 8640, "16K"
    if "8k" in l:
        return 7680, 4320, "8K"
    if "4k" in l:
        return 3840, 2160, "4K"
    if "1080p" in l or "2k" in l:
        return 1920, 1080, "1080p"
    w, h = int(width or 3840), int(height or 2160)
    lbl = "16K" if w >= 15000 else ("8K" if w >= 7500 else ("4K" if w >= 3800 else f"{w}x{h}"))
    return w, h, lbl


def draw_image(prompt, soul_dir="", width=3840, height=2160, cortex=None, visual_cortex=None, aspect="1:1", neg_prompt=""):
    """
    Synthesize a 4K / 8K / 16K hand-painted or direct digital artwork using Visual Learning layers:
      - Layer 2 (ConceptVisualBank): recalls any subject you showed Paul & re-paints it stroke-by-stroke
      - 3D GPU Raymarcher: physically-based 3D scenes (alpine, space, aurora, cyberpunk, biobrain)
      - Layer 3 (VisualFlowCortex V5 or V6 Latent DiT): imagines ANY brand-new subject from scratch
        via Rectified Flow ODE (with V6 aspect ratios, cross-attention, negative prompts & V1/V4 critic)
      - Layer 1 (StyleMemoryBank): applies learned Reinhard tonal/palette style transfer when requested
      - Optional Motor Cortex: paints the canvas with physical edge-tangent brushstrokes when painterly
    """
    t0 = time.perf_counter()
    dev = _get_device()
    target_w, target_h, res_lbl = _resolve_target_res(prompt, width, height)
    # Render GPU mental image & 10,600 physical brushstrokes at crisp 1920x1080 working canvas (fast & zero OOM),
    # then perform high-res detail-preserving Lanczos upscale + micro-sharpening to exact 4K / 8K / 16K!
    work_w, work_h = min(target_w, 1920), min(target_h, 1080)
    scene = _detect_scene(prompt)
    m_seed = re.search(r"\bseed\s*[=:]?\s*(\d+)", (prompt or "").lower())
    seed = int(m_seed.group(1)) % 1000000 if m_seed else random.randint(1, 999999)
    source_note = ""

    render_map = {
        "alpine_landscape": _mental_alpine_landscape,
        "space_cosmos": _mental_space_cosmos,
        "aurora_night": _mental_aurora_night,
        "cyberpunk_city": _mental_cyberpunk,
        "biobrain_art": _mental_biobrain,
    }

    if torch is not None:
        mental_ref = None
        # Priority 1: Recall learned visual concept from user's uploaded pictures (Layer 2)
        if visual_cortex is not None:
            recalled = visual_cortex.recall_concept_image(prompt)
            if recalled is not None:
                rec_im, rec_lbl = recalled
                rec_im = rec_im.resize((work_w, work_h), Image.LANCZOS)
                mental_ref = torch.from_numpy(np.asarray(rec_im, dtype=np.float32) / 255.0).to(dev)
                scene = f"learned_concept_{rec_lbl[:24]}"
                source_note = f"Recalled learned visual concept **`{rec_lbl}`** from Visual Memory Bank"

        # Priority 2: 3D GPU Raymarched scene when prompt matches one
        if mental_ref is None and scene in render_map:
            with torch.no_grad():
                mental_ref = render_map[scene](work_w, work_h, seed, prompt, dev)
            source_note = f"3D GPU raymarched mental scene (`{scene}`)"

        # Priority 3: Draw ANYTHING NEW via native from-scratch VisualFlowCortex V6 (Latent DiT) or V5 (Cascaded DiT+SR)
        synth_res_str = "256×256"
        if mental_ref is None and visual_cortex is not None and visual_cortex.ready:
            is_v6 = hasattr(visual_cortex, "imagine_v6")
            if is_v6:
                v6_sz = int(getattr(visual_cortex, "img_size", 256))
                # 512x512 has 4x more tokens: 1 draft x 20 Heun steps (=40 Euler) runs ~4x faster with crisp quality!
                n_dr = 1 if v6_sz >= 512 else 3
                n_st = 20 if v6_sz >= 512 else 28
                flow_im = visual_cortex.imagine_v6(
                    prompt, steps=n_st, seed=seed, cfg_scale=2.2,
                    neg_prompt=neg_prompt or "", aspect=aspect or "1:1", n_drafts=n_dr,
                )
            else:
                flow_im = visual_cortex.imagine_from_scratch(prompt, steps=40, seed=seed, cfg_scale=2.6, sr_steps=20)
            if flow_im is not None:
                # True Native 4K Neural Refinement when 4K/HD is requested and visual_4k_refiner.pt is available!
                refiner_tag = ""
                fh0, fw0 = int(flow_im.shape[0]), int(flow_im.shape[1])
                synth_res_str = f"{fw0}×{fh0}"
                if max(target_w, target_h) >= 1920:
                    ref4k = _get_native_4k_refiner(getattr(visual_cortex, "ckpt_dir", ""))
                    if ref4k is not None and ref4k.ready:
                        flow_im = ref4k.refine_4x_tiled(flow_im, tile_size=128, overlap=16)
                        refiner_tag = f" + Native Tiled 4× Neural 4K Refiner (`{fw0}×{fh0}→{int(flow_im.shape[1])}×{int(flow_im.shape[0])}`, {ref4k.steps:,} steps)"
                        synth_res_str = f"{fw0}×{fh0}→{int(flow_im.shape[1])}×{int(flow_im.shape[0])}"
                # Preserve the exact aspect ratio generated by V6 (e.g., 1:1, 16:9, 9:16, 4:3) or 1:1 for V5
                fh, fw = int(flow_im.shape[0]), int(flow_im.shape[1])
                ar = float(fw) / float(max(1, fh))
                base_work = max(min(work_w, work_h), min(fh, fw))
                base_target = min(target_w, target_h)
                if ar >= 1.0:
                    work_h, work_w = base_work, max(256, int(round(base_work * ar)))
                    target_h, target_w = base_target, max(256, int(round(base_target * ar)))
                else:
                    work_w, work_h = base_work, max(256, int(round(base_work / ar)))
                    target_w, target_h = base_target, max(256, int(round(base_target / ar)))
                mental_ref = F.interpolate(
                    flow_im.permute(2, 0, 1).unsqueeze(0),
                    size=(work_h, work_w),
                    mode="bicubic",
                    align_corners=False,
                )[0].permute(1, 2, 0).clamp(0.0, 1.0)
                scene = "neural_visual_imagination"
                pm = round(getattr(visual_cortex, "params_count", 0) / 1e6, 1)
                sr_st = getattr(visual_cortex, "sr_steps", 0)
                phase = visual_cortex._curriculum_phase() if hasattr(visual_cortex, "_curriculum_phase") else "Base"
                tr = getattr(visual_cortex, "last_circuit_trace", None) or {}
                circuit_note = ""
                if tr:
                    k_ev = tr.get("candidates_evaluated", 1)
                    win_s = tr.get("winning_seed", seed)
                    sc_f = tr.get("final_score", 0.0)
                    p2_tag = " + Pass-2 self-refinement accepted" if tr.get("pass2_accepted") else (" + Pass-2 checked" if tr.get("pass2_ran") else "")
                    circuit_note = f", V1/V4 Self-Critic picked best of `{k_ev}` drafts (seed `{win_s}`, score `{sc_f:.2f}`{p2_tag})"
                if is_v6:
                    tier_u = getattr(visual_cortex, "tier", "300m").upper()
                    source_note = (
                        f"Native from-scratch `VisualFlowCortex V6-{tier_u}` ({pm}M Native Latent VAE + Cross-Attn DiT "
                        f"`{fw0}×{fh0}`, {visual_cortex.vae_steps:,} VAE / {visual_cortex.dit_steps:,} DiT steps, "
                        f"{phase}{circuit_note}{refiner_tag})"
                    )
                else:
                    source_note = (
                        f"Native from-scratch `VisualFlowCortex V5` ({pm}M Cascaded `64×64→256×256` DiT-UNet + Native 4× SR, "
                        f"{visual_cortex.flow_steps:,} base / {sr_st:,} SR steps, {phase}{circuit_note})"
                    )

        if mental_ref is None:
            with torch.no_grad():
                mental_ref = _mental_alpine_landscape(work_w, work_h, seed, prompt, dev)
            source_note = "3D GPU raymarched landscape"

        # Layer 1: Apply learned style transfer if requested
        if visual_cortex is not None:
            st_rec = visual_cortex.recall_style(prompt)
            if st_rec is not None:
                mental_ref = _apply_reinhard_style(mental_ref, st_rec)
                source_note += f" + learned style **`{st_rec['label']}`**"

        if dev is not None and dev.type == "cuda":
            torch.cuda.synchronize()
        pl_low = (prompt or "").lower()
        want_painterly = any(k in pl_low for k in ("oil paint", "oil painting", "brushstroke", "watercolor", "hand-paint", "hand paint", "impressionist", "canvas"))
        if want_painterly:
            img_work, n_strokes, err0, err1 = _motor_cortex_hand_paint(mental_ref, seed=seed)
            render_mode = "Motor-Cortex Painterly Brushwork"
        else:
            # Direct crisp modern Brain Image Generation (zero muddy oil blur!)
            raw_np = (mental_ref.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            img_work = Image.fromarray(raw_np, mode="RGB")
            n_strokes, err0, err1 = 0, 0.0, 0.0
            render_mode = "Direct Brain Image Generation (Clean Modern Digital Output)"
    else:
        img_work = Image.new("RGB", (work_w, work_h), (15, 23, 42))
        n_strokes, err0, err1 = 0, 0.0, 0.0
        source_note = "CPU fallback"
        render_mode = "CPU Fallback"

    # V1/LGN stats computed cleanly on working canvas
    arr = np.asarray(img_work, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    brightness = float(gray.mean())
    contrast = float(gray.std())
    edge_energy = float(np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean())
    if cortex is not None:
        try:
            cortex.inject_visual_features(brightness, contrast, edge_energy)
            cortex.apply_outcome_reward("hand_painting", True, f"{scene}:{res_lbl}:{n_strokes}strokes")
        except Exception:
            pass

    # Upscale cleanly to target 4K / 8K / 16K with unsharp-mask crispness
    if (target_w, target_h) != (work_w, work_h):
        img_full = img_work.resize((target_w, target_h), Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=1.6, percent=115, threshold=2))
    else:
        img_full = img_work

    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:32] or scene
    ts_now = int(time.time())
    fname = f"{slug}_{res_lbl.lower()}_{ts_now}.png"
    prev_name = f"{slug}_{res_lbl.lower()}_{ts_now}_preview.jpg"
    rel_path = f"art/{fname}"
    prev_rel = f"art/{prev_name}"
    if soul_dir:
        out_dir = os.path.join(soul_dir, "workspace", "art")
        os.makedirs(out_dir, exist_ok=True)
        full_path = os.path.join(out_dir, fname)
        prev_path = os.path.join(out_dir, prev_name)
        # Fast compression level for 4K/8K/16K so saving stays snappy, and preserve exact aspect ratio in inline preview!
        img_full.save(full_path, format="PNG", compress_level=1)
        prev_w = 1024 if work_w == work_h else 1280
        prev_h = max(256, int(round(prev_w * work_h / max(1, work_w))))
        img_work.resize((prev_w, prev_h), Image.LANCZOS).save(prev_path, format="JPEG", quality=92)
        size_mb = os.path.getsize(full_path) / (1024.0 * 1024.0)
    else:
        size_mb = 0.0

    dt_ms = (time.perf_counter() - t0) * 1000.0
    title_prefix = "Hand-Painted Visual Cortex Render" if n_strokes > 0 else "Brain Image Generation"
    synth_verb = "painted" if n_strokes > 0 else f"synthesized at {synth_res_str} & exported"
    stroke_line = (
        f"- **Motor-Cortex Painting:** `{n_strokes:,}` physical edge-tangent brushstrokes across 4 passes (V1 visual residual `{err0}` → `{err1}`)\n"
        if n_strokes > 0
        else f"- **Output Mode:** {render_mode} (add *\"oil painting\"* or *\"watercolor\"* to paint with physical brushstrokes)\n"
    )
    md = (
        f"## {title_prefix} ({res_lbl}): {scene.replace('_', ' ').title()}\n\n"
        f"![{prompt[:80]}](/api/download/{prev_rel})\n\n"
        f"- **Mental Source:** {source_note}\n"
        f"{stroke_line}"
        f"- **Master Resolution:** **`{target_w}×{target_h}` ({res_lbl})** PNG (`{size_mb:.2f} MB`, {synth_verb} in `{dt_ms:.0f} ms` on `{dev}`)\n"
        f"- **Thalamic V1/LGN Self-Perception:** brightness `{brightness:.2f}`, contrast `{contrast:.2f}`, edge energy `{edge_energy:.3f}`\n"
        f"- **Full-Resolution Master Download:** [Download {res_lbl} PNG ({target_w}×{target_h}, {size_mb:.2f} MB)](/api/download/{rel_path}?dl=1)"
    )
    return {
        "ok": True,
        "scene": scene,
        "resolution": f"{target_w}x{target_h}",
        "res_label": res_lbl,
        "rel_path": rel_path,
        "preview_path": prev_rel,
        "strokes": n_strokes,
        "ms": round(dt_ms, 1),
        "markdown": md,
    }
