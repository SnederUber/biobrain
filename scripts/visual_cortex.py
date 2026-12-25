#!/usr/bin/env python3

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


TIME_SCALE = 1000.0
MAX_PIXELS = 40_000_000
ERR_LOG_EVERY_S = 60.0


def _no_grad(fn):
    return torch.no_grad()(fn) if torch is not None else fn


def _load_rgb(src):
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    w, h = im.size
    if w * h > MAX_PIXELS:
        im.close()
        raise ValueError(f"image is {w}x{h}; the limit is {MAX_PIXELS:,} pixels")
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return im.convert("RGB")


def _square(im, size):
    w, h = im.size
    if w != h:
        m = min(w, h)
        left, top = (w - m) // 2, (h - m) // 2
        im = im.crop((left, top, left + m, top + m))
    return im.resize((size, size), Image.BICUBIC)


def _to_u8_chw(im):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(im, dtype=np.uint8))).permute(2, 0, 1).contiguous()


def _u8_to_unit(t):
    return t.float() / 127.5 - 1.0


STOP_V = {
    "the", "and", "for", "that", "this", "with", "from", "into", "about", "draw", "paint",
    "sketch", "render", "image", "picture", "photo", "make", "create", "show", "me", "please",
    "style", "like", "very", "really", "hyper", "realistic", "good", "nice", "new", "thing",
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
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, t):
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
            )
            ang = t.unsqueeze(-1) * freqs.unsqueeze(0)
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


    class RectifiedFlowDiTUNetV4(nn.Module):

        def __init__(self, base_ch=64, cond_dim=512):
            super().__init__()
            self.time_scale = TIME_SCALE
            self.time_mlp = nn.Sequential(
                SinusoidalTimeEmb(128),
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

            self.unshuffle = nn.PixelUnshuffle(2)
            self.shuffle = nn.PixelShuffle(2)

            ys = torch.linspace(-1.0, 1.0, 128)
            xs = torch.linspace(-1.0, 1.0, 128)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

            self.in_conv = nn.Conv2d(14, base_ch, 3, padding=1)

            self.d1a = FiLMResBlock(base_ch, base_ch, cond_dim)
            self.d1b = FiLMResBlock(base_ch, base_ch, cond_dim)
            self.p1 = nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)

            self.d2a = FiLMResBlock(base_ch * 2, base_ch * 2, cond_dim)
            self.d2b = FiLMResBlock(base_ch * 2, base_ch * 2, cond_dim)
            self.p2 = nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)

            self.d3a = FiLMResBlock(base_ch * 4, base_ch * 4, cond_dim)
            self.d3b = FiLMResBlock(base_ch * 4, base_ch * 4, cond_dim)
            self.p3 = nn.Conv2d(base_ch * 4, base_ch * 6, 4, stride=2, padding=1)

            self.d4a = FiLMResBlock(base_ch * 6, base_ch * 6, cond_dim)
            self.att4 = DiTAttentionBlock2d(base_ch * 6, spatial_hw=16, heads=8)
            self.p4 = nn.Conv2d(base_ch * 6, base_ch * 6, 4, stride=2, padding=1)

            self.mid1 = FiLMResBlock(base_ch * 6, base_ch * 6, cond_dim)
            self.mid_att1 = DiTAttentionBlock2d(base_ch * 6, spatial_hw=8, heads=8)
            self.mid_att2 = DiTAttentionBlock2d(base_ch * 6, spatial_hw=8, heads=8)
            self.mid2 = FiLMResBlock(base_ch * 6, base_ch * 6, cond_dim)

            self.u4 = FiLMResBlock(base_ch * 12, base_ch * 6, cond_dim)
            self.u4_att = DiTAttentionBlock2d(base_ch * 6, spatial_hw=16, heads=8)
            self.u3 = FiLMResBlock(base_ch * 10, base_ch * 4, cond_dim)
            self.u2 = FiLMResBlock(base_ch * 6, base_ch * 2, cond_dim)
            self.u1 = FiLMResBlock(base_ch * 3, base_ch, cond_dim)

            self.out_norm = nn.GroupNorm(_gn_groups(base_ch), base_ch)
            self.out_conv = nn.Conv2d(base_ch, 12, 3, padding=1)
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)

        def time_embed(self, t):
            return self.time_mlp[0](t.float() * self.time_scale)

        def forward(self, x, t, text_vec):
            cond = self.time_mlp(t.float() * self.time_scale) + self.text_mlp(text_vec)
            xu = self.unshuffle(x)
            coords = self.coord_grid.expand(x.shape[0], -1, -1, -1).to(dtype=xu.dtype)
            if coords.shape[-2:] != xu.shape[-2:]:
                coords = F.interpolate(coords, size=xu.shape[-2:], mode="bilinear", align_corners=False)
            h0 = self.in_conv(torch.cat([xu, coords], dim=1))

            h1 = self.d1b(self.d1a(h0, cond), cond)
            h2 = self.d2b(self.d2a(self.p1(h1), cond), cond)
            h3 = self.d3b(self.d3a(self.p2(h2), cond), cond)
            h4 = self.att4(self.d4a(self.p3(h3), cond))
            m = self.mid2(self.mid_att2(self.mid_att1(self.mid1(self.p4(h4), cond))), cond)

            u = F.interpolate(m, size=h4.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u4_att(self.u4(torch.cat([u, h4], dim=1), cond))
            u = F.interpolate(u, size=h3.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u3(torch.cat([u, h3], dim=1), cond)
            u = F.interpolate(u, size=h2.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u2(torch.cat([u, h2], dim=1), cond)
            u = F.interpolate(u, size=h1.shape[-2:], mode="bilinear", align_corners=False)
            u = self.u1(torch.cat([u, h1], dim=1), cond)
            return self.shuffle(self.out_conv(F.silu(self.out_norm(u))))


class VisualLearningCortex:

    def __init__(self, ckpt_dir=""):
        self.ckpt_dir = ckpt_dir or "/content/hai/checkpoints"
        self.vdir = os.path.join(self.ckpt_dir, "visual_memory")
        self.cdir = os.path.join(self.vdir, "concepts")
        os.makedirs(self.cdir, exist_ok=True)
        self.styles_path = os.path.join(self.vdir, "styles.json")
        self.concepts_path = os.path.join(self.vdir, "concepts.json")
        self.flow_ckpt_path = os.path.join(self.ckpt_dir, "visual_flow_cortex_v4.pt")

        self.lock = threading.Lock()
        self._save_lock = threading.Lock()
        self.max_concepts = 1000
        self.max_bank = 2000
        self.bank_mix = 0.25
        self.error_count = 0
        self._err_last = {}
        self.scaler = None
        self._session_step0 = 0
        self.styles = self._load_json(self.styles_path, [])
        self.concepts = self._load_json(self.concepts_path, [])
        self.ready = False
        self.flow_steps = 0
        self.flow_loss_ema = 0.0
        self.steps_per_sec = 0.0
        self.img_size = 256
        self.batch_size = 16
        self.grad_accum = 2
        self._accum_idx = 0
        self.base_lr = 3e-4
        self.seen_tokens = set()
        self.train_bank = []
        self.drive_img_dir = "/content/drive/MyDrive/BioBrain_Images"
        self.disk_index = []
        self._prefetch_q = queue.Queue(maxsize=8)
        self._bg_started = False
        self._inference_waiting = False

    def _load_json(self, path, default):
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return list(default)

    def _save_json(self, path, obj):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)

    def _log_err(self, where, e):
        self.error_count += 1
        now = time.monotonic()
        if now - self._err_last.get(where, -1e9) >= ERR_LOG_EVERY_S:
            self._err_last[where] = now
            print(f"VisualLearningCortex {where} error ({type(e).__name__}: {str(e)[:200]}); {self.error_count} errors so far", flush=True)

    def _amp(self):
        return self.amp_dtype, self.device.type == "cuda"

    def start(self, background=True):
        if torch is None:
            return False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        native_bf16 = False
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            native_bf16 = torch.cuda.get_device_capability(self.device)[0] >= 8
        self.use_bf16 = native_bf16
        self.amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
        if self.device.type == "cuda" and not native_bf16:
            self.scaler = torch.amp.GradScaler("cuda")
        self.model = RectifiedFlowDiTUNetV4(base_ch=64, cond_dim=512).to(self.device)
        self.ema_model = copy.deepcopy(self.model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        try:
            self.opt = torch.optim.AdamW(
                self.model.parameters(), lr=self.base_lr, weight_decay=1e-4, betas=(0.9, 0.99), fused=(self.device.type == "cuda")
            )
        except Exception:
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.base_lr, weight_decay=1e-4, betas=(0.9, 0.99))
        self.params_count = sum(p.numel() for p in self.model.parameters())

        self._restore()
        self._session_step0 = self.flow_steps

        for item in self.concepts[-400:]:
            fp = os.path.join(self.cdir, item.get("file", ""))
            if os.path.isfile(fp):
                try:
                    with open(fp, "rb") as f:
                        im = _square(_load_rgb(f.read()), self.img_size)
                    self.train_bank.append((_to_u8_chw(im), item["label"]))
                    self.seen_tokens.update(_v_tokens(item["label"]))
                except Exception as e:
                    self._log_err("bank reload", e)

        self.ready = True
        if background:
            self._start_bg_trainer()
        return True

    def _restore(self):
        data = ckpt_io.load(self.flow_ckpt_path)
        if data is None:
            return False
        try:
            fresh = copy.deepcopy(self.model.state_dict())
            self.model.load_state_dict(data["state"], strict=True)
            self.ema_model.load_state_dict(data.get("ema_state") or data["state"], strict=True)
        except Exception as e:
            self.model.load_state_dict(fresh)
            self.ema_model.load_state_dict(fresh)
            ckpt_io.preserve(self.flow_ckpt_path, f"does not match this model: {str(e)[:200]}")
            return False
        ts = float(data.get("time_scale", 1.0))
        self.model.time_scale = ts
        self.ema_model.time_scale = ts
        self.flow_steps = int(data.get("flow_steps", 0))
        self.flow_loss_ema = float(data.get("flow_loss_ema", 0.0))
        note = "" if ts == TIME_SCALE else f", legacy time scale {ts:g}"
        print(
            f"Restored VisualFlowCortex V4 ({self.params_count/1e6:.1f}M params, steps={self.flow_steps}, loss={self.flow_loss_ema:.4f}{note})",
            flush=True,
        )
        return True

    def _update_lr(self):
        warm = self.flow_steps - self._session_step0
        lr = self.base_lr * min(1.0, float(warm + 1) / 300.0)
        for pg in self.opt.param_groups:
            pg["lr"] = lr

    @_no_grad
    def _update_ema(self, decay=0.997):
        d = min(decay, (1.0 + self.flow_steps) / (10.0 + self.flow_steps))
        for ep, mp in zip(self.ema_model.parameters(), self.model.parameters()):
            ep.mul_(d).add_(mp, alpha=1.0 - d)

    def save_checkpoint(self, ckpt_dir=None):
        if not self.ready or torch is None:
            return False
        path = os.path.join(ckpt_dir, "visual_flow_cortex_v4.pt") if ckpt_dir else self.flow_ckpt_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self.lock:
            payload = {
                "flow_steps": self.flow_steps,
                "flow_loss_ema": self.flow_loss_ema,
                "time_scale": float(self.model.time_scale),
                "state": {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()},
                "ema_state": {k: v.detach().to("cpu", copy=True) for k, v in self.ema_model.state_dict().items()},
            }
        with self._save_lock:
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                torch.save(payload, tmp)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        return True

    def learn_from_image(self, raw_bytes, filename="", label="", train_steps=6):
        im = _load_rgb(raw_bytes)
        clean_label = (label or os.path.splitext(os.path.basename(filename or "untitled"))[0]).strip()
        clean_label = re.sub(r"[_\-]+", " ", clean_label).strip() or "uploaded picture"

        sq = _square(im, self.img_size)
        arr = np.asarray(sq, dtype=np.float32) / 255.0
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
        digest = hashlib.blake2b(raw_bytes + os.urandom(8), digest_size=4).hexdigest()
        fname = f"{slug}_{int(time.time())}_{digest}.png"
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

        t_u8 = _to_u8_chw(sq) if torch is not None else None
        with self.lock:
            self.styles.append(style_rec)
            self.styles = self.styles[-200:]
            self._save_json(self.styles_path, self.styles)

            self.concepts.append(concept_rec)
            dropped = self.concepts[: max(0, len(self.concepts) - self.max_concepts)]
            self.concepts = self.concepts[-self.max_concepts:]
            self._save_json(self.concepts_path, self.concepts)
            self.seen_tokens.update(_v_tokens(clean_label))

            if t_u8 is not None:
                self.train_bank.append((t_u8, clean_label))
                if len(self.train_bank) > self.max_bank:
                    del self.train_bank[: len(self.train_bank) - self.max_bank]
        keep = {r["file"] for r in self.concepts}
        for rec in dropped:
            if rec.get("file") and rec["file"] not in keep:
                try:
                    os.remove(os.path.join(self.cdir, rec["file"]))
                except OSError:
                    pass

        loss_val = 0.0
        if self.ready and torch is not None and train_steps > 0:
            loss_val = self._train_pair_steps(t_u8, clean_label, steps=train_steps)

        return {
            "ok": True,
            "label": clean_label,
            "styles_count": len(self.styles),
            "concepts_count": len(self.concepts),
            "flow_steps": self.flow_steps,
            "flow_loss": round(loss_val or self.flow_loss_ema, 4),
        }

    def _compute_flow_loss(self, pred_v, target_v):
        p = pred_v.float()
        tv = target_v.float()
        l_mse = F.mse_loss(p, tv)
        l_l1 = F.l1_loss(p, tv)
        pgx, pgy = _sobel_edges(p)
        tgx, tgy = _sobel_edges(tv)
        l_edge_hi = 0.5 * (F.mse_loss(pgx, tgx) + F.mse_loss(pgy, tgy))
        p_lo = F.avg_pool2d(p, 2)
        t_lo = F.avg_pool2d(tv, 2)
        pgx2, pgy2 = _sobel_edges(p_lo)
        tgx2, tgy2 = _sobel_edges(t_lo)
        l_edge_lo = 0.5 * (F.mse_loss(pgx2, tgx2) + F.mse_loss(pgy2, tgy2))
        return 0.74 * l_mse + 0.14 * l_l1 + 0.07 * l_edge_hi + 0.05 * l_edge_lo

    def _optim_step(self):
        if self.scaler is not None:
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()

    def _backward(self, loss):
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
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
            x0 = _u8_to_unit(img_u8).unsqueeze(0).to(self.device)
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
                    self._backward(loss)
                    self._optim_step()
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
                except Exception:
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
        with self.lock:
            self.disk_index = found
            self.seen_tokens.update(toks)
        return len(found)

    def _decode_one(self, item):
        fp, cap = item
        try:
            with open(fp, "rb") as f:
                im = _square(_load_rgb(f.read()), self.img_size)
            t = _to_u8_chw(im)
            if random.random() < 0.5:
                t = t.flip(-1)
            return t, _encode_visual_text(cap, 512, device="cpu")
        except Exception as e:
            self._log_err("decode", e)
            return None

    def _sample_batch(self, pool=None):
        with self.lock:
            disk = self.disk_index
            n_disk = len(disk)
            bank = list(self.train_bank)
        use_bank = bool(bank) and (n_disk == 0 or random.random() < self.bank_mix)
        if use_bank:
            picks = random.sample(bank, min(self.batch_size, len(bank)))
            x0 = torch.stack([_u8_to_unit(p[0]) for p in picks], dim=0)
            c = torch.stack([_encode_visual_text(p[1], 512, device="cpu") for p in picks], dim=0)
            return x0, c, "bank"
        if n_disk == 0:
            return None
        picks = random.sample(disk, min(self.batch_size, n_disk))
        mapper = pool.map if pool is not None else map
        decoded = [r for r in mapper(self._decode_one, picks) if r is not None]
        if not decoded:
            return None
        x0 = torch.stack([_u8_to_unit(d[0]) for d in decoded], dim=0)
        c = torch.stack([d[1] for d in decoded], dim=0)
        return x0, c, "disk"

    def _prefetch_loop(self):
        pool = ThreadPoolExecutor(max_workers=8)
        while True:
            try:
                batch = self._sample_batch(pool)
                if batch is None:
                    time.sleep(0.3)
                    continue
                item = batch[:2]
                while True:
                    try:
                        self._prefetch_q.put(item, timeout=1.0)
                        break
                    except queue.Full:
                        continue
            except Exception as e:
                self._log_err("prefetch", e)
                time.sleep(0.5)

    def _train_step_batch(self, x0_cpu, c_cpu):
        amp_dt, use_amp = self._amp()
        with self.lock:
            x0 = x0_cpu.to(self.device, non_blocking=True)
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
            if self._accum_idx == 0:
                self._update_lr()
                self.opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                pred_v = self.model(xt, t, c)
                loss = self._compute_flow_loss(pred_v, target_v) / float(self.grad_accum)
            if torch.isfinite(loss):
                self._backward(loss)
                self._accum_idx += 1
                if self._accum_idx >= self.grad_accum:
                    self._optim_step()
                    self.opt.zero_grad(set_to_none=True)
                    self._accum_idx = 0
                    self._update_ema(decay=0.997)
                    lv = float(loss.item() * self.grad_accum)
                    self.flow_loss_ema = lv if self.flow_steps == 0 else (0.96 * self.flow_loss_ema + 0.04 * lv)
                    self.flow_steps += 1

    def _start_bg_trainer(self):
        if self._bg_started or torch is None:
            return
        self._bg_started = True
        threading.Thread(target=self._prefetch_loop, daemon=True).start()

        def _loop():
            time.sleep(1.5)
            n_disk = self.scan_drive_dataset()
            if n_disk > 0:
                print(
                    f"VisualLearningCortex V4 (256px CoordConv+2DPos+8x8, {self.params_count/1e6:.1f}M) indexed {n_disk:,} images",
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
                    x0_cpu, c_cpu = self._prefetch_q.get(timeout=1.0)
                except queue.Empty:
                    tick += 1
                    if tick % 15 == 0:
                        self.scan_drive_dataset()
                    continue
                try:
                    self._train_step_batch(x0_cpu, c_cpu)
                    tick += 1
                    if tick % 40 == 0:
                        dt = max(1e-3, time.perf_counter() - t_mark)
                        self.steps_per_sec = round((self.flow_steps - s_mark) / dt, 2)
                        t_mark = time.perf_counter()
                        s_mark = self.flow_steps
                    if tick % 500 == 0:
                        try:
                            self.save_checkpoint()
                        except Exception as e:
                            self._log_err("checkpoint", e)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and torch.cuda.is_available():
                        with self.lock:
                            self._accum_idx = 0
                            self.opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        self._log_err("train (out of memory)", e)
                        time.sleep(0.5)
                    else:
                        self._log_err("train", e)
                except Exception as e:
                    self._log_err("train", e)
                time.sleep(0.002)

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

    @_no_grad
    def imagine_from_scratch(self, prompt, steps=36, seed=42, cfg_scale=4.0):
        if not self.ready or torch is None:
            return None
        amp_dt, use_amp = self._amp()
        steps = max(1, int(steps))
        q_toks = set(_v_tokens(prompt))
        overlap = len(q_toks & self.seen_tokens)
        eff_cfg = cfg_scale if overlap > 0 else 1.5
        cond_prompt = prompt if overlap > 0 else "artwork illustration"

        self._inference_waiting = True
        try:
            with self.lock:
                net = self.ema_model
                net.eval()
                gen = torch.Generator(device=self.device).manual_seed(seed)
                x = torch.randn((1, 3, self.img_size, self.img_size), generator=gen, device=self.device)
                c_cond = _encode_visual_text(cond_prompt, 512, device=self.device).unsqueeze(0)
                c_null = net.null_text
                c_both = torch.cat([c_null, c_cond], dim=0)

                def _v_cfg(x_cur, t_val):
                    t_b = torch.full((2,), t_val, device=self.device)
                    x_b = torch.cat([x_cur, x_cur], dim=0)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                        v_uncond, v_cond = net(x_b, t_b, c_both).float().chunk(2, dim=0)
                    return v_uncond + eff_cfg * (v_cond - v_uncond)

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
                x = ((x[0].clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0)
                return x
        finally:
            self._inference_waiting = False

    def snapshot(self):
        return {
            "ready": self.ready,
            "version": "V4-256px-CoordConv-2DPos-8x8-DiT",
            "img_size": self.img_size,
            "styles_learned": len(self.styles),
            "concepts_learned": len(self.concepts),
            "train_bank_size": len(self.train_bank),
            "drive_dataset_dir": self.drive_img_dir,
            "drive_dataset_images": len(self.disk_index),
            "flow_steps": self.flow_steps,
            "steps_per_sec": self.steps_per_sec,
            "images_per_sec": round(self.steps_per_sec * self.batch_size * self.grad_accum, 1),
            "flow_loss_ema": round(self.flow_loss_ema, 4),
            "params_m": round(getattr(self, "params_count", 0) / 1e6, 1),
            "errors": self.error_count,
        }
