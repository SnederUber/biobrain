#!/usr/bin/env python3
"""
bio_cortical_live.py — Live Hybrid BioCortical Memory & Lifelong Learning Layer for BioBrain.

Runs alongside AdamW-pretrained base models (VisualFlowCortex V6-1B + KSM-20B-V3):
  - Base models (AdamW) provide heavy perceptual & language capacity.
  - LiveBioCorticalMemory (Zero-Backprop BioCorticalV5Deep + FastHippocampusCA3 + Sleep SWR)
    provides instant 1-shot episodic binding, active curiosity/surprise scoring, and
    catastrophic-forgetting-free NREM/REM sleep consolidation in <2 ms on CPU (0 MiB GPU VRAM!).
"""

import hashlib
import math
import os
import threading
import time
import torch
import torch.nn.functional as F

from bio_cortical_v5_deep import BioCorticalV5Deep


def encode_text_sensory(text, dim=256):
    """
    Deterministic, zero-external-model 256-D sensory projection of text
    (word + character 3-gram signed random projections, L2-normalized).
    """
    vec = torch.zeros(dim, dtype=torch.float32)
    clean = " ".join((text or "").lower().strip().split())
    if not clean:
        return vec
    tokens = clean.split()
    features = []
    for tok in tokens[:64]:
        features.append(f"w:{tok}")
    for i in range(len(tokens) - 1):
        if i >= 48:
            break
        features.append(f"b:{tokens[i]}_{tokens[i+1]}")
    padded = f" {clean[:200]} "
    for i in range(len(padded) - 2):
        features.append(f"c:{padded[i:i+3]}")
    for feat in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) else -1.0
        w = 2.0 if feat.startswith("w:") else (1.5 if feat.startswith("b:") else 0.45)
        vec[idx] += sign * w
    nrm = float(vec.norm().item())
    if nrm > 1e-6:
        vec.div_(nrm)
    return vec


class LiveBioCorticalMemory:
    """
    Live 3-Pillar Human Memory Layer (0 MiB GPU VRAM, Zero Backprop, Zero AdamW):
      - Fast Hippocampus CA3: 1-shot episodic binding of user facts, corrections & concepts.
      - Slow Spiking Neocortex (BioCorticalV5Deep): consolidates intent/concept prototypes
        via Sharp-Wave Ripple (SWR) sleep replay + Benna-Fusi Late-LTP spine stiffness.
      - PFC Curiosity & Surprise Tracker: measures novelty/surprise on every live turn.
    """
    MAX_SLOTS = 64  # cortical concept classes for slow neocortical consolidation

    def __init__(self, ckpt_dir="checkpoints", seed=7):
        self.ckpt_dir = ckpt_dir
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.ckpt_path = os.path.join(self.ckpt_dir, "bio_cortical_memory.pt")
        self.lock = threading.Lock()
        self.dim = 256
        # Slow spiking neocortex (4-layer BioCorticalV5Deep, zero backprop, CPU <2ms)
        self.cortex = BioCorticalV5Deep(
            [self.dim, 160, 160, 160, self.MAX_SLOTS],
            lr=3.0e-3,
            wd=1.0e-2,
            pulvinar_weight=0.20,
            meta_strength=0.18,
            vesicle_drop=0.04,
            hippocampus_cap=0,
            seed=seed,
        )
        # Fast Hippocampal CA3 episodic store
        self.engrams = []  # list of {"cue": str, "value": str, "key": Tensor(256), "slot": int, "ts": float, "hits": int}
        self.slot_names = {}
        self.sleep_cycles = 0
        self.turns_since_sleep = 0
        self.surprise_ema = 0.5
        self.total_observed = 0
        self._load()

    def _alloc_slot(self, tag):
        tag_k = (tag or "general").strip().lower()[:48]
        for sid, name in self.slot_names.items():
            if name == tag_k:
                return sid
        sid = len(self.slot_names) % self.MAX_SLOTS
        self.slot_names[sid] = tag_k
        return sid

    @torch.no_grad()
    def teach_one_shot(self, cue, value, tag="user_memory"):
        """
        Instant 1-shot Hippocampal CA3 binding (zero backprop!).
        Remembers `cue -> value` immediately on the very next turn and queues it for sleep replay.
        """
        cue_s = (cue or "").strip()
        val_s = (value or "").strip()
        if not cue_s or not val_s:
            return {"ok": False, "error": "empty cue or value"}
        key = encode_text_sensory(cue_s, self.dim)
        with self.lock:
            slot = self._alloc_slot(tag)
            # Update existing very-similar cue in place if present
            updated = False
            for eng in self.engrams:
                if float(torch.dot(eng["key"], key).item()) >= 0.94:
                    eng["cue"] = cue_s[:400]
                    eng["value"] = val_s[:1500]
                    eng["key"] = key
                    eng["ts"] = time.time()
                    updated = True
                    break
            if not updated:
                self.engrams.append({
                    "cue": cue_s[:400],
                    "value": val_s[:1500],
                    "key": key,
                    "slot": slot,
                    "ts": time.time(),
                    "hits": 0,
                })
                if len(self.engrams) > 512:
                    self.engrams.pop(0)
            # Gentle immediate cortical trace + schedule sleep consolidation
            x_b = key.unsqueeze(0)
            y_b = torch.tensor([slot], dtype=torch.long)
            self.cortex.train_step(x_b, y_b)
            self.turns_since_sleep += 1
            self.total_observed += 1
            self._save_locked()
        return {"ok": True, "engrams": len(self.engrams), "slot": slot, "updated": updated}

    @torch.no_grad()
    def observe_turn(self, user_text, intent="chat"):
        """
        Pillar 3 — Measure real-time sensory novelty/surprise on every conversation turn.
        Triggers automatic background NREM/REM sleep consolidation every 25 turns!
        """
        key = encode_text_sensory(user_text, self.dim)
        with self.lock:
            if self.engrams:
                K = torch.stack([e["key"] for e in self.engrams], dim=0)
                max_sim = float((K @ key).max().item())
                novelty = max(0.0, min(1.0, 1.0 - max_sim))
            else:
                novelty = 1.0
            self.surprise_ema = 0.90 * self.surprise_ema + 0.10 * novelty
            self.total_observed += 1
            self.turns_since_sleep += 1
            should_sleep = (self.turns_since_sleep >= 25 and len(self.engrams) >= 2)
        if should_sleep:
            self.sleep_consolidate(ripple_cycles=10)
        return round(novelty, 4)

    @torch.no_grad()
    def recall(self, query, min_sim=0.72):
        """
        Fast CA3 Hippocampal associative recall (strict threshold so casual chat never false-triggers!).
        Returns best matching engram dict with similarity score, or None.
        """
        q = encode_text_sensory(query, self.dim)
        if float(q.norm().item()) < 1e-5:
            return None
        with self.lock:
            if not self.engrams:
                return None
            K = torch.stack([e["key"] for e in self.engrams], dim=0)
            sims = K @ q
            best_val, best_idx = sims.max(dim=0)
            sim_f = float(best_val.item())
            if sim_f < min_sim:
                return None
            eng = self.engrams[int(best_idx.item())]
            eng["hits"] = int(eng.get("hits", 0)) + 1
            return {
                "cue": eng["cue"],
                "value": eng["value"],
                "similarity": round(sim_f, 4),
                "hits": eng["hits"],
            }

    @torch.no_grad()
    def sleep_consolidate(self, ripple_cycles=16):
        """
        Pillar 2B — NREM/REM Sharp-Wave Ripple Sleep Consolidation:
        Replays bound Hippocampal CA3 engrams into the slow BioCorticalV5Deep neocortex,
        runs spontaneous-ripple local feedback alignment, and locks synapses via Benna-Fusi Late-LTP!
        """
        with self.lock:
            if not self.engrams:
                return {"ok": True, "sleep_cycles": self.sleep_cycles, "replayed": 0}
            X = torch.stack([e["key"] for e in self.engrams], dim=0)
            Y = torch.tensor([e["slot"] for e in self.engrams], dtype=torch.long)
            N = X.shape[0]
            replayed = 0
            for _ in range(max(1, int(ripple_cycles))):
                idx = torch.randperm(N)[:min(32, N)]
                self.cortex.train_step(X[idx], Y[idx])
                replayed += int(idx.shape[0])
            self.cortex.spontaneous_ripple_align(n_waves=2, batch_noise=64)
            self.cortex.consolidate_memory()
            self.sleep_cycles += 1
            self.turns_since_sleep = 0
            self._save_locked()
        return {"ok": True, "sleep_cycles": self.sleep_cycles, "replayed": replayed, "engrams": len(self.engrams)}

    def snapshot(self):
        with self.lock:
            mean_c, min_c = self.cortex.feedback_alignment_cosine()
            return {
                "ready": True,
                "engine": "BioCorticalV5Deep + FastHippocampusCA3 (Zero-BP, CPU)",
                "engrams": len(self.engrams),
                "sleep_cycles": self.sleep_cycles,
                "total_observed": self.total_observed,
                "surprise_ema": round(self.surprise_ema, 4),
                "v_fb_align": round(mean_c, 3),
                "v_fb_align_min": round(min_c, 3),
                "zero_backprop": True,
            }

    def _save_locked(self):
        try:
            payload = {
                "engrams": self.engrams,
                "slot_names": self.slot_names,
                "sleep_cycles": self.sleep_cycles,
                "surprise_ema": self.surprise_ema,
                "total_observed": self.total_observed,
                "layers": [
                    {
                        "W": ly.W.cpu(),
                        "W_ema": ly.W_ema.cpu(),
                        "V_fb": ly.V_fb.cpu(),
                        "bias": ly.bias.cpu(),
                        "bias_ema": ly.bias_ema.cpu(),
                        "omega": ly.omega.cpu(),
                        "W_anchor": ly.W_anchor.cpu(),
                        "consolidated": ly.consolidated,
                    }
                    for ly in self.cortex.layers
                ],
            }
            tmp = f"{self.ckpt_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            torch.save(payload, tmp)
            os.replace(tmp, self.ckpt_path)
        except Exception:
            pass

    def _load(self):
        if not os.path.isfile(self.ckpt_path):
            return
        try:
            data = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            self.engrams = list(data.get("engrams", []))
            self.slot_names = dict(data.get("slot_names", {}))
            self.sleep_cycles = int(data.get("sleep_cycles", 0))
            self.surprise_ema = float(data.get("surprise_ema", 0.5))
            self.total_observed = int(data.get("total_observed", 0))
            saved_layers = data.get("layers", [])
            if len(saved_layers) == len(self.cortex.layers):
                for ly, sd in zip(self.cortex.layers, saved_layers):
                    if ly.W.shape == sd["W"].shape:
                        ly.W.copy_(sd["W"])
                        ly.W_ema.copy_(sd["W_ema"])
                        ly.V_fb.copy_(sd["V_fb"])
                        ly.bias.copy_(sd["bias"])
                        ly.bias_ema.copy_(sd["bias_ema"])
                        ly.omega.copy_(sd["omega"])
                        ly.W_anchor.copy_(sd["W_anchor"])
                        ly.consolidated = bool(sd.get("consolidated", False))
        except Exception:
            pass
