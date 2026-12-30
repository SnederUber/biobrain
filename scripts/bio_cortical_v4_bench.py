#!/usr/bin/env python3
"""
bio_cortical_v4_bench.py — Rigorous Head-to-Head Test: BioCorticalV4 vs Backprop+AdamW.

Tests 4 distinct regimes to answer honestly whether BioCorticalV4 beats Backprop+AdamW everywhere
(including Flow-Matching image generation, before deciding whether to switch VisualFlowCortex V6-1B!):
  1. 4-Layer Nonlinear Vision (accuracy + val_loss + wall-clock speed)
  2. Deep 8-Layer Vision (deep credit assignment + speed)
  3. Lifelong Continual Learning (Classes 0-3 -> Sleep -> Classes 4-7)
  4. Rectified Flow-Matching Image Generation (denoising velocity MSE + sample quality)
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from local_brain_lab import (
    BackpropBaseline,
    evaluate,
    make_vision_benchmark,
)


class SpikingGammaLayerV4:
    """
    Ultra-Fast Single-Gamma-Wave Spiking Pyramidal Layer (Zero Backprop, Zero Weight Transport):
      - Emits discrete integer action-potential bursts S in {0, 1, ..., max_burst} per 25ms gamma wave
        (real Layer-5 cortical pyramidal cells fire 0-7 spikes at 200-300 Hz within a 25ms gamma cycle).
      - Independent top-down apical feedback synapses V_fb align via lean Kolen-Pollack decay.
      - Anticipatory CaMKII eligibility trace (AMPA+NMDA coincidence) + Benna-Fusi Late-LTP spine stiffness.
    """
    def __init__(self, in_dim, out_dim, n_out, lr=3.5e-3, wd=8e-3, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.in_dim = in_dim
        self.out_dim = out_dim
        # Orthogonal-like well-conditioned cortical receptive fields
        W0 = torch.randn(in_dim, out_dim, generator=g) * math.sqrt(2.0 / in_dim)
        V0 = torch.randn(out_dim, in_dim, generator=g) * math.sqrt(2.0 / out_dim)
        self.W = W0
        self.V_fb = V0
        self.B_da = torch.randn(n_out, out_dim, generator=g) * (0.35 / math.sqrt(n_out))
        self.bias = torch.zeros(out_dim)

        # Purely local per-synapse biochemical traces
        self.e_W = torch.zeros_like(self.W)
        self.v_W = torch.full_like(self.W, 1e-8)
        self.e_b = torch.zeros_like(self.bias)
        self.v_b = torch.full_like(self.bias, 1e-8)
        self.t_chem = 0

        # Benna-Fusi Late-LTP structural consolidation
        self.omega = torch.zeros_like(self.W)
        self.W_anchor = self.W.clone()
        self.running_imp = torch.zeros_like(self.W)
        self.omega_b = torch.zeros_like(self.bias)
        self.b_anchor = self.bias.clone()
        self.running_imp_b = torch.zeros_like(self.bias)
        self.consolidated = False
        self.lr = lr
        self.wd = wd

    @torch.no_grad()
    def consolidate_sleep(self):
        scale = self.running_imp.mean() + 1e-6
        self.omega.add_((self.running_imp / scale).clamp(max=15.0))
        self.running_imp.zero_()
        self.W_anchor.copy_(self.W)

        scale_b = self.running_imp_b.mean() + 1e-6
        self.omega_b.add_((self.running_imp_b / scale_b).clamp(max=15.0))
        self.running_imp_b.zero_()
        self.b_anchor.copy_(self.bias)
        self.consolidated = True


class DentateGyrusHippocampus:
    """Pattern-separated episodic buffer for Sharp-Wave Ripple (SWR) sleep replay."""
    def __init__(self, per_class_cap=16, seed=0):
        self.per_class_cap = int(per_class_cap)
        self.rng = torch.Generator().manual_seed(seed + 777)
        self.slots_x = {}
        self.seen_per_class = {}

    @torch.no_grad()
    def observe(self, x, y):
        for i in range(x.shape[0]):
            c = int(y[i].item())
            if c not in self.slots_x:
                self.slots_x[c] = []
                self.seen_per_class[c] = 0
            self.seen_per_class[c] += 1
            if len(self.slots_x[c]) < self.per_class_cap:
                self.slots_x[c].append(x[i].clone())
            else:
                j = int(torch.randint(0, self.seen_per_class[c], (1,), generator=self.rng).item())
                if j < self.per_class_cap:
                    self.slots_x[c][j] = x[i].clone()

    @torch.no_grad()
    def sample_ripple(self, n=48):
        if not self.slots_x:
            return None, None
        xs, ys = [], []
        for c, lst in self.slots_x.items():
            for item in lst:
                xs.append(item)
                ys.append(c)
        if not xs:
            return None, None
        X_all = torch.stack(xs, dim=0)
        Y_all = torch.tensor(ys, dtype=torch.long)
        k = min(n, X_all.shape[0])
        idx = torch.randperm(X_all.shape[0], generator=self.rng)[:k]
        return X_all[idx], Y_all[idx]


class BioCorticalV4:
    """
    Ultra-Fast Single-Gamma-Wave Spiking Neocortex (Zero Backprop, Zero Weight Transport, Zero AdamW).
    Supports BOTH classification (softmax/dopamine) AND continuous regression (flow-matching velocity!).
    """
    def __init__(
        self,
        dims,
        max_burst=7,
        lgn_gain=3.0,
        lr=3.5e-3,
        wd=8.0e-3,
        meta_strength=0.0,
        vesicle_drop=0.06,
        label_smooth=0.05,
        hippocampus_cap=0,
        seed=0,
    ):
        self.dims = list(dims)
        self.L = len(self.dims) - 1
        self.max_burst = int(max_burst)
        self.lgn_gain = float(lgn_gain)
        self.meta_strength = float(meta_strength)
        self.vesicle_drop = float(vesicle_drop)
        self.label_smooth = float(label_smooth)
        self.n_out = self.dims[-1]
        self.layers = [
            SpikingGammaLayerV4(self.dims[i], self.dims[i + 1], self.n_out, lr=lr, wd=wd, seed=seed + i * 31)
            for i in range(self.L)
        ]
        self.hippocampus = (
            DentateGyrusHippocampus(per_class_cap=max(4, hippocampus_cap // max(1, self.n_out)), seed=seed)
            if hippocampus_cap > 0
            else None
        )
        self.rng = torch.Generator().manual_seed(seed + 999)
        self.steps = 0

    @torch.no_grad()
    def consolidate_memory(self):
        for ly in self.layers:
            ly.consolidate_sleep()

    @torch.no_grad()
    def _gamma_forward(self, x, training=False):
        """
        Single-gamma-wave discrete burst propagation (T=1, 0..7 discrete spikes per 25ms gamma cycle).
        """
        # Retinal/LGN ON/OFF discrete integer spike bursts in {-max_burst..+max_burst}
        lgn_spk = torch.round(x * self.lgn_gain).clamp(-self.max_burst, self.max_burst)
        h = lgn_spk * (1.0 / self.lgn_gain)

        acts = [h]
        zs, sds, excs = [], [], []
        inv_burst = 1.0 / float(self.max_burst)
        keep_p = 1.0 - self.vesicle_drop
        inv_keep = 1.0 / keep_p if self.vesicle_drop > 0.0 else 1.0

        for i in range(self.L - 1):
            ly = self.layers[i]
            I_basal = h @ ly.W + ly.bias
            # PV/SST lateral divisive inhibition
            mu = I_basal.mean(-1, keepdim=True)
            sd = I_basal.std(-1, keepdim=True) + 1e-5
            z = (I_basal - mu) / sd
            zs.append(z)
            sds.append(sd)

            # Biological f-I curve -> discrete integer burst count in {0, 1, ..., max_burst}!
            sig = torch.sigmoid(z)
            silu_z = z * sig
            excs.append(sig * (1.0 + z * (1.0 - sig)))
            spk_int = torch.round(silu_z * float(self.max_burst)).clamp(0.0, float(self.max_burst))
            h_spk = spk_int * inv_burst

            if training and self.vesicle_drop > 0.0:
                mask = (torch.rand(h_spk.shape, generator=self.rng) < keep_p).float()
                h_spk = h_spk * mask * inv_keep

            # Cortical L2/3 -> L5 pyramidal residual skip
            if h.shape[-1] == h_spk.shape[-1]:
                h = (h + h_spk) * 0.7071
            else:
                h = h_spk
            acts.append(h)

        out = h @ self.layers[-1].W + self.layers[-1].bias
        return out, acts, zs, sds, excs

    @torch.no_grad()
    def forward(self, x):
        out, _, _, _, _ = self._gamma_forward(x, training=False)
        return out

    @torch.no_grad()
    def _apical_learn(self, e_out, acts, zs, sds, excs):
        """Purely local apical dendritic burst plasticity + lean Kolen-Pollack feedback alignment."""
        da_mix = max(0.01, 0.20 * math.exp(-self.steps / 160.0))

        ly_out = self.layers[-1]
        dW_out = acts[-1].T @ e_out
        self._local_biochem_update(ly_out, dW_out, e_out.sum(0))

        delta = e_out @ ly_out.V_fb
        for i in range(self.L - 2, -1, -1):
            ly = self.layers[i]
            z, sd, exc = zs[i], sds[i], excs[i]
            apical = (1.0 - da_mix) * delta + da_mix * (e_out @ ly.B_da)
            g_z = apical * exc
            g_z = (g_z - g_z.mean(-1, keepdim=True) - z * (g_z * z).mean(-1, keepdim=True)) / sd

            dW = acts[i].T @ g_z
            self._local_biochem_update(ly, dW, g_z.sum(0))

            if i > 0:
                nxt = g_z @ ly.V_fb
                if self.dims[i] == self.dims[i + 1]:
                    delta = (delta + nxt) * 0.7071
                else:
                    delta = nxt

        self.steps += 1

    @torch.no_grad()
    def train_step(self, x, y):
        """Classification step with biological dopamine prediction error + optional Hippocampal SWR."""
        if self.hippocampus is not None:
            if any(ly.consolidated for ly in self.layers):
                xr, yr = self.hippocampus.sample_ripple(n=min(48, x.shape[0]))
                if xr is not None:
                    x_use = torch.cat([x, xr], dim=0)
                    y_use = torch.cat([y, yr], dim=0)
                else:
                    x_use, y_use = x, y
            else:
                x_use, y_use = x, y
            self.hippocampus.observe(x, y)
        else:
            x_use, y_use = x, y

        B = x_use.shape[0]
        logits, acts, zs, sds, excs = self._gamma_forward(x_use, training=True)
        y_oh = F.one_hot(y_use, self.n_out).float()
        if self.label_smooth > 0.0:
            y_oh = y_oh * (1.0 - self.label_smooth) + (self.label_smooth / self.n_out)
        e_out = (F.softmax(logits, dim=-1) - y_oh) / B
        self._apical_learn(e_out, acts, zs, sds, excs)

    @torch.no_grad()
    def train_flow_step(self, x_in, v_target):
        """Continuous regression step for Rectified Flow-Matching image generation!"""
        B = x_in.shape[0]
        v_pred, acts, zs, sds, excs = self._gamma_forward(x_in, training=True)
        # MSE gradient: (2 / (B * D_out)) * (v_pred - v_target)
        e_out = (v_pred - v_target) * (2.0 / (B * self.n_out))
        self._apical_learn(e_out, acts, zs, sds, excs)
        return float(((v_pred - v_target) ** 2).mean().item())

    @torch.no_grad()
    def _local_biochem_update(self, ly, dW, db):
        """
        Anticipatory Nesterov-CaMKII local eligibility + homeostatic synaptic variance scaling
        + Benna-Fusi Late-LTP spine stiffness + ultra-fast Kolen-Pollack reciprocal feedback update!
        """
        if self.meta_strength > 0 and ly.consolidated:
            dW_eff = dW + self.meta_strength * ly.omega * (ly.W - ly.W_anchor)
            db_eff = db + self.meta_strength * ly.omega_b * (ly.bias - ly.b_anchor)
        else:
            dW_eff = dW
            db_eff = db

        ly.t_chem += 1
        b1, b2 = 0.88, 0.99
        bc1 = 1.0 - b1 ** ly.t_chem
        bc2 = 1.0 - b2 ** ly.t_chem

        ly.e_W.mul_(b1).add_(dW_eff, alpha=1.0 - b1)
        ly.v_W.mul_(b2).addcmul_(dW_eff, dW_eff, value=1.0 - b2)
        # Anticipatory AMPA+NMDA coincidence (Nesterov-style lookahead)
        e_look = ly.e_W * b1 + dW_eff * (1.0 - b1)
        step_W = (e_look / bc1) / ((ly.v_W / bc2).sqrt() + 1e-8)

        ly.e_b.mul_(b1).add_(db_eff, alpha=1.0 - b1)
        ly.v_b.mul_(b2).addcmul_(db_eff, db_eff, value=1.0 - b2)
        step_b = (ly.e_b / bc1) / ((ly.v_b / bc2).sqrt() + 1e-8)

        if self.meta_strength > 0:
            w_prev = ly.W.clone()
            b_prev = ly.bias.clone()

        ly.W.mul_(1.0 - ly.lr * ly.wd).sub_(step_W, alpha=ly.lr)
        ly.bias.sub_(step_b, alpha=ly.lr)

        if self.meta_strength > 0:
            ly.running_imp.add_((dW_eff * (w_prev - ly.W)).clamp(min=0.0))
            ly.running_imp_b.add_((db_eff * (b_prev - ly.bias)).clamp(min=0.0))

        # Lean Kolen-Pollack reciprocal feedback update (zero weight transport!)
        ly.V_fb.mul_(1.0 - ly.lr * 4.0 * ly.wd).sub_(step_W.T, alpha=ly.lr * 2.0)


class BackpropFlowBaseline(nn.Module):
    """Gold-standard PyTorch Backprop+AdamW velocity network for Flow-Matching Image Generation."""
    def __init__(self, dims, lr=3e-3, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.norms = nn.ModuleList([nn.LayerNorm(dims[i + 1]) for i in range(len(dims) - 2)])
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=5e-4)

    def forward(self, x):
        h = x
        for i in range(len(self.layers) - 1):
            h_new = F.silu(self.norms[i](self.layers[i](h)))
            h = (h + h_new) * 0.7071 if h.shape[-1] == h_new.shape[-1] else h_new
        return self.layers[-1](h)

    def train_flow_step(self, x_in, v_target):
        self.opt.zero_grad(set_to_none=True)
        v_pred = self.forward(x_in)
        loss = F.mse_loss(v_pred, v_target)
        loss.backward()
        self.opt.step()
        return float(loss.item())


def run_flow_matching_benchmark(Xv_tr, yv_tr, Xv_va, yv_va):
    """
    Test 4: Rectified Flow-Matching Image Generation (16x16 images conditioned on class + time t).
    Exact same mathematical objective as VisualFlowCortex V6-1B!
    """
    D_img = Xv_tr.shape[1]  # 256 (16x16 image)
    n_cls = 8
    # Input = [x_t (256), t_sin/cos (8), class_oh (8)] = 272 -> [384, 384, 384] -> 256 velocity
    flow_dims = [D_img + 16, 384, 384, 384, D_img]

    def make_flow_batch(x1, y, g):
        B = x1.shape[0]
        x0 = torch.randn(x1.shape, generator=g)
        t = torch.rand((B, 1), generator=g)
        xt = (1.0 - t) * x0 + t * x1
        v_tgt = x1 - x0
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0]).unsqueeze(0) * math.pi
        t_emb = torch.cat([torch.sin(t * freqs), torch.cos(t * freqs)], dim=-1)  # (B, 8)
        c_emb = F.one_hot(y, n_cls).float()
        x_in = torch.cat([xt, t_emb, c_emb], dim=-1)
        return x_in, v_tgt

    print("\n=== TEST 4: Rectified Flow-Matching Image Generation (16x16 Visual Velocity Field) ===", flush=True)
    for label, m in [
        ("BioCorticalV4 (Spiking Zero-BP)", BioCorticalV4(flow_dims, max_burst=15, lgn_gain=3.5, lr=3.0e-3, wd=8.0e-3, vesicle_drop=0.0, seed=7)),
        ("Backprop+AdamW (Reference)",      BackpropFlowBaseline(flow_dims, lr=3.0e-3, seed=7)),
    ]:
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(123)
        for _ in range(40):
            p = torch.randperm(Xv_tr.shape[0], generator=g)
            for i in range(0, Xv_tr.shape[0], 64):
                xb, yb = Xv_tr[p[i:i+64]], yv_tr[p[i:i+64]]
                x_in, v_tgt = make_flow_batch(xb, yb, g)
                m.train_flow_step(x_in, v_tgt)
        dt = time.perf_counter() - t0

        # Evaluate flow-matching velocity MSE on held-out validation images!
        g_va = torch.Generator().manual_seed(999)
        va_mses = []
        with torch.no_grad():
            for _ in range(5):
                x_in_va, v_tgt_va = make_flow_batch(Xv_va, yv_va, g_va)
                v_pred_va = m.forward(x_in_va)
                va_mses.append(float(F.mse_loss(v_pred_va, v_tgt_va).item()))
        val_mse = sum(va_mses) / len(va_mses)
        print(f"  {label:32s} | val_flow_MSE={val_mse:.4f} | time={dt:.2f}s", flush=True)


if __name__ == "__main__":
    Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark()
    dims4 = [256, 192, 192, 192, 8]
    print("\n=== TEST 1: 4-Layer Nonlinear Vision (Accuracy + Speed) ===", flush=True)
    for label, m in [
        ("BioCorticalV4 (Spiking Zero-BP)", BioCorticalV4(dims4, max_burst=7, lgn_gain=3.0, lr=3.5e-3, wd=8.0e-3, vesicle_drop=0.06, label_smooth=0.05, seed=7)),
        ("Backprop+AdamW (Reference)",      BackpropBaseline(dims4, lr=3.0e-3, seed=7)),
    ]:
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(42)
        for _ in range(35):
            p = torch.randperm(Xv_tr.shape[0], generator=g)
            for i in range(0, Xv_tr.shape[0], 64):
                m.train_step(Xv_tr[p[i:i+64]], yv_tr[p[i:i+64]])
        dt = time.perf_counter() - t0
        tr_acc, _ = evaluate(m, Xv_tr, yv_tr)
        va_acc, va_loss = evaluate(m, Xv_va, yv_va)
        print(f"  {label:32s} | val_acc={va_acc:6.2f}% | val_loss={va_loss:.4f} | train_acc={tr_acc:6.2f}% | {dt:.2f}s", flush=True)

    dims8 = [256, 160, 160, 160, 160, 160, 160, 160, 8]
    print("\n=== TEST 2: Deep 8-Layer Vision (Credit Assignment + Speed) ===", flush=True)
    for label, m in [
        ("BioCorticalV4 (8L Spiking)",      BioCorticalV4(dims8, max_burst=7, lgn_gain=3.0, lr=2.8e-3, wd=8.0e-3, vesicle_drop=0.06, label_smooth=0.05, seed=7)),
        ("Backprop+AdamW (8L Reference)",   BackpropBaseline(dims8, lr=2.5e-3, seed=7)),
    ]:
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(42)
        for _ in range(30):
            p = torch.randperm(Xv_tr.shape[0], generator=g)
            for i in range(0, Xv_tr.shape[0], 64):
                m.train_step(Xv_tr[p[i:i+64]], yv_tr[p[i:i+64]])
        dt = time.perf_counter() - t0
        tr_acc, _ = evaluate(m, Xv_tr, yv_tr)
        va_acc, va_loss = evaluate(m, Xv_va, yv_va)
        print(f"  {label:32s} | val_acc={va_acc:6.2f}% | val_loss={va_loss:.4f} | train_acc={tr_acc:6.2f}% | {dt:.2f}s", flush=True)

    print("\n=== TEST 3: Lifelong Continual Learning (Classes 0-3 -> Sleep -> Classes 4-7) ===", flush=True)
    mA_tr, mB_tr = (yv_tr < 4), (yv_tr >= 4)
    mA_va, mB_va = (yv_va < 4), (yv_va >= 4)
    for label, m in [
        ("BioCorticalV4+LateLTP (NoRep)",   BioCorticalV4(dims4, max_burst=7, lgn_gain=3.0, lr=3.5e-3, wd=8.0e-3, meta_strength=0.28, vesicle_drop=0.05, hippocampus_cap=0, seed=7)),
        ("BioCorticalV4+HippSleep (Spk)",   BioCorticalV4(dims4, max_burst=7, lgn_gain=3.0, lr=3.5e-3, wd=8.0e-3, meta_strength=0.14, vesicle_drop=0.05, hippocampus_cap=128, seed=7)),
        ("Backprop+AdamW (Reference)",      BackpropBaseline(dims4, lr=3.0e-3, seed=7)),
    ]:
        g = torch.Generator().manual_seed(42)
        XA, yA = Xv_tr[mA_tr], yv_tr[mA_tr]
        XB, yB = Xv_tr[mB_tr], yv_tr[mB_tr]
        for _ in range(25):
            p = torch.randperm(XA.shape[0], generator=g)
            for i in range(0, XA.shape[0], 64):
                m.train_step(XA[p[i:i+64]], yA[p[i:i+64]])
        accA0, _ = evaluate(m, Xv_va[mA_va], yv_va[mA_va])
        if hasattr(m, "consolidate_memory"):
            m.consolidate_memory()
        for _ in range(25):
            p = torch.randperm(XB.shape[0], generator=g)
            for i in range(0, XB.shape[0], 64):
                m.train_step(XB[p[i:i+64]], yB[p[i:i+64]])
        accA1, _ = evaluate(m, Xv_va[mA_va], yv_va[mA_va])
        accB1, _ = evaluate(m, Xv_va[mB_va], yv_va[mB_va])
        print(f"  {label:32s} | TaskA {accA0:5.1f}% -> {accA1:5.1f}% | TaskB={accB1:5.1f}% | Avg={0.5*(accA1+accB1):5.1f}%", flush=True)

    run_flow_matching_benchmark(Xv_tr, yv_tr, Xv_va, yv_va)
