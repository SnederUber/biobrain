#!/usr/bin/env python3
"""Unit tests for BioCorticalHuman (Pillar 1 World-Model, Pillar 2 1-Shot Hippocampus+Sleep, Pillar 3 Active Curiosity)."""

import os
import sys
import unittest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from bio_cortical_human import (
    BioCorticalHuman,
    PredictiveWorldModelCortex,
    make_physics_world_stream,
)
from local_brain_lab import evaluate, make_vision_benchmark


class TestBioCorticalHuman(unittest.TestCase):
    def test_pillar1_self_supervised_world_model(self):
        Xt_tr, At_tr, Xn_tr = make_physics_world_stream(n_steps=640, seed=1)
        Xt_va, At_va, Xn_va = make_physics_world_stream(n_steps=160, seed=99)
        static_mse = float(F.mse_loss(Xt_va, Xn_va).item())
        wm = PredictiveWorldModelCortex(state_dim=256, action_dim=2, hidden_dim=192, lr=3.5e-3, seed=7)
        g = torch.Generator().manual_seed(42)
        for _ in range(22):
            p = torch.randperm(Xt_tr.shape[0], generator=g)
            for i in range(0, Xt_tr.shape[0], 64):
                idx = p[i:i+64]
                wm.observe_and_learn(Xt_tr[idx], At_tr[idx], Xn_tr[idx])
        pred_va = wm.predict_next(Xt_va, At_va)
        wm_mse = float(F.mse_loss(pred_va, Xn_va).item())
        self.assertLess(wm_mse, static_mse * 0.60, f"Expected >40% MSE drop, got {wm_mse:.5f} vs {static_mse:.5f}")

    def test_pillar2_one_shot_and_sleep_consolidation(self):
        Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark(n_train=480, n_val=160)
        m_base_tr, m_base_va, m_nov_va = (yv_tr < 6), (yv_va < 6), (yv_va >= 6)
        idx6 = int((yv_tr == 6).nonzero(as_tuple=True)[0][0].item())
        idx7 = int((yv_tr == 7).nonzero(as_tuple=True)[0][0].item())
        X_1s = torch.stack([Xv_tr[idx6], Xv_tr[idx7]], dim=0)
        y_1s = torch.tensor([6, 7], dtype=torch.long)

        brain = BioCorticalHuman([256, 128, 128, 8], lr=3.5e-3, wd=8.0e-3, meta_strength=0.22, seed=7)
        XB, yB = Xv_tr[m_base_tr], yv_tr[m_base_tr]
        g = torch.Generator().manual_seed(42)
        for _ in range(15):
            p = torch.randperm(XB.shape[0], generator=g)
            for i in range(0, XB.shape[0], 64):
                brain.train_step(XB[p[i:i+64]], yB[p[i:i+64]])
        brain.learn_one_shot(X_1s, y_1s)
        brain.sleep_consolidate(ripple_cycles=15, batch_size=64)
        acc_old, _ = evaluate(brain, Xv_va[m_base_va], yv_va[m_base_va])
        acc_nov, _ = evaluate(brain, Xv_va[m_nov_va], yv_va[m_nov_va])
        self.assertGreater(acc_old, 80.0, f"Expected Old(0-5) >80%, got {acc_old:.1f}%")
        self.assertGreater(acc_nov, 20.0, f"Expected 1-shot Novel(6-7) >20%, got {acc_nov:.1f}%")

    def test_pillar3_active_curiosity_selection(self):
        Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark(n_train=320, n_val=80)
        brain = BioCorticalHuman([256, 96, 96, 8], lr=3.5e-3, wd=8.0e-3, seed=7)
        brain.train_step(Xv_tr[:32], yv_tr[:32])
        picks = brain.curiosity_select(Xv_tr[32:], k=16)
        self.assertEqual(tuple(picks.shape), (16,))
        self.assertEqual(brain.working_memory["queries_made"], 16)


if __name__ == "__main__":
    unittest.main()
