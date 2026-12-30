#!/usr/bin/env python3
"""Unit tests for BioCorticalV5Deep (Deep 8-12 Layer Local Credit Assignment, Zero Backprop)."""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from bio_cortical_v5_deep import BioCorticalV5Deep
from local_brain_lab import evaluate, make_vision_benchmark


class TestBioCorticalV5Deep(unittest.TestCase):
    def test_spontaneous_ripple_aligns_without_weight_transport(self):
        dims12 = [64] + [64] * 11 + [8]
        net = BioCorticalV5Deep(dims12, lr=2.5e-3, wd=1e-2, seed=1)
        for ly in net.layers:
            self.assertFalse(ly.W.requires_grad)
            self.assertFalse(ly.V_fb.requires_grad)
            self.assertIsNot(ly.V_fb, ly.W)
        net.spontaneous_ripple_align(n_waves=12, batch_noise=128)
        mean_cos, min_cos = net.feedback_alignment_cosine()
        self.assertGreater(mean_cos, 0.85, f"Expected >0.85 local V_fb alignment across 12L, got {mean_cos:.3f}")
        self.assertGreater(min_cos, 0.75, f"Expected min >0.75 across all 12L, got {min_cos:.3f}")

    def test_deep_8_layer_credit_assignment_learns_cleanly(self):
        Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark(n_train=400, n_val=100)
        dims8 = [256] + [128] * 7 + [8]
        net = BioCorticalV5Deep(dims8, lr=3.0e-3, wd=1e-2, pulvinar_weight=0.22, seed=3)
        g = torch.Generator().manual_seed(0)
        for _ in range(18):
            p = torch.randperm(Xv_tr.shape[0], generator=g)
            for i in range(0, Xv_tr.shape[0], 64):
                net.train_step(Xv_tr[p[i:i+64]], yv_tr[p[i:i+64]])
        acc, loss = evaluate(net, Xv_va, yv_va)
        self.assertTrue(loss == loss and loss < 0.8, f"Expected low finite loss, got {loss}")
        self.assertGreater(acc, 75.0, f"Expected >75% on 8-layer vision, got {acc:.2f}%")


if __name__ == "__main__":
    unittest.main()
