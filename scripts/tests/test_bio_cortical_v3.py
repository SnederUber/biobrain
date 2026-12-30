#!/usr/bin/env python3
"""Unit tests for BioCorticalV3 (Fast Gamma-Burst Spiking Neocortex + Hippocampus)."""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from bio_cortical_v3 import BioCorticalV3
from local_brain_lab import evaluate, make_vision_benchmark


class TestBioCorticalV3(unittest.TestCase):
    def test_strictly_discrete_integer_spikes_and_zero_autograd(self):
        net = BioCorticalV3([16, 24, 24, 4], T=2, max_burst=4, lr=3.2e-3, seed=1)
        x = torch.randn(8, 16)
        S_in = net._encode_lgn_spikes(x, net.T)
        self.assertEqual(tuple(S_in.shape), (2, 8, 16))
        # Every LGN ON/OFF spike must be an exact discrete integer in [-max_burst, +max_burst]
        self.assertTrue(torch.equal(S_in, S_in.round()), "LGN spikes must be exact discrete integers")
        self.assertLessEqual(float(S_in.abs().max()), 4.0)
        for ly in net.layers:
            self.assertFalse(ly.W.requires_grad)
            self.assertFalse(ly.V_fb.requires_grad)
            self.assertFalse(ly.bias.requires_grad)

    def test_learns_nonlinear_benchmark_without_backprop(self):
        Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark(n_train=400, n_val=100)
        net = BioCorticalV3([256, 128, 128, 8], T=2, max_burst=4, lr=3.2e-3, wd=3.5e-3, seed=3)
        g = torch.Generator().manual_seed(0)
        for _ in range(20):
            p = torch.randperm(Xv_tr.shape[0], generator=g)
            for i in range(0, Xv_tr.shape[0], 64):
                net.train_step(Xv_tr[p[i:i+64]], yv_tr[p[i:i+64]])
        acc, loss = evaluate(net, Xv_va, yv_va)
        self.assertTrue(loss == loss and loss < 1.0, f"Expected finite low loss, got {loss}")
        self.assertGreater(acc, 80.0, f"Expected >80% val acc on 8-class vision, got {acc:.2f}%")

    def test_hippocampal_sleep_retains_task_a(self):
        Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark(n_train=400, n_val=100)
        mA_tr, mB_tr = (yv_tr < 4), (yv_tr >= 4)
        mA_va, mB_va = (yv_va < 4), (yv_va >= 4)
        net = BioCorticalV3([256, 128, 128, 8], T=2, max_burst=4, lr=3.2e-3, wd=3.5e-3, meta_strength=0.14, hippocampus_cap=64, seed=5)
        g = torch.Generator().manual_seed(0)
        for _ in range(15):
            p = torch.randperm(int(mA_tr.sum()), generator=g)
            XA, yA = Xv_tr[mA_tr][p], yv_tr[mA_tr][p]
            for i in range(0, XA.shape[0], 64):
                net.train_step(XA[i:i+64], yA[i:i+64])
        net.consolidate_memory()
        for _ in range(15):
            p = torch.randperm(int(mB_tr.sum()), generator=g)
            XB, yB = Xv_tr[mB_tr][p], yv_tr[mB_tr][p]
            for i in range(0, XB.shape[0], 64):
                net.train_step(XB[i:i+64], yB[i:i+64])
        accA, _ = evaluate(net, Xv_va[mA_va], yv_va[mA_va])
        accB, _ = evaluate(net, Xv_va[mB_va], yv_va[mB_va])
        self.assertGreater(accA, 65.0, f"Expected Task A retention >65%, got {accA:.2f}%")
        self.assertGreater(accB, 70.0, f"Expected Task B accuracy >70%, got {accB:.2f}%")


if __name__ == "__main__":
    unittest.main()
