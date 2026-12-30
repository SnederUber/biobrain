#!/usr/bin/env python3
"""Unit tests for BioCorticalV3 (100% Spiking Real-Time Neocortex + Hippocampus)."""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from bio_cortical_v3 import BioCorticalV3
from local_brain_lab import evaluate, make_vision_benchmark


class TestBioCorticalV3(unittest.TestCase):
    def test_strictly_binary_spikes_and_zero_autograd(self):
        net = BioCorticalV3([16, 24, 24, 4], T=10, lr=4e-3, seed=1)
        x = torch.randn(8, 16)
        S_in = net._encode_thalamic_spikes(x, net.T)
        self.assertEqual(tuple(S_in.shape), (10, 8, 32))
        unique_vals = set(S_in.unique().tolist())
        self.assertTrue(unique_vals.issubset({0.0, 1.0}), f"Expected binary spikes, got {unique_vals}")
        for ly in net.layers:
            self.assertFalse(ly.W.requires_grad)
            self.assertFalse(ly.V_fb.requires_grad)
            self.assertFalse(ly.bias.requires_grad)

    def test_learns_nonlinear_benchmark_without_backprop(self):
        Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark(n_train=320, n_val=80)
        net = BioCorticalV3([256, 96, 96, 8], T=12, lr=4e-3, wd=1e-2, seed=3)
        g = torch.Generator().manual_seed(0)
        for _ in range(15):
            p = torch.randperm(Xv_tr.shape[0], generator=g)
            for i in range(0, Xv_tr.shape[0], 64):
                net.train_step(Xv_tr[p[i:i+64]], yv_tr[p[i:i+64]])
        acc, loss = evaluate(net, Xv_va, yv_va)
        self.assertTrue(loss == loss and loss < 1.8, f"Expected finite low loss, got {loss}")
        self.assertGreater(acc, 55.0, f"Expected >55% val acc on 8-class vision, got {acc:.2f}%")

    def test_hippocampal_sleep_retains_task_a(self):
        Xv_tr, yv_tr, Xv_va, yv_va = make_vision_benchmark(n_train=320, n_val=80)
        mA_tr, mB_tr = (yv_tr < 4), (yv_tr >= 4)
        mA_va, mB_va = (yv_va < 4), (yv_va >= 4)
        net = BioCorticalV3([256, 96, 96, 8], T=12, lr=4e-3, wd=1e-2, meta_strength=0.12, hippocampus_cap=64, seed=5)
        g = torch.Generator().manual_seed(0)
        for _ in range(12):
            p = torch.randperm(int(mA_tr.sum()), generator=g)
            XA, yA = Xv_tr[mA_tr][p], yv_tr[mA_tr][p]
            for i in range(0, XA.shape[0], 64):
                net.train_step(XA[i:i+64], yA[i:i+64])
        net.consolidate_memory()
        for _ in range(12):
            p = torch.randperm(int(mB_tr.sum()), generator=g)
            XB, yB = Xv_tr[mB_tr][p], yv_tr[mB_tr][p]
            for i in range(0, XB.shape[0], 64):
                net.train_step(XB[i:i+64], yB[i:i+64])
        accA, _ = evaluate(net, Xv_va[mA_va], yv_va[mA_va])
        accB, _ = evaluate(net, Xv_va[mB_va], yv_va[mB_va])
        self.assertGreater(accA, 35.0, f"Expected Task A retention >35%, got {accA:.2f}%")
        self.assertGreater(accB, 45.0, f"Expected Task B accuracy >45%, got {accB:.2f}%")


if __name__ == "__main__":
    unittest.main()
