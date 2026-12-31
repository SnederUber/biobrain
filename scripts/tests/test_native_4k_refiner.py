#!/usr/bin/env python3
"""Unit tests for Native4KRefiner (4x Neural Super-Resolution, cosine-feathered tiled 4K inference)."""

import os
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from native_4k_refiner import Native4KRefiner


class TestNative4KRefiner(unittest.TestCase):
    def test_tiled_4x_upscale_train_and_restore(self):
        with tempfile.TemporaryDirectory() as td:
            ref = Native4KRefiner(ckpt_dir=td, ch=16, num_blocks=2)
            ref.start(device_override="cpu", inference_only=False)
            # 2 training steps on synthetic 64x64 HR patches (16x16 LR -> 64x64 HR)
            x_hr = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            l1 = ref.train_step(x_hr)
            self.assertTrue(l1 == l1 and l1 >= 0.0)
            self.assertEqual(ref.steps, 1)
            self.assertTrue(ref.save_checkpoint())

            # Reload in inference_only mode and run tiled 4x upscale (48x48 -> 192x192)
            ref2 = Native4KRefiner(ckpt_dir=td, ch=16, num_blocks=2)
            ref2.start(device_override="cpu", inference_only=True)
            self.assertEqual(ref2.steps, 1)
            img = torch.rand(48, 48, 3)
            out = ref2.refine_4x_tiled(img, tile_size=32, overlap=8)
            self.assertEqual(tuple(out.shape), (192, 192, 3))
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
