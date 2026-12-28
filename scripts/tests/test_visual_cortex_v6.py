import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import torch
import visual_cortex_v6 as v6


class VisualCortexV6Tests(unittest.TestCase):
    def test_tier_param_counts_scale_cleanly(self):
        # Verify architecture builds cleanly and parameter counts match expected tiers
        m150 = v6.ScalableLatentDiT(tier="150m")
        m300 = v6.ScalableLatentDiT(tier="300m")
        p150 = sum(p.numel() for p in m150.parameters()) / 1e6
        p300 = sum(p.numel() for p in m300.parameters()) / 1e6
        self.assertGreater(p150, 120.0)
        self.assertLess(p150, 200.0)
        self.assertGreater(p300, 280.0)
        self.assertLess(p300, 380.0)

    def test_vae_and_dit_shapes(self):
        vae = v6.NativeLatentVAE(base_ch=32, latent_ch=8)
        x = torch.randn(2, 3, 64, 64)
        recon, mu, logvar = vae(x)
        self.assertEqual(tuple(recon.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(mu.shape), (2, 8, 8, 8))
        self.assertEqual(tuple(logvar.shape), (2, 8, 8, 8))

        dit = v6.ScalableLatentDiT(tier="150m", latent_ch=8)
        out = dit(mu, torch.rand(2), torch.randn(2, 512))
        self.assertEqual(tuple(out.shape), (2, 8, 8, 8))

    def test_end_to_end_train_save_restore_and_imagine(self):
        with tempfile.TemporaryDirectory() as td:
            vc = v6.VisualCortexV6(ckpt_dir=td, tier="150m", img_size=64)
            self.assertTrue(vc.start(device_override="cpu"))
            x = torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0)
            c = torch.randn(1, 512)
            l_vae = vc.train_vae_step(x)
            l_dit = vc.train_dit_step(x, c)
            self.assertEqual(vc.vae_steps, 1)
            self.assertEqual(vc.dit_steps, 1)
            self.assertGreater(l_vae, 0.0)
            self.assertGreater(l_dit, 0.0)

            self.assertTrue(vc.save_checkpoint())
            vc2 = v6.VisualCortexV6(ckpt_dir=td, tier="150m", img_size=64)
            self.assertTrue(vc2.start(device_override="cpu"))
            self.assertEqual(vc2.vae_steps, 1)
            self.assertEqual(vc2.dit_steps, 1)

            im = vc2.imagine_v6("anime girl", steps=2, seed=7)
            self.assertEqual(tuple(im.shape), (64, 64, 3))
            self.assertGreaterEqual(float(im.min()), 0.0)
            self.assertLessEqual(float(im.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
