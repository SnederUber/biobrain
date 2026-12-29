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
        m150 = v6.ScalableLatentDiT(tier="150m")
        m300 = v6.ScalableLatentDiT(tier="300m")
        p150 = sum(p.numel() for p in m150.parameters()) / 1e6
        p300 = sum(p.numel() for p in m300.parameters()) / 1e6
        self.assertGreater(p150, 120.0)
        self.assertLess(p150, 200.0)
        self.assertGreater(p300, 280.0)
        self.assertLess(p300, 380.0)

    def test_token_encoder_preserves_word_order(self):
        t1 = v6._encode_visual_token_ids("red hair blue eyes")
        t2 = v6._encode_visual_token_ids("blue hair red eyes")
        self.assertEqual(tuple(t1.shape), (v6.TEXT_MAX_LEN,))
        self.assertFalse(torch.equal(t1, t2))

    def test_vae_and_dit_shapes_with_and_without_tokens(self):
        vae = v6.NativeLatentVAE(base_ch=32, latent_ch=8)
        x = torch.randn(2, 3, 64, 64)
        recon, mu, logvar = vae(x)
        self.assertEqual(tuple(recon.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(mu.shape), (2, 8, 8, 8))
        self.assertEqual(tuple(logvar.shape), (2, 8, 8, 8))

        dit = v6.ScalableLatentDiT(tier="150m", latent_ch=8)
        out_legacy = dit(mu, torch.rand(2), torch.randn(2, 512))
        self.assertEqual(tuple(out_legacy.shape), (2, 8, 8, 8))

        toks = torch.stack([
            v6._encode_visual_token_ids("red hair anime girl"),
            v6._encode_visual_token_ids("cyberpunk neon skyline"),
        ])
        out_ca = dit(mu, torch.rand(2), torch.randn(2, 512), text_tokens=toks)
        self.assertEqual(tuple(out_ca.shape), (2, 8, 8, 8))

    def test_end_to_end_train_cached_latents_aspect_critic_and_restore(self):
        with tempfile.TemporaryDirectory() as td:
            vc = v6.VisualCortexV6(ckpt_dir=td, tier="150m", img_size=64)
            self.assertTrue(vc.start(device_override="cpu"))
            x = torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0)
            c = torch.randn(1, 512)
            toks = v6._encode_visual_token_ids("anime portrait detailed").unsqueeze(0)

            l_vae = vc.train_vae_step(x)
            l_dit = vc.train_dit_step(x, c, token_ids=toks)
            self.assertEqual(vc.vae_steps, 1)
            self.assertEqual(vc.dit_steps, 1)
            self.assertGreater(l_vae, 0.0)
            self.assertGreater(l_dit, 0.0)

            # Fast Stage-2 cached-latent training with gradient accumulation
            z_cached = vc.encode_latents_batch(x)
            self.assertEqual(tuple(z_cached.shape), (1, 8, 8, 8))
            vc.train_dit_step_latents(z_cached, c, token_ids=toks, grad_accum=2, accum_step=0)
            self.assertEqual(vc.dit_steps, 1)
            vc.train_dit_step_latents(z_cached, c, token_ids=toks, grad_accum=2, accum_step=1)
            self.assertEqual(vc.dit_steps, 2)

            self.assertTrue(vc.save_checkpoint())
            vc2 = v6.VisualCortexV6(ckpt_dir=td, tier="150m", img_size=64)
            self.assertTrue(vc2.start(device_override="cpu"))
            self.assertEqual(vc2.vae_steps, 1)
            self.assertEqual(vc2.dit_steps, 2)

            # Square + multi-draft critic + negative prompt
            im = vc2.imagine_v6("anime girl", neg_prompt="blurry", steps=2, seed=7, n_drafts=2)
            self.assertEqual(tuple(im.shape), (64, 64, 3))
            self.assertGreaterEqual(float(im.min()), 0.0)
            self.assertLessEqual(float(im.max()), 1.0)
            self.assertEqual(vc2.last_circuit_trace["candidates_evaluated"], 2)
            self.assertTrue(vc2.last_circuit_trace["neg_prompt"])

            # Widescreen 16:9 via 2D RoPE
            im_wide = vc2.imagine_v6("mountain sunset", steps=2, seed=11, aspect="16:9", n_drafts=1)
            self.assertGreater(im_wide.shape[1], im_wide.shape[0])


if __name__ == "__main__":
    unittest.main()
