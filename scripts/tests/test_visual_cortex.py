import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import visual_cortex as vc


def png_bytes(im, **kw):
    buf = io.BytesIO()
    im.save(buf, format=kw.pop("fmt", "PNG"), **kw)
    return buf.getvalue()


def make_cortex(d):
    c = vc.VisualLearningCortex(ckpt_dir=d)
    c.start(background=False)
    return c


class ImportTests(unittest.TestCase):
    def test_imports_without_torch(self):
        code = "import sys; sys.modules['torch'] = None; sys.path.insert(0, %r); import visual_cortex as v; c = v.VisualLearningCortex(%r); print(c.start())" % (HERE, tempfile.gettempdir())
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "False")


class ModelTests(unittest.TestCase):
    def test_time_embedding_separates_noise_levels(self):
        m = vc.RectifiedFlowDiTUNetV4()
        e = m.time_embed(torch.tensor([0.0, 0.1, 0.5, 1.0]))
        sim = F.cosine_similarity(e.unsqueeze(1), e.unsqueeze(0), dim=-1)
        self.assertLess(float(sim[1, 2]), 0.9)
        self.assertLess(float(sim[0, 3]), 0.9)

    def test_forward_shape(self):
        m = vc.RectifiedFlowDiTUNetV4()
        out = m(torch.randn(2, 3, 256, 256), torch.rand(2), torch.randn(2, 512))
        self.assertEqual(tuple(out.shape), (2, 3, 256, 256))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.d = self.td.name

    def tearDown(self):
        self.td.cleanup()

    def test_roundtrip_and_time_scale_saved(self):
        c = make_cortex(self.d)
        with torch.no_grad():
            c.model.in_conv.weight.add_(0.5)
        c.flow_steps = 77
        self.assertTrue(c.save_checkpoint())
        data = torch.load(c.flow_ckpt_path, weights_only=True)
        self.assertEqual(data["time_scale"], vc.TIME_SCALE)
        c2 = make_cortex(self.d)
        self.assertEqual(c2.flow_steps, 77)
        self.assertTrue(torch.equal(c2.model.in_conv.weight, c.model.in_conv.weight))

    def test_legacy_checkpoint_keeps_unscaled_time(self):
        c = make_cortex(self.d)
        state = {k: v.cpu() for k, v in c.model.state_dict().items()}
        torch.save({"flow_steps": 5, "flow_loss_ema": 0.3, "state": state, "ema_state": state}, c.flow_ckpt_path)
        c2 = make_cortex(self.d)
        self.assertEqual(c2.model.time_scale, 1.0)
        self.assertEqual(c2.ema_model.time_scale, 1.0)
        self.assertEqual(c2.flow_steps, 5)

    def test_mismatched_checkpoint_is_kept_not_overwritten(self):
        c = make_cortex(self.d)
        state = {k: v.cpu() for k, v in c.model.state_dict().items()}
        state["in_conv.weight"] = torch.zeros(3, 3, 3, 3)
        torch.save({"flow_steps": 9, "state": state, "ema_state": state, "time_scale": vc.TIME_SCALE}, c.flow_ckpt_path)
        c2 = make_cortex(self.d)
        self.assertEqual(c2.flow_steps, 0)
        self.assertFalse(os.path.exists(c.flow_ckpt_path))
        self.assertTrue(any(".unloaded-" in f for f in os.listdir(self.d)))

    def test_concurrent_saves_do_not_collide(self):
        import threading
        c = make_cortex(self.d)
        errs = []

        def go():
            try:
                c.save_checkpoint()
            except Exception as e:
                errs.append(e)

        ts = [threading.Thread(target=go) for _ in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errs, [])
        self.assertIsNotNone(torch.load(c.flow_ckpt_path, weights_only=True))


class LearnTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.c = make_cortex(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def bank_img(self):
        return self.c.train_bank[-1][0]

    def test_bank_is_uint8(self):
        self.c.learn_from_image(png_bytes(Image.new("RGB", (64, 64), (10, 20, 30))), "a.png", train_steps=0)
        self.assertEqual(self.bank_img().dtype, torch.uint8)
        self.assertEqual(tuple(self.bank_img().shape), (3, 256, 256))

    def test_exif_rotation_applied(self):
        im = Image.new("RGB", (80, 40), (200, 0, 0))
        ex = Image.Exif()
        ex[0x0112] = 6
        self.c.learn_from_image(png_bytes(im, fmt="JPEG", exif=ex.tobytes()), "rot.jpg", train_steps=0)
        rec = self.c.concepts[-1]
        self.assertEqual((rec["w"], rec["h"]), (40, 80))

    def test_transparent_becomes_white(self):
        self.c.learn_from_image(png_bytes(Image.new("RGBA", (32, 32), (0, 0, 0, 0))), "t.png", train_steps=0)
        self.assertGreater(int(self.bank_img().min()), 250)

    def test_non_square_is_center_cropped(self):
        im = Image.new("RGB", (300, 100), (255, 0, 0))
        im.paste((0, 255, 0), (100, 0, 200, 100))
        self.c.learn_from_image(png_bytes(im), "wide.png", train_steps=0)
        img = self.bank_img().float()
        self.assertGreater(float(img[1].mean()), 240)
        self.assertLess(float(img[0].mean()), 15)

    def test_same_label_same_second_gets_unique_files(self):
        raw = png_bytes(Image.new("RGB", (16, 16)))
        with mock.patch("time.time", return_value=1700000000.0):
            self.c.learn_from_image(raw, "x.png", label="cat", train_steps=0)
            self.c.learn_from_image(raw, "x.png", label="cat", train_steps=0)
        files = [r["file"] for r in self.c.concepts]
        self.assertEqual(len(set(files)), 2)
        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(self.c.cdir, f)))

    def test_trimmed_concepts_delete_their_files(self):
        self.c.max_concepts = 2
        raw = png_bytes(Image.new("RGB", (16, 16)))
        for i in range(4):
            self.c.learn_from_image(raw, f"{i}.png", label=f"thing {i}", train_steps=0)
        self.assertEqual(len(self.c.concepts), 2)
        self.assertEqual(sorted(os.listdir(self.c.cdir)), sorted(r["file"] for r in self.c.concepts))

    def test_oversized_image_rejected(self):
        with mock.patch.object(vc, "MAX_PIXELS", 1000):
            with self.assertRaises(ValueError):
                self.c.learn_from_image(png_bytes(Image.new("RGB", (100, 100))), "big.png", train_steps=0)

    def test_pair_steps_discard_partial_accumulation(self):
        self.c._accum_idx = 1
        before = self.c.flow_steps
        self.c.learn_from_image(png_bytes(Image.new("RGB", (32, 32), (90, 90, 90))), "g.png", train_steps=1)
        self.assertEqual(self.c._accum_idx, 0)
        self.assertEqual(self.c.flow_steps, before + 1)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.c = make_cortex(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_uploads_mixed_into_disk_training(self):
        d = os.path.join(self.td.name, "ds")
        os.makedirs(d)
        for i in range(4):
            Image.new("RGB", (32, 32), (0, 0, 255)).save(os.path.join(d, f"sky_{i}.png"))
        self.c.disk_index = [(os.path.join(d, f), "sky") for f in os.listdir(d)]
        self.c.learn_from_image(png_bytes(Image.new("RGB", (32, 32), (255, 0, 0))), "red.png", label="red", train_steps=0)
        random_state = vc.random.getstate()
        vc.random.seed(1)
        sources = [self.c._sample_batch()[2] for _ in range(60)]
        vc.random.setstate(random_state)
        self.assertIn("bank", sources)
        self.assertIn("disk", sources)

    def test_batch_is_float_in_range(self):
        self.c.learn_from_image(png_bytes(Image.new("RGB", (32, 32), (255, 255, 255))), "w.png", train_steps=0)
        x0, c, _ = self.c._sample_batch()
        self.assertEqual(x0.dtype, torch.float32)
        self.assertLessEqual(float(x0.max()), 1.0)
        self.assertGreaterEqual(float(x0.min()), -1.0)
        self.assertEqual(c.shape[-1], 512)

    def test_train_step_batch_runs(self):
        self.c.learn_from_image(png_bytes(Image.new("RGB", (32, 32), (40, 80, 120))), "b.png", train_steps=0)
        x0, c, _ = self.c._sample_batch()
        for _ in range(self.c.grad_accum):
            self.c._train_step_batch(x0[:1], c[:1])
        self.assertEqual(self.c.flow_steps, 1)

    def test_imagine_returns_image(self):
        out = self.c.imagine_from_scratch("a red cat", steps=2, seed=3)
        self.assertEqual(tuple(out.shape), (256, 256, 3))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertIsInstance(self.c.last_circuit_trace, dict)
        self.assertIn("final_score", self.c.last_circuit_trace)

    def test_brain_circuit_critic_prefers_structured_color_over_flat_gray(self):
        flat_gray = torch.zeros((1, 3, 64, 64))
        # Structured colorful portrait-like center patch
        vibrant = torch.full((1, 3, 64, 64), -0.4)
        vibrant[:, 0, 12:52, 16:48] = 0.85
        vibrant[:, 1, 20:44, 22:42] = 0.35
        vibrant[:, 2, 14:30, 18:46] = -0.6
        batch = torch.cat([flat_gray, vibrant], dim=0)
        scores, details = self.c._critic_score_batch(batch, is_portrait=True)
        self.assertGreater(float(scores[1].item()), float(scores[0].item()))
        self.assertGreater(details[1]["edge"], details[0]["edge"])
        self.assertGreater(details[1]["sat"], details[0]["sat"])


class ErrorLogTests(unittest.TestCase):
    def test_rate_limited(self):
        with tempfile.TemporaryDirectory() as d:
            c = vc.VisualLearningCortex(ckpt_dir=d)
            with mock.patch("builtins.print") as p:
                for _ in range(5):
                    c._log_err("train", RuntimeError("boom"))
                self.assertEqual(p.call_count, 1)
            self.assertEqual(c.error_count, 5)


if __name__ == "__main__":
    unittest.main()
