#!/usr/bin/env python3
"""Unit tests for LiveBioCorticalMemory (1-shot CA3 recall, sleep consolidation, persistence)."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from bio_cortical_live import LiveBioCorticalMemory


class TestLiveBioCorticalMemory(unittest.TestCase):
    def test_one_shot_teach_recall_sleep_and_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            mem = LiveBioCorticalMemory(ckpt_dir=td, seed=7)
            res = mem.teach_one_shot(
                "my project codename",
                "The project codename is Aurora-9 running on Frankfurt L20.",
                tag="user_fact",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["engrams"], 1)

            # Immediate 1-shot recall on matching query
            hit = mem.recall("what is my project codename", min_sim=0.65)
            self.assertIsNotNone(hit)
            self.assertIn("Aurora-9", hit["value"])

            # Unrelated casual chat must NOT false-trigger!
            miss = mem.recall("how are you doing today", min_sim=0.72)
            self.assertIsNone(miss)

            # NREM/REM Sleep consolidation
            sl = mem.sleep_consolidate(ripple_cycles=6)
            self.assertTrue(sl["ok"])
            self.assertEqual(sl["sleep_cycles"], 1)

            # Persistence across restart
            mem2 = LiveBioCorticalMemory(ckpt_dir=td, seed=7)
            self.assertEqual(len(mem2.engrams), 1)
            self.assertEqual(mem2.sleep_cycles, 1)
            snap = mem2.snapshot()
            self.assertTrue(snap["zero_backprop"])
            self.assertGreater(snap["v_fb_align"], 0.70)


if __name__ == "__main__":
    unittest.main()
