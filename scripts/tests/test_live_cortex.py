import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import torch
import live_cortex as lc


class LiveCortexTests(unittest.TestCase):
    def _mini_cortex(self, hopfield_cap=4):
        return lc.LiveEmbodiedCortex(
            modules=2048,
            rank=64,
            tile_modules=512,
            hot_tile=1024,
            engram_cap=4096,
            hopfield_cap=hopfield_cap,
            hopfield_dim=128,
        )

    def test_hopfield_ring_buffer_and_dedup(self):
        c = self._mini_cortex(hopfield_cap=4)
        self.assertTrue(c.start(start_bg=False))
        for i in range(6):
            c.hopfield_store(f"concept_{i}", f"unique factual body number {i} about science")
        # True ring buffer keeps newest 4 entries instead of overwriting slot 0 forever
        self.assertEqual(len(c.hopfield_labels), 4)
        self.assertEqual(set(c.hopfield_labels), {"concept_2", "concept_3", "concept_4", "concept_5"})

        # Updating an existing label updates in place without evicting another entry
        c.hopfield_store("concept_4", "updated explanation of concept four")
        self.assertEqual(set(c.hopfield_labels), {"concept_2", "concept_3", "concept_4", "concept_5"})

    def test_checkpoint_persists_sparse_engrams_and_sem_encoder(self):
        with tempfile.TemporaryDirectory() as td:
            c = self._mini_cortex(hopfield_cap=8)
            self.assertTrue(c.start(ckpt_dir=td, start_bg=False))
            for i in range(7):
                c.train_predictive_pair(f"topic_{i}", f"neuroscience memory trace {i} dopamine synapse")
            nz_before = int((c.engram_delta.abs().sum(dim=1) > 0).sum().item())
            self.assertGreater(nz_before, 0)
            sem_w = c.sem_enc[0].weight.detach().clone()
            self.assertTrue(c.save_checkpoint(td))

            c2 = self._mini_cortex(hopfield_cap=8)
            self.assertTrue(c2.start(ckpt_dir=td, start_bg=False))
            self.assertEqual(c2.hopfield_labels, c.hopfield_labels)
            self.assertEqual(c2._hopfield_cursor, c._hopfield_cursor)
            self.assertEqual(int((c2.engram_delta.abs().sum(dim=1) > 0).sum().item()), nz_before)
            self.assertTrue(torch.allclose(c2.sem_enc[0].weight, sem_w))

            rec = c2.hopfield_recall("topic_6 dopamine synapse", top_k=3)
            self.assertTrue(rec)
            self.assertEqual(rec[0][0], "topic_6")

            res = c2.perceive_and_think("explain dopamine plasticity", deep=False)
            self.assertIsNotNone(res)
            self.assertGreater(res["spikes"], 0)


if __name__ == "__main__":
    unittest.main()
