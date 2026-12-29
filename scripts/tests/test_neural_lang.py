import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import torch
import neural_lang as nl


class NativeByteBPETests(unittest.TestCase):
    def test_lossless_roundtrip_code_and_unicode(self):
        bpe = nl.NativeByteBPE(max_vocab=1024)
        corpus = [
            "def sieve(limit):\n    primes = [True] * (limit + 1)\n    return primes\n"
        ] * 25 + ["neural plasticity dopamine serotonin hippocampus cortex"] * 25
        bpe.train(corpus, num_merges=120)
        sample = "def sieve(limit):\n    # café π = 3.14159\n    return [i for i in range(2, limit)]\n"
        ids = bpe.encode(sample)
        self.assertEqual(ids[0], 2)
        self.assertEqual(ids[-1], 3)
        self.assertEqual(bpe.decode(ids), sample)

        # Checkpoint state roundtrip preserves canonical merge ranks and exact encoding
        bpe2 = nl.NativeByteBPE(max_vocab=1024)
        bpe2.load_state_dict(bpe.state_dict())
        self.assertEqual(bpe2.encode(sample), ids)


class KSM20BV3Tests(unittest.TestCase):
    def _tiny_lm(self):
        bpe = nl.NativeByteBPE(max_vocab=512)
        bpe.train(["def add(a, b):\n    return a + b\n"] * 15, num_merges=40)
        lm = nl.SelfTrainedLangCortex(
            max_vocab=512, d_model=4096, nhead=32, num_layers=1, num_experts=4, max_seq=256
        )
        lm.bpe = bpe
        lm._build_model()
        lm.ready = True
        return lm

    def test_mla_kv_cache_matches_full_forward_exactly(self):
        lm = self._tiny_lm()
        lm.all_modules.eval()
        x = torch.tensor([[2, 12, 24, 36, 48, 60, 72]], dtype=torch.long)
        with torch.no_grad():
            full_logits = lm._forward(x, return_mtp=False)
            l_pre, caches = lm._forward(x[:, :4], return_mtp=False, use_cache=True)
            self.assertLess((full_logits[:, :4] - l_pre).abs().max().item(), 1e-4)
            # Compressed MLA cache dimension must be d_kv_latent=512 (not full d_model=4096)
            self.assertEqual(caches[0].shape[-1], 512)
            for pos in range(4, x.shape[1]):
                l_step, caches = lm._forward(x[:, pos : pos + 1], return_mtp=False, kv_caches=caches, use_cache=True)
                diff = (full_logits[:, pos : pos + 1] - l_step).abs().max().item()
                self.assertLess(diff, 1e-4)

    def test_stream_grpo_and_checkpoint_roundtrip(self):
        lm = self._tiny_lm()
        # Legacy max_words alias no longer raises TypeError
        out_legacy = lm.generate_thought("def add", max_words=6)
        self.assertIsInstance(out_legacy, str)

        # Batched KV-cached GRPO with KL regularization
        res = lm.grpo_step(
            "Compute 2 + 3 =",
            lambda _p, out: 1.0 if "5" in out else 0.1,
            group_size=2,
            max_tokens=4,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["grpo_steps"], 1)

        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(lm.save_checkpoint(td))
            lm2 = nl.SelfTrainedLangCortex(
                max_vocab=512, d_model=4096, nhead=32, num_layers=1, num_experts=4, max_seq=256
            )
            lm2._start_overnight_trainer = lambda: None
            self.assertTrue(lm2.load_checkpoint(td))
            self.assertEqual(lm2.grpo_steps, 1)


if __name__ == "__main__":
    unittest.main()
