import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import ckpt_io


class Box:
    def __init__(self, v):
        self.v = v


class Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.dir = self.td.name

    def tearDown(self):
        self.td.cleanup()

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_missing_returns_none(self):
        self.assertIsNone(ckpt_io.load(self.path("nope.pt")))
        self.assertEqual(os.listdir(self.dir), [])

    def test_plain_checkpoint_loads(self):
        p = self.path("a.pt")
        payload = {"t": torch.ones(3), "labels": ["x"], "stats": {"k": 1.5, "s": "y"}, "merges": [[1, 2, 3]]}
        torch.save(payload, p)
        data = ckpt_io.load(p)
        self.assertTrue(torch.equal(data["t"], torch.ones(3)))
        self.assertEqual(data["merges"], [[1, 2, 3]])
        self.assertTrue(os.path.exists(p))

    def test_pickle_payload_refused_and_preserved(self):
        p = self.path("evil.pt")
        torch.save({"x": Evil()}, p)
        with mock.patch("os.system") as sysmock:
            self.assertIsNone(ckpt_io.load(p))
            sysmock.assert_not_called()
        self.assertFalse(os.path.exists(p))
        kept = [f for f in os.listdir(self.dir) if f.startswith("evil.pt.unloaded-")]
        self.assertEqual(len(kept), 1)

    def test_corrupt_file_preserved(self):
        p = self.path("bad.pt")
        with open(p, "wb") as f:
            f.write(b"not a checkpoint")
        self.assertIsNone(ckpt_io.load(p))
        self.assertTrue(any(f.startswith("bad.pt.unloaded-") for f in os.listdir(self.dir)))

    def test_trust_env_allows_unsafe(self):
        p = self.path("box.pt")
        torch.save({"b": Box(5)}, p)
        with mock.patch.dict(os.environ, {"BIO_TRUST_CHECKPOINTS": "1"}):
            self.assertEqual(ckpt_io.load(p)["b"].v, 5)

    def test_non_dict_rejected(self):
        p = self.path("list.pt")
        torch.save([1, 2], p)
        self.assertIsNone(ckpt_io.load(p))
        self.assertTrue(any(f.startswith("list.pt.unloaded-") for f in os.listdir(self.dir)))


class PreserveTests(unittest.TestCase):
    def test_two_preserves_do_not_collide(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.pt")
            for _ in range(2):
                with open(p, "wb") as f:
                    f.write(b"x")
                self.assertIsNotNone(ckpt_io.preserve(p, "test"))
            self.assertEqual(len([f for f in os.listdir(d) if ".unloaded-" in f]), 2)

    def test_preserve_missing_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(ckpt_io.preserve(os.path.join(d, "none.pt"), "test"))


if __name__ == "__main__":
    unittest.main()
