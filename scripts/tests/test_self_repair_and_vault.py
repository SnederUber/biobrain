import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import self_repair_agent as sra


class SelfRepairTests(unittest.TestCase):
    def test_repairs_missing_import_and_colon(self):
        buggy = "def hyp(a, b)\n    return math.sqrt(a*a + b*b)\nprint(int(hyp(3, 4)))\n"
        rep = sra.run_autonomous_repair(buggy, lang="python", max_turns=4)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["stdout"].strip(), "5")

    def test_repairs_identifier_typo(self):
        buggy = "total_value = 42\nprint(total_valeu)\n"
        rep = sra.run_autonomous_repair(buggy, lang="python", max_turns=3)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["stdout"].strip(), "42")

    def test_repairs_zero_division_and_key_error(self):
        buggy = "cfg = {'a': 10}\nval = cfg['missing']\nx = 100 / 0\nprint('ok', val, x)\n"
        rep = sra.run_autonomous_repair(buggy, lang="python", max_turns=4)
        self.assertTrue(rep["ok"], rep)
        self.assertIn("ok", rep["stdout"])

    def test_extract_code_block_languages(self):
        lang, body = sra.extract_code_block_from_prompt("please fix:\n```python3\nprint(1)\n```")
        self.assertEqual(lang, "python")
        self.assertEqual(body, "print(1)")

        lang2, body2 = sra.extract_code_block_from_prompt("debug:\n```c++20\nint main(){}\n```")
        self.assertEqual(lang2, "cpp")
        self.assertEqual(body2, "int main(){}")


class FirmKnowledgeVaultTests(unittest.TestCase):
    def test_bm25_ranking_and_delete(self):
        with tempfile.TemporaryDirectory() as td:
            vault = sra.FirmKnowledgeVault(td)
            vault.ingest_file(
                "general_notes.md",
                b"Our company builds software tools and runs quarterly meetings about general workflow improvements.",
            )
            vault.ingest_file(
                "billing_policy.md",
                b"Enterprise annual invoice net-30 payment terms include a 12 percent volume discount for multi-year contracts.",
            )
            hits = vault.query("enterprise invoice net-30 volume discount", top_k=2)
            self.assertTrue(hits)
            self.assertEqual(hits[0][1], "billing_policy.md")
            self.assertGreater(hits[0][0], 0.5)

            self.assertTrue(vault.delete_doc("billing_policy.md"))
            self.assertFalse(vault.delete_doc("billing_policy.md"))
            self.assertEqual(vault.summary()["doc_count"], 1)


if __name__ == "__main__":
    unittest.main()
