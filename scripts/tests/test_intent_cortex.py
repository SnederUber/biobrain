import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import intent_cortex as ic


class IntentCortexTests(unittest.TestCase):
    def test_art_natural_phrasing(self):
        r = ic.classify_intent("can you whip up a portrait picture of an anime girl in 4k")
        self.assertEqual(r["intent"], "art_generation")

    def test_automation_natural_phrasing(self):
        r = ic.classify_intent("automate checking my api uptime every 5 minutes and ping a discord webhook")
        self.assertEqual(r["intent"], "code_automation")

    def test_business_natural_phrasing(self):
        r = ic.classify_intent("calculate our CAC, LTV, ROAS and startup cash runway")
        self.assertEqual(r["intent"], "business_marketing")

    def test_math_natural_phrasing(self):
        r = ic.classify_intent("prove that n^5 - n is divisible by 30 for every integer")
        self.assertEqual(r["intent"], "math_proof")

    def test_knowledge_natural_phrasing(self):
        r = ic.classify_intent("why do airplanes stay in the air and how is that different from rockets")
        self.assertEqual(r["intent"], "knowledge_reasoning")

    def test_repair_natural_phrasing(self):
        r = ic.classify_intent("fix this broken python code:\n```python\nprint(1/0)\n```")
        self.assertEqual(r["intent"], "code_repair")

    def test_social_natural_phrasing(self):
        r = ic.classify_intent("hey paul how are you doing today")
        self.assertEqual(r["intent"], "social_memory")


if __name__ == "__main__":
    unittest.main()
