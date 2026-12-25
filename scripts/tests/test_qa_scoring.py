import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qa_scoring


def row(i):
    return {
        "question": f"Which gas is number {i}?",
        "correct_answer": f"right {i}",
        "distractor1": f"wrong a {i}",
        "distractor2": f"wrong b {i}",
        "distractor3": f"wrong c {i}",
    }


class SciqChoicesTests(unittest.TestCase):
    def test_gold_points_at_correct_answer(self):
        for i in range(200):
            choices, gold = qa_scoring.sciq_choices(row(i))
            self.assertEqual(choices[gold], f"right {i}")
            self.assertEqual(sorted(choices), sorted([f"right {i}", f"wrong a {i}", f"wrong b {i}", f"wrong c {i}"]))

    def test_deterministic(self):
        self.assertEqual(qa_scoring.sciq_choices(row(3)), qa_scoring.sciq_choices(row(3)))

    def test_gold_position_is_spread(self):
        golds = [qa_scoring.sciq_choices(row(i))[1] for i in range(400)]
        for k in range(4):
            self.assertGreater(golds.count(k), 60)

    def test_always_first_picker_scores_near_chance(self):
        hits = sum(1 for i in range(400) if qa_scoring.sciq_choices(row(i))[1] == 0)
        self.assertLess(hits / 400, 0.35)


if __name__ == "__main__":
    unittest.main()
