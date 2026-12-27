"""quiet-riser-1227-spec.md section 4."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet_riser as Q           # noqa: E402


class T(unittest.TestCase):
    def test_fifths_of_a_day(self):
        day = np.repeat([0, 1], [25, 10])
        x = np.r_[np.arange(25.)[::-1], np.arange(10.)]
        g = Q.fifth(day, x)
        self.assertEqual(g[0], 5)
        self.assertEqual(g[24], 1)
        self.assertEqual([int((g[:25] == k).sum()) for k in range(1, 6)], [5] * 5)
        self.assertTrue((g[25:] == 0).all())                      # fewer than 20 coins: no group

    def test_missing_values_get_no_fifth(self):
        x = np.r_[np.full(3, np.nan), np.arange(30.)]
        g = Q.fifth(np.zeros(33, int), x)
        self.assertTrue((g[:3] == 0).all())
        self.assertEqual(g[3], 1)

    def test_rule_needs_both(self):
        self.assertEqual(Q.rule(np.array([4, 4, 3, 0]), np.array([2, 1, 2, 2])).tolist(), [True, False, False, False])

    def test_same_cut_on_both_sides(self):
        a, b = Q.without_best(np.r_[np.zeros(98), 100., 50.], [np.r_[np.zeros(49), 10.]] * 100)
        self.assertEqual(a, 0.)
        self.assertEqual(b, 0.)

    def test_answer_needs_every_condition(self):
        r = {"p_money": .8, "net": .1, "above_fair": 16, "years_up": 4, "money_without_best": .1, "rank_books": .8}
        self.assertTrue(Q.passes(r))
        for k, v in {"p_money": .79, "net": -.1, "above_fair": 15, "years_up": 3, "money_without_best": -.1, "rank_books": .79}.items():
            self.assertFalse(Q.passes({**r, k: v}), k)


if __name__ == "__main__":
    unittest.main()
