"""bot-signals-patient-exit-1227-spec.md section 5."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patient_exit as X          # noqa: E402

B = X.P.BAR_MS


class T(unittest.TestCase):
    def test_first_bar_is_not_before_the_signal(self):
        t = np.arange(10) * B
        self.assertEqual(X.first_bar(t, 3 * B), 3)
        self.assertEqual(X.first_bar(t, 3 * B + 1), 4)
        self.assertEqual(X.first_bar(t, 9 * B + 1), -1)

    def test_signals_of_a_held_coin_are_skipped(self):
        tr = [("A", 0, 10), ("A", 5, 20), ("B", 5, 9), ("A", 10, 30)]
        self.assertEqual(X.one_a_coin([a for a, _, _ in tr], [b for _, b, _ in tr], [c for *_, c in tr]), [0, 2, 3])

    def test_book_with_standing_prices_loses_only_costs(self):
        grid = np.arange(20) * B
        px = {"A": np.ones(20), "B": np.ones(20)}
        tr = [("A", 1 * B + 5, 1., 6 * B + 5, 1.), ("B", 2 * B + 5, 1., 8 * B, 1.)]
        eq, inv, took = X.book(tr, grid, px, slots=2)
        self.assertEqual(took, [0, 1])
        lost = 1 - X.P.KEEP
        self.assertAlmostEqual(eq[-1], 1 - lost, places=4)
        self.assertAlmostEqual(inv[3], 1., places=6)
        self.assertEqual(inv[-1], 0)

    def test_book_gain_and_slots(self):
        grid = np.arange(10) * B
        px = {c: np.linspace(1, 1.9, 10) for c in "ABC"}
        tr = [(c, B + 1, 1.1, 5 * B, 1.5) for c in "ABC"]
        eq, inv, took = X.book(tr, grid, px, slots=2)
        self.assertEqual(len(took), 2)
        self.assertAlmostEqual(eq[-1], 1.5 / 1.1 * X.P.KEEP, places=6)
        self.assertLessEqual(inv.max(), 1 + 1e-9)

    def test_slot_and_coin_are_free_again_after_the_sale(self):
        grid = np.arange(10) * B
        tr = [("A", 1, 1., 2 * B, 1.), ("A", B, 1., 3 * B, 1.), ("A", 2 * B, 1., 4 * B, 1.)]
        self.assertEqual(X.book(tr, grid, {"A": np.ones(10)}, slots=1)[2], [0, 2])

    def test_kept_share_of_a_rise(self):
        lg = np.log(np.linspace(1, 2, 11))
        self.assertAlmostEqual(X.kept(lg, 0, 10, [(0, 10)]), 1.)
        self.assertEqual(X.kept(lg, 0, 5, [(6, 9)]), 0.)
        self.assertAlmostEqual(X.kept(lg, 0, 10, [(0, 5), (5, 10)]), 1.)

    def test_rise_before_the_purchase_is_not_counted(self):
        """A trade bought inside a bar must not get the part of that bar before the purchase."""
        lg = np.log(np.linspace(1, 2, 11))
        half = float(lg[3] + lg[4]) / 2
        self.assertAlmostEqual(X.kept(lg, 0, 10, [(3, 4, half, float(lg[4]))]), float(lg[4] - half) / float(lg[10]))
        self.assertAlmostEqual(X.kept(lg, 5, 10, [(3, 10, 0., float(lg[10]))]), 1.)

    def test_answers_need_every_condition(self):
        r = {"net": .1, "p_book": .8, "fall": 50., "fall_current": 41., "p_money": .8, "rank_random": .8}
        self.assertEqual(X.answers(r), {"EXIT": True, "SIGNAL": True})
        for k, v in {"net": -.1, "p_book": .79, "fall": 52.}.items():
            self.assertFalse(X.answers({**r, k: v})["EXIT"])
        for k in ("p_money", "rank_random"):
            self.assertFalse(X.answers({**r, k: .79})["SIGNAL"])


if __name__ == "__main__":
    unittest.main()
