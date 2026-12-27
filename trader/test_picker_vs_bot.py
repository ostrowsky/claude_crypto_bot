"""picker-vs-bot-1227-spec.md section 4."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import picker_vs_bot as V         # noqa: E402

B = V.P.BAR_MS


class T(unittest.TestCase):
    def setUp(self):
        self.grid = np.arange(0, 21) * B
        self.px = {"A": np.exp(np.r_[np.arange(11) / 10, np.ones(10)])}      # rises by 1 over ten bars
        self.rises = {"A": [(0, 10 * B)]}

    def tr(self, a, b):
        return ("A", a * B, float(self.px["A"][a]), b * B, float(self.px["A"][b]))

    def test_growth_and_time(self):
        r = V.caught([self.tr(0, 5)], self.grid, self.px, self.rises)
        self.assertAlmostEqual(r["share"], 50.)
        self.assertAlmostEqual(r["days_in"], 5 / 6)
        self.assertAlmostEqual(r["per_100_days"], 50 / (5 / 6) * 100)

    def test_overlap_counts_once(self):
        r = V.caught([self.tr(0, 5), self.tr(2, 9)], self.grid, self.px, self.rises)
        self.assertAlmostEqual(r["share"], 50.)

    def test_decision(self):
        r = {"p_net": .9, "p_early": .9, "per_day_ratio": 1.1}
        self.assertEqual(V.verdict(r), "REPLACE")
        for k, v in (("p_net", .7), ("p_early", .7), ("per_day_ratio", .9)):
            self.assertEqual(V.verdict({**r, k: v}), "KEEP")


if __name__ == "__main__":
    unittest.main()
