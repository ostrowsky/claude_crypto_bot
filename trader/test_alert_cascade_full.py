"""alert-cascade-1226-spec.md section 6, written before the first result."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import alert_cascade as C         # noqa: E402
import alert_cascade_full as F    # noqa: E402


class TestModelB(unittest.TestCase):
    def test_random_thinning_matches_every_month(self):
        p = F.month_share([1, 1, 1, 2, 2], [1, 0, 1, 1, 1], [0, 0, 1, 0, 0])
        self.assertEqual(p.tolist(), [.5, .5, 1., 1., 1.])

    def test_bypass_and_share_of_the_filtered_stream(self):
        rng = np.random.default_rng(3)
        t = np.sort(rng.integers(0, 300, 6000)) * C.DAY
        free, p = rng.random(6000) < .3, rng.random(6000)
        k = F.stream_keep(t, p, free, .35)
        self.assertTrue(k[free].all())
        self.assertAlmostEqual(k[~free & (t > 100 * C.DAY)].mean(), .35, delta=.05)

    def test_verdict(self):
        r = lambda g, m: {"B": {"cycles_kept": g, "cycles_random": 0.}, "best_1.5_a_day": {"net": 1., "p_money": .9, "money": m}}      # noqa: E731
        a = F.answers([r(5, 2)] + [r(1, 1)] * 4 + [r(9, 9)])
        self.assertTrue(a["Q4"] and a["Q5"])
        self.assertFalse(F.answers([r(5, 2)] + [r(6, 3)] * 5)["Q4"])


if __name__ == "__main__":
    unittest.main()
