"""extended-coin-filter-1227-spec.md section 4."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extended_filter as X       # noqa: E402


class T(unittest.TestCase):
    def test_leaders_are_ranked_before_the_watchlist(self):
        rec = [{"utc_day": "d1", "symbol": f"S{i}", "eod_return_pct": 100 - i, "open": 1.} for i in range(60)]
        rec += [{"utc_day": "d2", "symbol": f"S{i}", "eod_return_pct": 100 - i, "open": 1.} for i in range(25)]
        self.assertEqual(X.leaders(rec, {"S3", "S19", "S20"}), {("d1", "S3"): 1., ("d1", "S19"): 1.})

    def test_reach_counts_a_target_once(self):
        target = np.array(["a", "a", "", "b"], object)
        self.assertEqual(X.reach(target, np.ones(4, bool)), 2)
        self.assertIs(type(X.reach(target, np.ones(4, bool))), int)
        self.assertEqual(X.reach(target, np.array([True, False, True, False])), 1)

    def test_random_removal_keeps_the_number_of_a_month(self):
        month = np.repeat([1, 2], [50, 30])
        gone = np.r_[np.ones(10, bool), np.zeros(65, bool), np.ones(5, bool)]
        k = X.random_keep(month, gone, np.random.default_rng(1))
        self.assertEqual([(~k[month == m]).sum() for m in (1, 2)], [10, 5])

    def test_decision(self):
        r = {"p_money": .8, "early_kept": 10., "early_all": 10., "leaders_lost": 5, "leaders_lost_random": 5}
        self.assertEqual(X.verdict(r), "SHADOW_WORTH")
        self.assertEqual(X.verdict({**r, "leaders_lost": 6}), "TRADE_OFF")
        self.assertEqual(X.verdict({**r, "p_money": .7}), "NOT_PASSED")
        self.assertEqual(X.verdict({**r, "early_kept": 9.}), "NOT_PASSED")


if __name__ == "__main__":
    unittest.main()
