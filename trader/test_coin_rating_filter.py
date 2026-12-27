"""coin-rating-filter-1227-spec.md section 5."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coin_rating_filter as C    # noqa: E402
import test_regime_cascade as TR  # noqa: E402

R = C.R


class T(unittest.TestCase):
    def test_rating_is_causal_and_covers_the_last_days(self):
        p, q = TR.history(.004, 40)
        own = np.arange(40) < 30
        a = C.rating(p, q, own, 2023)
        d = R._day("2023-06-01")
        p2 = p.copy()
        p2[d + 1:] *= np.random.default_rng(3).lognormal(0, .3, p2[d + 1:].shape)
        np.testing.assert_array_equal(a[:d + 1], C.rating(p2, q, own, 2023)[:d + 1])
        self.assertTrue(np.isfinite(a[-1, :30]).all())
        self.assertTrue(np.isnan(a[:, 30:]).all())
        self.assertTrue(np.isnan(a[:R._day("2023-01-01")]).all())
        self.assertAlmostEqual(float(np.nanmean(a[-1])), .5)
        self.assertEqual(int((a[-1, :30] < .5).sum()), 15)

    def test_planted_link_is_rated_high(self):
        p, q = TR.history(0., 40, seed=7)
        for i in range(8, len(p)):                                 # yesterday's risers go on
            s = np.log(p[i - 1] / p[i - 2])
            p[i:] *= np.exp(.02 * np.sign(s - np.median(s)))
        a, y = C.rating(p, q, np.ones(40, bool), 2023), R.M.forward(p, 7)
        d = np.arange(R._day("2023-01-01"), len(p) - 8)
        self.assertGreater(np.nanmean(y[d][a[d] >= .5]), np.nanmean(y[d][a[d] < .5]))

    def test_coin_without_a_rating_is_kept(self):
        self.assertEqual(C.removed([.2, .5, np.nan, .49]).tolist(), [True, False, False, True])

    def test_decision(self):
        r = {"p_money": .8, "net_gap": .01, "months_up": .67, "early_kept": 10., "early_all": 10., "leaders_lost": 5, "leaders_lost_random": 5}
        self.assertEqual(C.verdict(r), "SHADOW_WORTH")
        self.assertEqual(C.verdict({**r, "leaders_lost": 6}), "TRADE_OFF")
        for k, v in (("p_money", .79), ("net_gap", 0.), ("months_up", .5), ("early_kept", 9.)):
            self.assertEqual(C.verdict({**r, k: v}), "NOT_PASSED")


if __name__ == "__main__":
    unittest.main()
