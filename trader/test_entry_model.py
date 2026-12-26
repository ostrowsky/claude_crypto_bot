"""entry-model-1226-spec.md section 3, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry_model as M           # noqa: E402

P, B = M.P, 6


def bars(r):
    c = 10 * np.exp(np.cumsum(r))
    o = np.r_[10., c[:-1]]
    n = len(r)
    return {"t": M.ms("2020-01-01") + np.arange(n) * P.BAR_MS, "o": o, "c": c, "h": np.maximum(o, c) * 1.002, "l": np.minimum(o, c) * .998, "q": 1e6 * np.exp(np.random.default_rng(9).normal(0, .5, n))}


class TestFeatures(unittest.TestCase):
    def test_no_look_ahead(self):
        r = np.random.default_rng(1).normal(0, .02, 1200)
        r2 = r.copy()
        r2[900:] = .05
        a, b = (M.own_features(P.prepare(bars(x))) for x in (r, r2))
        self.assertEqual(a.shape[1], len(M.OWN))
        np.testing.assert_allclose(a[:900], b[:900], rtol=1e-4, atol=1e-4)
        self.assertGreater(np.isfinite(a[800]).mean(), .95)

    def test_order_features_see_the_order(self):
        g = np.random.default_rng(2)
        r = np.repeat(np.where(np.arange(20) % 2, .01, -.01), 60) + g.normal(0, .004, 1200)
        x, y = (np.nanmean(np.abs(M.own_features(P.prepare(bars(v)))[:, M.OWN.index("er5")])) for v in (r, g.permutation(r)))
        self.assertGreater(x, 1.5 * y)
        x, y = (np.nanmean(M.own_features(P.prepare(bars(v)))[:, M.OWN.index("ac30")]) for v in (r, g.permutation(r)))
        self.assertGreater(x, y + .3)

    def test_day_table(self):
        day = np.array([1, 1, 1, 2, 2])
        x = np.array([5., 1., 3., 2., np.nan])
        np.testing.assert_allclose(M.day_rank(day, x)[:4], [1, 0, .5, .5])
        self.assertTrue(np.isnan(M.day_rank(day, x)[4]))
        y = M.minus_day(day, x[:4].tolist() + [4.])
        np.testing.assert_allclose(np.bincount(day, y), 0, atol=1e-12)


class TestBook(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(0)
        self.bar = np.repeat(np.arange(300) * B, 40)
        self.coin = np.tile(np.arange(40), 300)
        self.end = self.bar + g.integers(1, 60 * B, len(self.bar))
        self.score = g.normal(-1, 1, len(self.bar))

    def test_limits(self):
        k = M.pick(self.bar, self.coin, self.end, self.score)
        self.assertGreater(len(k), 100)
        self.assertGreater(self.score[k].min(), 0)
        self.assertLessEqual(np.bincount(self.bar[k] // B).max(), 2)
        for t in range(0, 1800, 6):
            live = k[(self.bar[k] <= t) & (self.end[k] > t)]
            self.assertLessEqual(len(live), 20)
            self.assertEqual(len(live), len(set(self.coin[live])))

    def test_takes_the_best_free_coin(self):
        k = M.pick(np.zeros(4, int), np.array([1, 2, 3, 4]), np.full(4, 9), np.array([.1, .9, .5, .2]))
        self.assertEqual(sorted(k.tolist()), [1, 2])

    def test_random_book_same_days(self):
        end = self.bar + 12
        k = M.pick(self.bar, self.coin, end, self.score)
        r = M.random_book(self.bar, self.coin, end, k, seed=1)
        self.assertEqual(np.bincount(self.bar[k]).tolist(), np.bincount(self.bar[r]).tolist())
        self.assertNotEqual(k.tolist(), r.tolist())

    def test_capital(self):
        px = np.ones((40, 2))
        px[13:, 0] = 2
        eq, inv = M.capital(np.array([6]), np.array([15]), np.array([0]), px)
        self.assertAlmostEqual(eq[1], 1.)
        self.assertAlmostEqual(eq[-1], .95 + .05 * 2 * P.KEEP)
        self.assertAlmostEqual(inv[1], .05)
        self.assertEqual(inv[-1], 0)


class TestJudgement(unittest.TestCase):
    def test_purge(self):
        t = np.array([M.ms("2019-08-30"), M.ms("2019-09-10")])
        self.assertEqual(M.train_mask(t, 2020).tolist(), [True, False])

    def test_verdict(self):
        ok = dict(p_edge=.9, p_net=.9, rank_shuffled=.8, rank_random_books=.8, edge_without_best=1.)
        self.assertTrue(M.passes(ok))
        for k in ok:
            self.assertFalse(M.passes({**ok, k: .7 if k != "edge_without_best" else -.1}), k)


if __name__ == "__main__":
    unittest.main()
