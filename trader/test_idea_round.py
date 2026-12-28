"""Tests of docs/specs/features/idea-review-1229-spec.md section 5."""
import unittest

import numpy as np

import idea_round as I

E, BPD = I.E, I.BPD


def panel(c, atr=1., last=None):
    c = np.asarray(c, float)
    n, k = c.shape
    o = np.vstack([c[:1], c[:-1]])
    return {"o": o, "c": c, "px": o, "atr": np.full((n, k), float(atr)), "ok": np.ones((n, k), bool), "last": np.full((n, k), n) if last is None else last}


def walk(n, k, seed=1, sd=.02):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, sd, (n, k)), 0))


class Own(unittest.TestCase):
    def test_common_move_is_not_own(self):
        c = np.repeat(walk(50, 1), 6, 1)
        r, g = I.own(c, np.full(c.shape, 50), np.ones(c.shape, bool))
        self.assertLess(np.nanmax(np.abs(g)), 1e-9)
        self.assertGreater(np.nanmax(np.abs(r)), .01)

    def test_no_return_across_a_gap(self):
        c, last = walk(50, 6), np.full((50, 6), 50)
        last[:20, 0] = 20
        r, g = I.own(c, last, np.ones(c.shape, bool))
        self.assertTrue(np.isnan(r[20, 0]) and np.isnan(g[20, 0]))
        self.assertTrue(np.isfinite(g[21, 0]))

    def test_label_sees_the_own_rise_only(self):
        n, rng = 400 * BPD, np.random.default_rng(3)
        x = rng.normal(0, .0005, (n, 8))
        common = np.zeros(n)
        common[1200:1300], common[1300:1400] = .01, -.01
        x += common[:, None]
        x[1800:1900, 0] += .01
        x[1900:2000, 0] -= .01
        lab = I.own_labels(100 * np.exp(np.cumsum(x, 0)), np.full((n, 8), n))
        self.assertGreater(np.nansum(lab[1795:1840, 0]), 10)
        self.assertEqual(np.nansum(lab[1200:1300, 1:]), 0)
        self.assertTrue(np.isnan(lab[0, 0]))


class Trail(unittest.TestCase):
    def flat(self, n=900):
        return np.zeros((n, 1)), np.full((n, 1), 100.)

    def test_common_fall_is_held_own_fall_sold(self):
        g, c = self.flat()
        c[300:] = 95.                                               # five ATR, all of it the market
        r = np.vstack([[[0.]], np.diff(np.log(c), axis=0)])
        self.assertEqual(I.own_trail(panel(c), r, g, 200, 0), 740)
        g[300] = r[300]
        self.assertEqual(I.own_trail(panel(c), r, g, 200, 0), 301)

    def test_safety(self):
        g, c = self.flat()
        c[300:] = 91.
        r = np.vstack([[[0.]], np.diff(np.log(c), axis=0)])
        self.assertEqual(I.own_trail(panel(c), r, g, 200, 0), 301)

    def test_no_later_bar_is_read(self):
        c = walk(900, 6, 5)
        D = panel(c, 2.)
        r, g = I.own(c, D["last"], D["ok"])
        x = I.own_trail(D, r, g, 250, 0)
        self.assertLess(x, 789)
        c2 = c.copy()
        c2[x:] = c2[x:] * 3
        D2 = panel(c2, 2.)
        self.assertEqual(I.own_trail(D2, *I.own(c2, D2["last"], D2["ok"]), 250, 0), x)


class Filters(unittest.TestCase):
    def test_absorb(self):
        rng = np.random.default_rng(4)
        f, m = rng.normal(0, 1, (400, 1)), rng.normal(0, .01, 400)
        r = .01 * f + m[:, None] + rng.normal(0, .002, (400, 1))
        r[280:300, 0] += .003                                       # more than the flow explains
        last = np.full((400, 1), 400)
        self.assertEqual(I.absorb(r, m, f, last, np.array([299]), np.array([0])).tolist(), [True])
        r[280:300, 0] -= .006
        self.assertEqual(I.absorb(r, m, f, last, np.array([299]), np.array([0])).tolist(), [False])
        r2, f2 = r.copy(), f.copy()
        r2[300:], f2[300:] = 9., 9.
        self.assertEqual(I.absorb(r2, m, f2, last, np.array([299]), np.array([0])).tolist(), [False])
        self.assertEqual(I.absorb(r, m, f * np.nan, last, np.array([299]), np.array([0])).tolist(), [True])

    def test_spotled_uses_closed_days(self):
        p, s = np.full((60, 1), 100.), np.full((60, 1), 100.)
        p[47:50] = 200.
        d = I.lead(p, s)
        self.assertGreater(d[49, 0], 0)
        self.assertAlmostEqual(d[46, 0], 0)
        self.assertTrue(np.isnan(d[31, 0]))
        j = np.array([50 * BPD - 2, 50 * BPD - 1])                   # the day closes with the second bar
        d[48] = -1.
        self.assertEqual(I.spotled(d, j, np.array([0, 0])).tolist(), [True, False])
        self.assertEqual(I.spotled(d * np.nan, j, np.array([0, 0])).tolist(), [True, True])

    def test_peers(self):
        rng = np.random.default_rng(6)
        a, b = rng.normal(0, .01, (300, 1)), rng.normal(0, .01, (300, 1))
        g = np.hstack([a + rng.normal(0, .001, (300, 12)), b + rng.normal(0, .001, (300, 12))])
        g[232:250, 1:12] += .01
        g[232:250, 12:] -= .01
        ok = np.ones(g.shape, bool)
        j, c = np.array([249, 249]), np.array([0, 12])
        self.assertEqual(I.peers(g, ok, j, c).tolist(), [True, False])
        h = g.copy()
        h[250:] = 5.
        self.assertEqual(I.peers(h, ok, j, c).tolist(), [True, False])
        ok[:, 4:] = False
        self.assertEqual(I.peers(g, ok, j[1:], np.array([0])).tolist(), [True])


class Models(unittest.TestCase):
    def test_votes(self):
        n = 200 * BPD
        bar = np.tile(np.arange(0, n, 3), 6)
        coin = np.repeat(np.arange(6), n // 3)
        y = np.zeros(len(bar))
        y[(coin == 0) & (bar >= 99) & (bar < 130)] = 1
        w = I.votes(bar, coin, y, np.zeros(len(bar)), np.array([[0, 97, 130, 200]]))
        self.assertAlmostEqual(w.mean(), 1.)
        q = I.quarter(bar)
        s = np.array([w[q == v].sum() for v in np.unique(q)])
        self.assertLess(np.ptp(s[s > 0]) / s.max(), 1e-9)
        one = w[y == 1].sum()
        block = w[(coin == 1) & (bar // 24 == 5)].sum()
        self.assertAlmostEqual(one / block, 1., 6)

    def test_within_ignores_what_a_bar_shares(self):
        v = np.random.default_rng(1).normal(0, 1, (5, 12))
        v[4, 3:] = np.nan
        L = I.minus_common(v)
        np.testing.assert_allclose(L[:4], I.minus_common(v + np.arange(5)[:, None])[:4])
        self.assertTrue(np.isnan(L[4]).all())

    def test_groups(self):
        bar = np.array([3, 0, 0, 3, 6, 6] + [9] * 12)
        y = np.array([1, 0, 1, 0, 1, 0] + [1] + [0] * 11, float)
        i = I.group_rows(bar, y)
        self.assertEqual(set(bar[i].tolist()), {9})


class Verdict(unittest.TestCase):
    def good(self):
        return {"eligible": True, "p": .9, "years": {2020: 1., 2021: 1., 2022: 1., 2023: -1.}, "net": 1., "cut": 1., "cut_live": 0., "book": .1,
                "book_years": {2020: 1., 2021: 1., 2022: 1., 2023: -1.}, "least": 30, "z": 2., "without_best_year": .1}

    def test_needs_everything(self):
        f, extra = [1.] * 4 + [3.], {"BAG": True}
        self.assertTrue(I.wins(self.good(), f, extra))
        for k, v in {"p": .7, "net": -1., "cut": -1., "book": -.1, "least": 20, "z": .5, "without_best_year": -.1}.items():
            self.assertFalse(I.wins({**self.good(), k: v}, f, extra), k)
        self.assertFalse(I.wins(self.good(), f, {"BAG": False}))


if __name__ == "__main__":
    unittest.main()
