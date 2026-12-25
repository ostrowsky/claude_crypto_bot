"""trend-picker-1225-spec.md section 5, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p6_core as P               # noqa: E402
import trend_picker as T          # noqa: E402

H4 = P.BAR_MS


def bars(c, t0=0):
    c = np.asarray(c, float)
    o = np.r_[c[0], c[:-1]]
    return {"t": t0 + np.arange(len(c), dtype=np.int64) * H4, "o": o, "h": np.maximum(o, c) * 1.002, "l": np.minimum(o, c) * .998, "c": c, "q": 1. + np.arange(len(c)) % 7}


def noisy(n=1200, seed=1, step=.01):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, step, n)))


class TestBars(unittest.TestCase):
    def test_short_gaps_filled_long_gaps_cut(self):
        b = bars(np.arange(1, 101))
        b = {k: np.delete(v, np.r_[10:12, 50:70]) for k, v in b.items()}
        g = T.mend(b)
        self.assertEqual([len(x["t"]) for x in g], [50, 30])
        self.assertEqual(g[0]["c"][11], 10.)
        self.assertEqual(g[0]["q"][11], 0.)


class TestRows(unittest.TestCase):
    def test_no_look_ahead(self):
        c = noisy()
        a = T.features(P.prepare(bars(c)))
        d = c.copy()
        d[901:] *= 2
        b = T.features(P.prepare(bars(d)))
        np.testing.assert_array_equal(a[:901], b[:901])
        self.assertEqual(a.shape, (1200, len(T.OWN)))
        self.assertTrue(np.isfinite(a[900]).all())

    def test_target_belongs_to_the_next_open(self):
        import p6_depth as D
        s = P.prepare(bars(noisy()))
        early, full, net, end = T.outcomes(s)
        r = D.exit_b(s, 601)
        self.assertAlmostEqual(net[600], 100 * r["net"], places=4)
        self.assertEqual(end[600], r["x"])
        self.assertTrue(np.isnan(net[-1]))

    def test_market_features_use_the_same_bar_only(self):
        r = np.random.default_rng(0).normal(size=(50, 12, len(T.OWN))).astype(np.float32)
        a = T.market(r, 3)
        q = r.copy()
        q[31:] += 5
        np.testing.assert_array_equal(a[:31], T.market(q, 3)[:31])
        i = T.OWN.index("r1")
        rel = (len(T.OWN) + T.MARKET.index("rel1"))
        self.assertAlmostEqual(float(a[7, 5, rel]), float(r[7, 5, i] - np.median(r[7, :, i])), places=5)


class TestPicking(unittest.TestCase):
    def test_choice_never_loads_the_look_years(self):
        for w in ("choose", "null1", "null2"):
            self.assertEqual(T.WINDOWS[w][0], "2024-01-01")
            self.assertLess(max(T.WINDOWS[w][1]), 2024)
        self.assertEqual(T.WINDOWS["look"][0], "2026-01-01")

    def test_shuffled_look_windows_are_never_the_real_one(self):
        for i in range(3, 8):
            self.assertEqual(T.WINDOWS[f"null{i}"], (*T.WINDOWS["look"][:2], i))
        self.assertEqual([k for k, v in T.WINDOWS.items() if v[2] == 0], ["choose", "look"])

    def test_training_ends_120_days_before_the_year(self):
        t = np.arange(T.ms("2019-01-01"), T.ms("2021-06-01"), H4)
        m = T.train_mask(t, 2021)
        self.assertLess(t[m].max(), T.ms("2021-01-01") - 120 * 86_400_000)
        self.assertGreater(t[m].max(), T.ms("2021-01-01") - 122 * 86_400_000)

    def test_floor_uses_only_earlier_days(self):
        S = np.random.default_rng(2).random((200 * 6, 5))
        f = T.floors(S)
        Q = S.copy()
        Q[150 * 6:] = 9
        np.testing.assert_array_equal(f[:151], T.floors(Q)[:151])
        self.assertTrue(np.isnan(f[:90]).all())
        best = np.sort(S[60 * 6:150 * 6].reshape(90, 6, 5).max(1).ravel())[::-1]
        self.assertEqual(f[150], best[int(1.5 * 90) - 1])

    def test_cap_order_and_one_position(self):
        S = np.full((18, 4), -1.)
        S[0] = [.5, .9, .7, .8]
        S[7] = [.9, .95, -1, -1]
        S[13] = [-1, .95, -1, -1]
        end = np.full((18, 4), 3)
        end[0, 1] = 12
        got = T.pick(S, np.array([.6, .6, .6]), end)
        self.assertEqual(got, [(0, 1), (0, 3), (7, 0), (13, 1)])

    def test_nothing_below_the_floor(self):
        self.assertEqual(T.pick(np.full((6, 3), .5), np.array([.6]), np.zeros((6, 3), int)), [])
        self.assertEqual(T.pick(np.full((6, 3), .5), np.array([np.nan]), np.zeros((6, 3), int)), [])


class TestJudgement(unittest.TestCase):
    def test_difference_against_all_coins_of_the_bar(self):
        V = np.array([[1., 3., np.nan], [0., 0., 6.]])
        np.testing.assert_allclose(T.against(V, [(0, 1), (1, 2)]), [1., 4.])

    def test_probability(self):
        m = np.repeat(np.arange(24), 5)
        self.assertGreater(T.prob(np.random.default_rng(0).normal(1, 1, 120), m), .99)
        self.assertLess(T.prob(np.random.default_rng(0).normal(-1, 1, 120), m), .01)

    def test_verdict_and_choice(self):
        ok = {"p_early": .8, "p_money": .8, "net": .1, "money": 1.}
        self.assertTrue(T.passes(ok))
        for k, v in (("p_early", .79), ("p_money", .79), ("net", 0.)):
            self.assertFalse(T.passes({**ok, k: v}))
        self.assertEqual(T.choose({"START": ok, "MONEY": {**ok, "money": 2.}}), "MONEY")
        self.assertIsNone(T.choose({"START": {**ok, "net": -1}}))

    def test_look_opens_once_and_needs_a_winner(self):
        self.assertIn("choice", T.blocked(None, False))
        self.assertIn("STOP", T.blocked({"winner": None}, False))
        self.assertIn("already", T.blocked({"winner": "START"}, True))
        self.assertIsNone(T.blocked({"winner": "START"}, False))


if __name__ == "__main__":
    unittest.main()
