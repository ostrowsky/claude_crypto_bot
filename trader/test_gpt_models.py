"""gpt-models-null-1222-spec.md"""
import unittest

import numpy as np

import gpt_models as G
import p6_core as P


def walk(n=2600, seed=1, t0=0):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, .012, n)))
    o = np.r_[100., c[:-1]]
    return {"t": t0 + np.arange(n, dtype=np.int64) * P.BAR_MS, "o": o, "c": c, "h": np.maximum(o, c) * (1 + r.uniform(0, .004, n)),
            "l": np.minimum(o, c) * (1 - r.uniform(0, .004, n)), "q": r.uniform(1, 2, n) * 1e6}


class Shuffle(unittest.TestCase):
    def test_common_permutation_keeps_correlation_and_prices(self):
        a = walk()
        b = {**walk(seed=2), "o": a["o"] * 3, "h": a["h"] * 3, "l": a["l"] * 3, "c": a["c"] * 3}
        x, y = G.shuffle(a, 5), G.shuffle(b, 5)
        np.testing.assert_allclose(np.diff(np.log(x["c"])), np.diff(np.log(y["c"])), atol=1e-9)
        self.assertAlmostEqual(x["c"][-1] / a["c"][-1], 1, places=8)          # same bars, other order
        self.assertFalse(np.allclose(x["c"], a["c"]))
        self.assertTrue((x["h"] >= np.maximum(x["o"], x["c"]) - 1e-9).all())

    def test_world_zero_is_the_real_one(self):
        a = walk()
        self.assertIs(G.shuffle(a, 0), a)

    def test_bars_stay_in_their_block(self):
        a = walk()
        b = G.shuffle(a, 3)
        for k in range(0, 2500, G.BLOCK):
            self.assertAlmostEqual(a["q"][k:k + G.BLOCK].sum(), b["q"][k:k + G.BLOCK].sum(), places=3)


def seg_b():
    """sd 2%, a low at 20, then three rising bars: signal at the open of 24."""
    c = np.full(40, 100.)
    c[20:24] = [95, 95.4, 95.8, 96.2]
    c[24:] = 96.2
    lo = c - .2
    return {"c": c, "l": lo, "sd": np.full(40, .02), "low": np.r_[np.zeros(20, int), np.full(20, 20)]}


class RuleB(unittest.TestCase):
    def test_hand_example(self):
        self.assertEqual(G.b_signals(seg_b(), []), [24])

    def test_blocked_by_recent_p6(self):
        self.assertEqual(G.b_signals(seg_b(), [18]), [24])
        s = seg_b()
        s["c"][24:] = 90                                                     # no later bar qualifies
        self.assertEqual(G.b_signals(s, [22]), [])

    def test_rise_too_large(self):
        s = seg_b()
        s["sd"][:] = .01                                                     # 1.25 sd
        self.assertEqual(G.b_signals(s, []), [])

    def test_future_does_not_matter(self):
        g = walk(3000, 4)
        s = P.prepare(g)
        full = [e for e in G.b_signals(s, P.entries(s)["signal"]) if e < 2000]
        g2 = {k: v.copy() for k, v in g.items()}
        for k in "ohlc":
            g2[k][2000:] *= 1.5
        s2 = P.prepare(g2)
        self.assertGreater(len(full), 5)
        self.assertEqual(full, [e for e in G.b_signals(s2, P.entries(s2)["signal"]) if e < 2000])


class Checkpoints(unittest.TestCase):
    def test_features_read_closed_bars_only(self):
        g = walk(1200, 7)
        s, btc = P.prepare(g), {int(t): c for t, c in zip(g["t"], np.log(g["c"]))}
        e, w = 900, 897
        a = G.features(s, e, w, 0, btc)
        self.assertEqual(len(a), G.NF)
        self.assertTrue(np.isfinite(a).all())
        for k in ("c", "h", "l", "q", "sd", "atr"):
            s[k] = s[k].copy()
            s[k][e:] *= 2
        np.testing.assert_array_equal(a, G.features(s, e, w, 0, {t: v for t, v in btc.items() if t < g["t"][e]}))

    def test_ready_is_after_the_peak(self):
        s = P.prepare(walk(2600, 3))
        r = G.ready(s)
        for a, pk in s["resets"][-3:]:
            self.assertGreater(r[pk], pk)
        self.assertTrue((r[s["resets"][-1][1] + 1:] == -1).all())


class Score(unittest.TestCase):
    def test_logit_finds_a_planted_effect(self):
        r = np.random.default_rng(0)
        x = r.normal(size=(4000, 3))
        y = r.random(4000) < 1 / (1 + np.exp(-(x[:, 0] - 1)))
        p = G.predict(G.fit(x, y), x)
        self.assertGreater(np.corrcoef(p, x[:, 0])[0, 1], .9)
        self.assertAlmostEqual(p.mean(), y.mean(), places=2)

    def test_percentile(self):
        np.testing.assert_allclose(G.percentile(np.array([1., 2, 3, 4]), np.array([0., 2, 9])), [0, .5, 1])

    def test_yearly_fit_uses_only_resolved_labels(self):
        n = 6000
        r = np.random.default_rng(1)
        t = np.sort(r.integers(G.ms("2018-01-01"), G.ms("2020-01-01"), n))
        x = r.normal(size=(n, 2))
        y = x[:, 0] > 0
        rd = t + 10 * G.DAY
        a = G.scores(x, y, t, rd, np.zeros(n, int))
        self.assertTrue(np.isnan(a[t < G.ms("2019-01-01")]).all())
        late = t >= G.ms("2019-01-01")
        self.assertTrue(np.isfinite(a[late]).all())
        y2 = np.where(rd >= G.ms("2019-01-01"), ~y, y)                       # unresolved labels must not matter
        np.testing.assert_array_equal(a[late], G.scores(x, y2, t, rd, np.zeros(n, int))[late])

    def test_schedule(self):
        nan = np.nan
        z = np.array([[.9, .9, .1, .1, .1], [.9, .1, .7, .1, .1], [.7, .1, .1, .1, .8], [nan, nan, .1, .1, nan]])
        self.assertEqual(G.plan(z, np.array([False, True, False, True])).tolist(), [0, 2, 4, -1])


class Filters(unittest.TestCase):
    def test_upper_half_of_the_bar(self):
        self.assertEqual(G.rule_r(np.array([1, 1, 1, 2, 3, 3]), np.array([.1, .9, .5, .2, .3, .8])).tolist(),
                         [False, True, True, True, False, True])

    def test_quiet_market(self):
        t, x = np.array([0, 0, 200, 210]), np.array([50, 60, 400, 400])       # nothing open at 200; one open at 210
        self.assertEqual(G.rule_q(t, x, 500).tolist(), [False, False, True, False])

    def test_correlation(self):
        r = np.random.default_rng(0)
        R = r.normal(size=(300, 3))
        R[:, 1] = R[:, 0] + .1 * r.normal(size=300)
        t, x, c = np.array([100, 110, 120]), np.array([200, 200, 200]), np.array([0, 1, 2])
        self.assertEqual(G.rule_k(t, x, c, R).tolist(), [True, False, True])


class Verdict(unittest.TestCase):
    def test_three_outcomes(self):
        w = [0.1] * 20
        self.assertEqual(G.verdict(.5, .1, .2, w, 20, [15] * 20), "KEEP")
        self.assertEqual(G.verdict(.5, -.3, -.2, w, 15, [15] * 20), "CLOSED")
        self.assertEqual(G.verdict(.5, -.3, -.2, w, 20, [15] * 20), "NOT_SHOWN")
        self.assertEqual(G.verdict(.5, -.1, .2, w, 14, [15] * 20), "NOT_SHOWN")


if __name__ == "__main__":
    unittest.main()
