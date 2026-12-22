"""Tests of low_turnover.py from low-turnover-coins-1222-spec.md (written before the code)."""
import unittest

import numpy as np

import low_turnover as L
import p6_core as P

DAY = 86_400_000


def walk(n, seed=0, q=1e6):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(0, .012, n)))
    o = np.r_[100., c[:-1]]
    return {"t": np.arange(n, dtype=np.int64) * P.BAR_MS, "o": o, "c": c, "h": np.maximum(o, c) * 1.004, "l": np.minimum(o, c) * .996,
            "q": g.uniform(.5, 1.5, n) * q / 6}


class TestCost(unittest.TestCase):
    def test_curve(self):
        self.assertAlmostEqual(L.side_cost(1e6) * 1e4, 10 + 1.4 * np.exp(8.567) * 1e6 ** -.457, places=6)
        self.assertGreater(L.side_cost(2e5), L.side_cost(5e6))
        self.assertGreaterEqual(L.side_cost(1e12), .001)
        self.assertLessEqual(L.side_cost(0.), .021)
        self.assertEqual(L.side_cost(float("nan")), L.side_cost(0.))

    def test_net(self):
        self.assertAlmostEqual(L.net_of(1.10, .001, .002), 1.10 * .998 / 1.001 - 1)


class TestTrades(unittest.TestCase):
    def test_turnover_is_trailing_30_days_per_day(self):
        q = np.arange(400.)
        x = L.trailing(q)
        self.assertTrue(np.isnan(x[:180]).all())
        self.assertAlmostEqual(x[200], q[20:200].sum() / 30)

    def test_delisting_costs_half_and_a_gap_does_not(self):
        b = walk(1500, 4)
        end = int(b["t"][-1])
        a = L.trades("A", b, 0, 10 ** 15, delisted=False)
        d = L.trades("A", b, 0, 10 ** 15, delisted=True)
        op = a["x"] == end
        self.assertTrue(op.any() and (~op).any())
        np.testing.assert_allclose(1 + d["net"][op] / 100, (1 + a["net"][op] / 100) / 2)
        np.testing.assert_array_equal(d["net"][~op], a["net"][~op])
        cut = {k: np.delete(v, slice(700, 720)) for k, v in b.items()}
        g = L.trades("A", cut, 0, 10 ** 15, delisted=True)
        h = L.trades("A", cut, 0, 10 ** 15, delisted=False)
        k = g["x"] == int(b["t"][699])
        self.assertTrue(k.any())
        np.testing.assert_array_equal(g["net"][k], h["net"][k])

    def test_choice_and_turnover_do_not_use_the_future(self):
        a, n = walk(3000, 3), 2000
        b = {k: v.copy() for k, v in a.items()}
        for k in ("o", "h", "l", "c", "q"):
            b[k][n:] *= 3
        x, y = (L.trades("A", z, 0, n * P.BAR_MS, delisted=False) for z in (a, b))
        for k in ("t", "turn"):
            np.testing.assert_array_equal(x[k], y[k])


class TestRank(unittest.TestCase):
    def test_share_of_live_pairs_with_less_turnover_at_the_same_bar(self):
        t = np.arange(10, dtype=np.int64) * P.BAR_MS
        B = L.Board({c: (t, np.full(10, v)) for c, v in zip("abcde", (1., 2., 3., 4., 5.))} | {"f": (t[:5], np.full(5, .5))})
        self.assertEqual(B.rank(np.array([t[2]]), np.array([1.]))[0], 1 / 6)
        self.assertEqual(B.rank(np.array([t[7], t[7]]), np.array([1., 5.])).tolist(), [0., .8])


class TestJudge(unittest.TestCase):
    def fake(self, effect, seed=1, n=20000):
        g = np.random.default_rng(seed)
        t = L.ms("2024-01-01") + np.sort(g.integers(0, 730 * DAY, n))
        rank = g.random(n)
        rel = g.normal(0, 12, n) + effect * (rank < .4) + g.normal(0, 1, 25)[P.months(t) - P.months(t).min()]
        rel -= rel.mean()
        return {"t": t, "rank": rank, "held": rel, "net": rel - 1}

    def test_effect_is_found_and_noise_is_not(self):
        self.assertEqual(L.judge(self.fake(3.), boot=3000)["verdict"], "PASSED")
        self.assertEqual(L.judge(self.fake(0.), boot=3000)["verdict"], "NOT_PASSED")

    def test_an_effect_made_by_a_few_trades_does_not_pass(self):
        r = self.fake(0.)
        low = r["rank"] < .4
        r["held"][low] -= r["held"][low].mean() + .3                  # the group itself loses a little
        i = np.flatnonzero(low)[::120]
        r["held"][i] += 500
        o = L.judge(r, boot=3000)
        self.assertGreater(o["low_minus_rest"]["mean"], 3)
        self.assertFalse(o["checks"]["low_positive_without_best_1pct"])
        self.assertEqual(o["verdict"], "NOT_PASSED")

    def test_low_group_that_only_loses_less_does_not_pass(self):
        r = self.fake(3.)
        r["held"] -= 5
        self.assertEqual(L.judge(r, boot=3000)["verdict"], "NOT_PASSED")


if __name__ == "__main__":
    unittest.main()
