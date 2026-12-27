"""predictability-map-1227-spec.md section 4."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fair_game as F             # noqa: E402
import predict_map as M           # noqa: E402

RNG = np.random.default_rng(1)


def walk(n=400, k=40, seed=2):
    r = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(r.normal(0, .04, (n, k)), 0)), np.full((n, k), 5e6)


class T(unittest.TestCase):
    def test_features_do_not_see_the_future(self):
        p, q = walk()
        a = M.features(p, q)
        p2, q2 = p.copy(), q.copy()
        p2[301:] *= 3
        q2[301:] *= 9
        b = M.features(p2, q2)
        np.testing.assert_allclose(a[:, :301], b[:, :301], equal_nan=True)

    def test_dead_coin_is_sold_at_its_last_price(self):
        p, _ = walk(50, 2)
        p[20:, 0] = np.nan
        f = M.forward(p, 7)
        self.assertAlmostEqual(f[18, 0], 100 * (p[19, 0] / p[18, 0] - 1))
        self.assertAlmostEqual(f[18, 1], 100 * (p[25, 1] / p[18, 1] - 1))
        self.assertTrue(np.isnan(f[44, 1]))

    def test_groups_of_a_day_add_up_to_zero(self):
        x, y = RNG.normal(size=(30, 40)), RNG.normal(size=(30, 40))
        g = M.groups(x, y, np.ones((30, 40), bool))
        np.testing.assert_allclose(g.sum(1), 0, atol=1e-9)
        self.assertEqual(g.shape, (30, 5))

    def test_clustered_t(self):
        d, m = np.array([1., 3., 2., 2.]), np.array([0, 0, 1, 1])
        mean, t = M.cluster_t(d, m)
        self.assertAlmostEqual(mean, 2.)
        self.assertTrue(np.isinf(t) or t > 1e6)
        d = np.array([1., 1., 3., 3.])
        mean, t = M.cluster_t(d, m)
        self.assertAlmostEqual(t, 2 / (np.sqrt(((2 * -1) ** 2 + (2 * 1) ** 2) * 2 / 1) / 4))

    def test_planted_link_is_found_and_noise_is_not(self):
        n, k = 900, 60
        r = np.random.default_rng(3).normal(0, .03, (n, k))
        for i in range(8, n):
            r[i] += .004 * np.sign(r[i - 7:i].sum(0))
        month = np.arange(n) // 30
        q = np.full((n, k), 5e6)
        c = M.table(100 * np.exp(np.cumsum(r, 0)), q, month)
        best = max(c, key=lambda z: z["t"])
        self.assertIn(best["feature"], ("r3", "r7", "r14"))
        self.assertEqual(best["group"], 5)
        noise = M.table(*walk(n, k, 5), month)
        self.assertGreater(best["t"], 1.5 * max(z["t"] for z in noise))

    def test_a_break_in_trading_starts_a_new_series(self):
        """A random history restarts at the real price after a break; the jump between the two parts is not a return."""
        t0, n = M.ms("2019-01-01"), 60 * 6
        seg = lambda start, px: {"t": start + np.arange(n) * M.P.BAR_MS, "q": np.ones(n), **{k: np.full(n, px) for k in "ohlc"}}        # noqa: E731
        p, q = M.columns([seg(t0, 1e-6), seg(t0 + 100 * M.DAY, 5.)], 0)
        self.assertEqual(p.shape[1], 2)
        for h in M.HORIZONS:
            f = M.forward(p, h)
            self.assertEqual(float(np.nanmax(np.abs(f))), 0.)

    def test_half_random_histories_keep_their_part(self):
        n = 3000
        t = np.arange(n) * F.P.BAR_MS
        r = np.random.default_rng(4)
        m, e = r.normal(0, .01, n), r.normal(0, .02, n)
        c = 100 * np.exp(np.cumsum(m + e))
        o = np.r_[100, c[:-1]]
        b = {"t": t, "o": o, "c": c, "h": np.maximum(o, c), "l": np.minimum(o, c), "q": np.ones(n)}
        ret = lambda w: np.log(F.fair(b, w, (0, m))["c"] / F.fair(b, w, (0, m))["o"])          # noqa: E731
        real_market, real_own = ret(2001), ret(3001)
        self.assertGreater(np.corrcoef(real_market - np.sign(real_market - m) * np.abs(e), m)[0, 1], .9)
        self.assertGreater(np.corrcoef(real_own, e)[0, 1], .85)
        self.assertLess(abs(np.corrcoef(real_market, e)[0, 1]), .12)              # 4 sd of this correlation (sd about .03)
        self.assertLess(abs(np.corrcoef(real_own, m)[0, 1]), .12)              # 4 sd of this correlation (sd about .03)


if __name__ == "__main__":
    unittest.main()
