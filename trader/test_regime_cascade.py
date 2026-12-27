"""regime-cascade-1227-spec.md section 5."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_cascade as R        # noqa: E402

D0 = int(np.datetime64("2017-08-01", "D").astype(int))
N = int(np.datetime64("2024-01-01", "D").astype(int)) - D0


def history(link=0., k=60, seed=1):
    """Two market states that take turns; the 7-day winners go on in rises and turn back in falls by `link` a day."""
    g = np.random.default_rng(seed)
    r = g.normal(0, .03, (N, k))
    up = np.repeat(np.arange(N) % 2 == 0, g.integers(25, 160, N))[:N]
    for i in range(8, N):
        r[i] += link * (1 if up[i] else -1) * np.sign(r[i - 7:i].sum(0) - np.median(r[i - 7:i].sum(0))) + (.01 if up[i] else -.01)
    return 100 * np.exp(np.cumsum(r, 0)), np.full((N, k), 5e6)


class T(unittest.TestCase):
    def test_regime_does_not_see_the_future(self):
        p, q = history()
        a = R.regimes(p, q)
        p2 = p.copy()
        p2[1501:] *= np.random.default_rng(2).lognormal(0, .3, p2[1501:].shape)
        np.testing.assert_array_equal(a[:1501], R.regimes(p2, q)[:1501])
        self.assertEqual(set(np.unique(a[400:])), {0, 1, 2, 3})
        self.assertTrue((a[:100] == -1).all())

    def test_training_ends_before_the_year(self):
        k = R.train_days(N, 2021)
        last = np.flatnonzero(k).max() + D0 + R.HOLD
        self.assertLess(last, int(np.datetime64("2021-01-01", "D").astype(int)))

    def test_planted_regime_link(self):
        z = R.history(*history(.004))
        self.assertGreater(z["cascade"].mean(), 2 * abs(z["single"].mean()))
        self.assertGreater(z["cascade"].mean(), .5)
        s = R.shifted(z, 10)
        self.assertGreater((z["cascade"] - z["single"]).mean(), max(s))

    def test_noise_gives_nothing(self):
        z = R.history(*history(0., seed=5))
        d = z["cascade"]
        self.assertLess(abs(d.mean()), 4 * d.std() / (len(d) / 7) ** .5)

    def test_rare_regime_uses_the_single_model(self):
        self.assertEqual(R.chosen({0: "a", "all": "s"}, 0), "a")
        self.assertEqual(R.chosen({0: "a", "all": "s"}, 3), "s")

    def test_short_stop_does_not_cut_the_series(self):
        n = 60 * 6
        seg = lambda d, px: {"t": (D0 + 700 + d) * R.M.DAY + np.arange(n) * R.M.P.BAR_MS, "q": np.ones(n), **{k: np.full(n, px) for k in "ohlc"}}        # noqa: E731
        both = lambda *x: {k: np.concatenate([y[k] for y in x]) for k in x[0]}        # noqa: E731
        p, q = R.joined(both(seg(0, 1.), seg(61, 5.), seg(140, 9.)), 0)
        self.assertEqual(p.shape[1], 2)
        self.assertEqual((p[700, 0], p[761, 0], p[840, 1]), (1., 5., 9.))
        self.assertTrue(np.isnan(p[760, 0]))
        self.assertEqual(q[701, 0], 6.)

    def test_break_even(self):
        y = np.array([5., 5., -3., -3.])             # after the cost of 1: +4 and -4
        self.assertAlmostEqual(R.break_even(y, 1.), .5)
        self.assertAlmostEqual(R.break_even(np.array([3., -4.]), 1.), 5 / 7)


if __name__ == "__main__":
    unittest.main()
