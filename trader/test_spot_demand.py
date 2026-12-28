"""Tests of docs/specs/features/spot-demand-start-1228-spec.md."""
import unittest

import numpy as np

import spot_demand as S

B = S.T.P.BAR_MS


def series(n, seed=1):
    g = np.random.default_rng(seed)
    qv = g.uniform(1, 2, n)
    return {"t": S.T.ms(S.T.START) + np.arange(n) * B, "c": g.uniform(9, 11, n), "qv": qv, "tq": qv * g.uniform(.3, .7, n), "n": g.uniform(5, 9, n)}


class Demand(unittest.TestCase):
    def test_closed_bars_only(self):
        a, b = series(300), series(300)
        for k in ("c", "qv", "tq", "n"):
            b[k][201:] = 7.
        i = np.array([150, 200])                            # signal at the close of bar 200
        x, y = S.of_coin(a, i), S.of_coin(b, i)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x, y)
        b["tq"][200] = 0.
        self.assertFalse(np.array_equal(x[1], S.of_coin(b, i)[1]))
        self.assertAlmostEqual(x[1, 0], a["tq"][198:201].sum() / a["qv"][198:201].sum() - .5)

    def test_shift(self):
        x = np.arange(4000.)[:, None]
        y = S.shifted(x, np.random.default_rng(3))
        self.assertEqual(sorted(y[:, 0]), sorted(x[:, 0]))
        self.assertGreaterEqual(np.abs(y - x).min(), 180 * 6)
        self.assertEqual(S.shifted(x[:100], np.random.default_rng(3))[0, 0], 50.)

    def test_market_means(self):
        x = np.zeros((4, 6))
        x[:, 1], x[:, 3] = [1, 3, np.nan, 5], [2, 4, 6, 8]
        z = S.with_market(x, np.array([0, 0, 0, 1]))
        self.assertEqual(z.shape, (4, 8))
        self.assertEqual(z[:, 6].tolist(), [2, 2, 2, 5])
        self.assertEqual(z[:, 7].tolist(), [4, 4, 4, 8])

    def test_every_condition(self):
        ok = {"gain": {"gain": .3, "p": .85, "years": {1: 1., 2: 1., 3: 1., 4: -1.}}, "demand": {"p": .9, "net": .5}}
        z = [0., .1, .2, .25, .9]
        self.assertTrue(S.passes(ok, z, z))
        bad = [.4, .5, 0., 0., 0.]
        self.assertFalse(S.passes(ok, bad, z))
        self.assertFalse(S.passes(ok, z, bad))
        for g in ({"p": .7}, {"years": {1: 1., 2: 1., 3: -1., 4: -1.}}):
            self.assertFalse(S.passes({**ok, "gain": {**ok["gain"], **g}}, z, z))
        for g in ({"p": .7}, {"net": -1.}):
            self.assertFalse(S.passes({**ok, "demand": {**ok["demand"], **g}}, z, z))


if __name__ == "__main__":
    unittest.main()
