"""Tests of docs/specs/features/futures-start-1230-spec.md."""
import unittest

import numpy as np

import futures_start as S

M5, DAY = 300_000, 86_400_000


class Futures(unittest.TestCase):
    def raw(self, seed=1):
        g = np.random.default_rng(seed)
        t = S.T.ms("2022-03-01") + np.arange(20 * 288) * M5
        m = {"t": t, **{k: g.uniform(1, 2, len(t)) for k in ("oi", "top_pos", "ls_all", "taker")}}
        f = {"t": S.T.ms("2022-03-01") + np.arange(60) * 8 * 3_600_000, "rate": g.normal(size=60)}
        return m, f

    def test_nothing_after_the_close(self):
        j = S.E.at("2022-03-12") + 2
        close = S.T.ms("2022-03-12") + 12 * 3_600_000           # bar j opens at 08:00 and closes at 12:00
        m, f = self.raw()
        x = S.of_coin(m, f, np.array([j]))
        self.assertTrue(np.isfinite(x).all())
        for k in ("oi", "top_pos", "ls_all", "taker"):
            m[k][m["t"] > close - M5] = 99.
        f["rate"][f["t"] >= close] = 99.
        np.testing.assert_array_equal(x, S.of_coin(m, f, np.array([j])))
        m["oi"][m["t"] == close - M5] = 99.
        self.assertNotEqual(x[0, 0], S.of_coin(m, f, np.array([j]))[0, 0])

    def test_shift(self):
        x = np.full((6000, 6), np.nan)
        x[1500:] = np.arange(4500.)[:, None]
        y = S.shifted(x, np.random.default_rng(3))
        self.assertTrue(np.isnan(y[:1500]).all())
        self.assertEqual(sorted(y[1500:, 0]), sorted(x[1500:, 0]))
        self.assertGreaterEqual(np.abs(y[1500:] - x[1500:]).min(), 180 * 6)
        self.assertTrue(np.isnan(S.shifted(np.full((5, 6), np.nan), np.random.default_rng(3))).all())

    def test_quarters(self):
        q = S.quarters()
        self.assertEqual(len(q), 5)
        self.assertEqual((q[0][0], q[-1][1]), (S.E.at("2022-10-01"), S.E.N))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(q, q[1:])))
        bar = np.arange(S.E.N)
        for lo, _ in q:
            k = S.train_rows(bar, lo)
            self.assertEqual(int(bar[k].max()) // 3, (lo - 120 * 6 - 1) // 3)

    def test_no_day_after_2023(self):
        d = S.days(np.array([S.E.N - 1, S.E.at("2021-10-01"), S.E.at("2022-01-10")]))
        self.assertEqual(max(d), "2023-12-31")
        self.assertGreaterEqual(min(d), "2021-12-01")
        self.assertIn("2022-01-02", d)                         # eight days before

    def test_market_means(self):
        x = np.zeros((3, 6))
        x[:, 0], x[:, 2] = [1, 3, np.nan], [2, 4, 9]
        z = S.with_market(x, np.array([5, 5, 7]))
        self.assertEqual(z[:2, 6:].tolist(), [[2, 3], [2, 3]])
        self.assertTrue(np.isnan(z[2, 6]) and z[2, 7] == 9)

    def test_every_condition(self):
        ok = {"gain": {"gain": .3, "p": .85, "years": {1: 1., 2: 1., 3: 1., 4: -1., 5: -1.}}, "futures": {"p": .9, "net": .5}}
        z, bad = [0., .1, .2, .25, .9], [.4, .5, 0., 0., 0.]
        self.assertTrue(S.passes(ok, z, z))
        self.assertFalse(S.passes(ok, bad, z))
        self.assertFalse(S.passes(ok, z, bad))
        for g in ({"p": .7}, {"years": {1: 1., 2: 1., 3: -1., 4: -1., 5: -1.}}):
            self.assertFalse(S.passes({**ok, "gain": {**ok["gain"], **g}}, z, z))
        for g in ({"p": .7}, {"net": -1.}):
            self.assertFalse(S.passes({**ok, "futures": {**ok["futures"], **g}}, z, z))


if __name__ == "__main__":
    unittest.main()
