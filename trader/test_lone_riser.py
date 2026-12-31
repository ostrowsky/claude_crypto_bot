"""Tests of lone_riser.py (lone-riser-1231-spec.md), written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lone_riser as M  # noqa: E402

N, K = 420, 14


def world(seed=0, n=N, k=K):
    """Prices, last, ok: every coin = its beta times a common part + small noise of its own."""
    rng = np.random.default_rng(seed)
    m, beta = rng.normal(0, .01, n), np.linspace(.6, 1.6, k)
    r = m[:, None] * beta + rng.normal(0, .002, (n, k))
    c = 100 * np.exp(np.cumsum(r, 0))
    return c, np.full((n, k), n), np.ones((n, k), bool)


def numbers(c, last, ok, q=None):
    return M.descriptors(c, last, ok, np.ones(c.shape) if q is None else q)


class Own(unittest.TestCase):
    def test_market_is_removed(self):
        c, last, ok = world()
        g = M.own_returns(c, last, ok)[0]
        r = np.diff(np.log(c), axis=0)
        self.assertLess(np.nanstd(g[200:, 13]), .4 * r[199:, 13].std())
        self.assertTrue(np.isnan(g[:M.FIT]).all())                  # no beta yet

    def test_later_bars_do_not_matter(self):
        c, last, ok = world()
        q = np.random.default_rng(1).random(c.shape)
        a = numbers(c, last, ok, q)
        c2, q2 = c.copy(), q.copy()
        c2[390:] *= 3
        q2[390:] = 99
        b = numbers(c2, last, ok, q2)
        for k in a:
            np.testing.assert_allclose(a[k][:390], b[k][:390], err_msg=k)

    def test_gap_leaves_no_number(self):
        c, last, ok = world()
        last = last.copy()
        last[:300, 3] = 300                                         # another stretch begins at 300
        z = numbers(c, last, ok)["z3"]
        self.assertTrue(np.isfinite(z[299, 3]))
        self.assertTrue(np.isnan(z[300:, 3]).all())
        self.assertTrue(np.isfinite(z[300:, 4]).all())


class Shapes(unittest.TestCase):
    def test_smooth_above_jump(self):
        c, last, ok = world()
        s, j = np.zeros(N), np.zeros(N)
        s[383:401], j[392] = .01, .18
        c[:, 0], c[:, 1] = c[:, 0] * np.exp(np.cumsum(s)), c[:, 1] * np.exp(np.cumsum(j + np.where((np.arange(N) >= 383) & (np.arange(N) < 401), np.tile([.02, -.02], N // 2), 0)))
        d = numbers(c, last, ok)
        self.assertGreater(d["smooth"][400, 0], .9)
        self.assertLess(d["smooth"][400, 1], .6)
        self.assertGreater(min(d["z3"][400, 0], d["z3"][400, 1]), 1.5)

    def test_against_counts_falling_bars_only(self):
        c, last, ok = world()
        m = M.own_returns(c, last, ok)[1]
        x = np.zeros((N, 2))
        w = np.arange(N) > 370
        x[w & (m < 0), 0] = .02
        x[w & (m > 0), 1] = .02
        c2 = c.copy()
        c2[:, :2] *= np.exp(np.cumsum(x, 0))
        d = numbers(c2, last, ok)["against"]
        self.assertGreater(d[410, 0], d[410, 1] + 2)

    def test_upturn(self):
        c, last, ok = world()
        g = M.own_returns(c, last, ok)[0]
        q = np.ones(c.shape)
        q[:, 0] = np.where(g[:, 0] > 0, 9, 1)
        d = numbers(c, last, ok, q)["upturn"]
        self.assertGreater(d[410, 0], .75)
        self.assertLess(abs(d[410, 1] - .5), .25)

    def test_base_needs_the_narrow_range(self):
        c, last, ok = world()
        x = np.zeros((N, 2))
        x[250:310, 1] = .01                                         # a wide old range and a fall back
        x[310:370, 1] = -.01
        x[400:, 0] = x[400:, 1] = .05
        c[:, :2] *= np.exp(np.cumsum(x, 0))
        d = numbers(c, last, ok)
        self.assertTrue(d["new_high"][402, 0])
        self.assertLess(d["range"][402, 0], d["range"][402, 1])


class Signals(unittest.TestCase):
    def test_first_in_18(self):
        m = np.zeros((60, 1), bool)
        m[[5, 6, 20, 23, 50]] = True
        self.assertEqual(np.flatnonzero(M.fresh(m)[:, 0]).tolist(), [5, 50])

    def test_highest_fifth_needs_ten_coins(self):
        v, ok = np.tile(np.arange(12.), (2, 1)), np.ones((2, 12), bool)
        ok[1, :3] = False
        p = M.places(v, ok)
        self.assertEqual((p[0] >= .8).sum(), 2)
        self.assertTrue(np.isnan(p[1]).all())

    def test_only_in_silence(self):
        c, last, ok = world()
        c[380:, 0] *= np.exp(.02 * np.arange(1, N - 379))
        d = numbers(c, last, ok)
        quiet = np.ones(N, bool)
        a = M.rules(d, ok, quiet)["LONE"]
        self.assertTrue(a[380:, 0].any())
        quiet[380:] = False
        self.assertFalse(M.rules(d, ok, quiet)["LONE"][380:].any())


class Fallen(unittest.TestCase):
    def test_dip_deep_turn(self):
        c, last, ok = world()
        x = np.zeros((N, 3))
        x[383:401, 0] = -.01                                        # falls now
        x[330:395, 1:] = -.01                                       # fell for days
        x[395:401, 1] = .008                                        # and has turned
        c[:, :3] *= np.exp(np.cumsum(x, 0))
        d = numbers(c, last, ok)
        r = M.rules(d, ok, np.ones(N, bool))
        self.assertTrue(r["DIP"][380:401, 0].any())
        self.assertTrue(r["DEEP"][330:401, 1].any())
        self.assertTrue(r["TURN"][395:401, 1].any())
        self.assertFalse(r["TURN"][395:401, 2].any())
        self.assertFalse(any(r[k][380:401, 5].any() for k in ("DIP", "TURN")))

    def test_2023_only_in_the_check(self):
        _, first, second = M.ROUNDS["2"]["fallen"]
        self.assertEqual((first, second), ((2020, 2021, 2022), (2023,)))


class Shift(unittest.TestCase):
    def test_values_kept_dates_lost(self):
        x = np.full((3000, 2), np.nan)
        x[500:2900, 0] = np.arange(2400.)
        y = M.moved(x, 1)
        self.assertEqual(sorted(y[500:2900, 0]), sorted(x[500:2900, 0]))
        self.assertTrue(np.isnan(y[:500, 0]).all() and np.isnan(y[:, 1]).all())
        gap = np.abs(y[500:2900, 0] - x[500:2900, 0])
        self.assertGreaterEqual(np.minimum(gap, 2400 - gap).min(), 180 * M.BPD)


GOOD = {"least": 30, "net": 1., "years": {2020: 1., 2021: .5}, "p": .9, "above": 95, "cut": .5, "random_cut": .1, "edge": 2.}


class Verdicts(unittest.TestCase):
    def test_choice(self):
        self.assertEqual(M.choose({"a": GOOD, "b": {**GOOD, "edge": 3.}}), "b")
        for k, v in {"least": 24, "net": -.1, "years": {2020: 1., 2021: -.1}, "p": .79, "above": 89, "cut": 0.}.items():
            self.assertIsNone(M.choose({"a": {**GOOD, k: v}}), k)

    def test_check(self):
        r = {**GOOD, "excess": 1., "book_both": .5, "book_start": .4}
        self.assertTrue(M.passed(r, [0, 0, 0, 0, 2.], None))
        self.assertFalse(M.passed(r, [0, 0, 0, 2., 2.], None))
        self.assertTrue(M.passed(r, [0] * 5, [0, 0, 0, 0, 2.]))
        self.assertFalse(M.passed(r, [0] * 5, [0, 0, 0, 2., 2.]))
        for k, v in {"net": -.1, "years": {2022: 1., 2023: -.1}, "p": .79, "above": 79, "cut": 0., "book_both": .3}.items():
            self.assertFalse(M.passed({**r, k: v}, [0] * 5, None), k)

    def test_no_check_without_a_choice(self):
        with self.assertRaises(SystemExit):
            M.need({"price": None, "futures": None})

    def test_random_draws(self):
        rng = np.random.default_rng(3)
        n, k = 900, 30
        pay = rng.normal(0, 5, (n, k))
        ok = np.ones((n, k), bool)
        good, noise = np.zeros((n, k), bool), np.zeros((n, k), bool)
        for j in range(0, n, 6):
            good[j, np.argsort(-pay[j] + rng.normal(0, 6, k))[0]] = True
            noise[j, rng.integers(k)] = True
        f = lambda m: pay[m]                                        # noqa: E731
        self.assertGreater(M.against_random(good, ok, f, 7)["above"], 95)
        self.assertLess(M.against_random(noise, ok, f, 7)["above"], 98)


if __name__ == "__main__":
    unittest.main()
