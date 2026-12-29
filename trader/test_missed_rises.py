"""Tests of docs/specs/features/missed-rises-1229-spec.md."""
import unittest

import numpy as np

import missed_rises as M

P = M.P


def swing_of(c, sd=.02):
    c = np.asarray(c, float)
    s = {"c": c, "sd": np.full(len(c), sd)}
    s.update(P.swing(c, s["sd"]))
    return s


class Alarm(unittest.TestCase):
    def path(self):
        up = np.exp(np.r_[np.linspace(0, -.10, 20), np.linspace(-.10, .10, 40), np.linspace(.10, -.05, 15), np.linspace(-.05, .0, 6), np.linspace(.0, -.2, 10), np.linspace(-.2, -.15, 9)])
        return swing_of(100 * up)

    def test_first_crossing_once_a_swing(self):
        s = self.path()
        a = M.alarms(s)
        lg = np.log(s["c"])
        need = max(P.GAIN, P.GAIN_SD * .02) / 3
        self.assertEqual(len({x["low"] for x in a}), len(a))
        for x in a:
            self.assertGreaterEqual(lg[x["j"]] - lg[x["low"]], need)
            self.assertLess(lg[x["j"] - 1] - lg[x["low"]], need)

    def test_success_failure_and_open(self):
        a = M.alarms(self.path())
        self.assertEqual([x["good"] for x in a], [1, 0, -1])

    def test_no_later_bar_is_read(self):
        s = self.path()
        full = M.alarms(s)
        for cut in (30, 60, 80):
            part = M.alarms(swing_of(s["c"][:cut]))
            self.assertEqual([(x["j"], x["low"]) for x in part], [(x["j"], x["low"]) for x in full if x["j"] < cut])


class Notices(unittest.TestCase):
    def test_kinds(self):
        for t, k in (("Binance Will Support the Kava (KAVA) Network Upgrade", "upgrade"), ("Binance Will Delist BTT, NANO", "warning"), ("Trade ANKR & Win 1,000,000 ANKR", "contest"),
                     ("Binance Staking Launches NEAR Staking", "earn"), ("Binance Adds ADA/TUSD Trading Pair", "new"), ("Notice of Removal of X (XXX)", "warning")):
            self.assertEqual(M.kind(t), k, t)

    def test_tickers(self):
        self.assertEqual(M.tickers("Binance Adds ADA/TUSD & XRP/BNB Trading Pairs"), {"ADA", "XRP"})
        self.assertEqual(M.tickers("Binance Will Support the Waves（WAVES）Network Upgrade (2021-10-25)"), {"WAVES"})

    def test_nothing_after_the_close(self):
        ev = {"KAVA": [(1000, "new", "x"), (5000, "upgrade", "y")]}
        self.assertEqual(M.named(ev, "KAVA", 4999, 10_000), {"new"})
        self.assertEqual(M.named(ev, "KAVA", 5000, 10_000), {"new", "upgrade"})
        self.assertEqual(M.named(ev, "KAVA", 5000, 1000), {"upgrade"})
        self.assertEqual(M.named(ev, "ADA", 5000, 1000), set())


class Table(unittest.TestCase):
    def test_fifths(self):
        v, ok = np.arange(40.)[None].repeat(2, 0), np.ones((2, 40), bool)
        ok[1, 8:] = False
        q = M.place(v, ok, np.array([0, 0, 0, 1]), np.array([0, 20, 39, 3]))
        self.assertTrue(q[0] < .2 and .2 < q[1] < .8 and q[2] > .8 and np.isnan(q[3]))

    def rows(self, gain, seed=0):
        r = np.random.default_rng(seed)
        n = 2400
        month = np.repeat(np.arange(24), 100)
        f = r.random(n) < .2
        return f, month, np.arange(n) // 2, r.normal(0, 5, n) + gain * f

    def test_planted_and_noise(self):
        f, m, b, y = self.rows(2.)
        r = M.line(f, m, b, y)
        self.assertAlmostEqual(r["gain"], 2., delta=.7)
        self.assertGreater(r["p"], .99)
        z = [M.line(*self.rows(0., s))["z"] for s in range(1, 21)]
        self.assertLess(abs(np.mean(z)), .8)

    def test_gain_of_a_month_is_not_the_gain_of_a_line(self):
        f, m, b, _ = self.rows(0.)
        f = np.random.default_rng(5).random(len(m)) < m / 30       # flags are frequent in good months
        self.assertAlmostEqual(M.line(f, m, b, m.astype(float))["gain"], 0., places=9)

    def test_verdict_needs_every_condition(self):
        r = {"p": .9, "z": 3., "years": {2020: 1., 2021: 1.}, "signals": {2020: 30, 2021: 30}, "excess": 1.}
        self.assertTrue(M.fit(r, 2.))
        for k, v in (("p", .7), ("z", 1.), ("years", {2020: -1., 2021: 3.}), ("signals", {2020: 10, 2021: 90}), ("excess", -.1)):
            self.assertFalse(M.fit({**r, k: v}, 2.), k)


if __name__ == "__main__":
    unittest.main()
