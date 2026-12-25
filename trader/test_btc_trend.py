"""btc-trend-signal-1225-spec.md section 7, written before the code."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import btc_trend as B             # noqa: E402
import p6_core as P               # noqa: E402

H4 = P.BAR_MS


def bars(c, t0=0):
    c = np.asarray(c, float)
    o = np.r_[c[0], c[:-1]]
    return {"t": t0 + np.arange(len(c), dtype=np.int64) * H4, "o": o, "h": np.maximum(o, c), "l": np.minimum(o, c), "c": c, "q": np.ones(len(c))}


def noisy(n=900, seed=1, step=.008):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, step, n)))


class TestBars(unittest.TestCase):
    def test_missing_bars_are_filled_flat(self):
        b = {k: np.delete(v, [3, 4]) for k, v in bars([1, 2, 3, 4, 5, 6.]).items()}
        g = B.fill(b)
        self.assertEqual(len(g["t"]), 6)
        self.assertTrue((np.diff(g["t"]) == H4).all())
        for k in "ohlc":
            self.assertEqual(g[k][3], 3.)
        self.assertEqual(g["q"][4], 0.)


class TestEntries(unittest.TestCase):
    def series(self, tail):
        c = np.r_[100 + np.sin(np.arange(400)), tail]
        s = P.prepare(bars(c))
        s["sd"] = np.full(len(c), .02)
        return s

    def test_high5_is_above_all_previous_closes(self):
        s = self.series([101.2, 101.1, 101.3])
        f = B.entries(s)["HIGH5"]
        self.assertEqual(f[400:].tolist(), [True, False, True])

    def test_surge_then_hold_then_new_high_fires_once(self):
        s = self.series([100, 100, 102, 104, 103, 103.5, 104.5, 105, 106])
        f = np.flatnonzero(B.entries(s)["SURGE"][400:])
        self.assertEqual(f.tolist(), [6])

    def test_surge_is_void_after_a_close_below_its_start(self):
        s = self.series([100, 100, 102, 104, 99, 103.5, 104.5])
        self.assertFalse(B.entries(s)["SURGE"][400:].any())

    def test_rebound_fires_when_two_sd_above_the_low(self):
        c = np.r_[np.linspace(120, 100, 400), 101, 103, 104.5, 106]
        s = P.prepare(bars(c))
        s["sd"] = np.full(len(c), .02)
        s.update(P.swing(s["c"], s["sd"]))
        self.assertEqual(np.flatnonzero(B.entries(s)["REBOUND"][400:]).tolist(), [2])

    def test_no_look_ahead(self):
        c = noisy()
        a = B.entries(P.prepare(bars(c)))
        d = c.copy()
        d[701:] *= 3
        z = B.entries(P.prepare(bars(d)))
        for k in B.ENTRIES:
            np.testing.assert_array_equal(a[k][:701], z[k][:701], err_msg=k)


class TestTrades(unittest.TestCase):
    def test_wide_exit_fill_and_cost(self):
        s = P.prepare(bars(np.r_[np.full(10, 100.), 100, 110, 120, 113, 112, 112]))
        s["sd"] = np.full(16, .02)
        r = B.exit_wide(s, 10)
        self.assertEqual(r["x"], 14)                      # close 113 < 120*exp(-.05), sold at the next open
        self.assertAlmostEqual(r["net"], 113 / 100 * P.KEEP - 1)

    def test_one_position_at_a_time(self):
        s = P.prepare(bars(noisy()))
        for x in B.EXITS:
            z = B.trades(s, np.ones(len(s["c"]), bool), x)
            self.assertGreater(len(z), 3)
            for a, b in zip(z, z[1:]):
                self.assertGreater(b[0], a[1])

    def test_trades_do_not_start_without_volatility(self):
        s = P.prepare(bars(noisy()))
        z = B.trades(s, np.ones(len(s["c"]), bool), "WIDE")
        self.assertTrue(np.isfinite(s["sd"][z[0][0] - 1]))


class TestMeasures(unittest.TestCase):
    def setUp(self):
        c = np.r_[np.full(10, 100.), 100 * np.exp(np.linspace(0, .3, 31)), np.full(9, 100.)]
        self.s = {**bars(c), "sd": np.full(50, .02)}
        self.R = [{"t0": 10, "t1": 40, "third": 20, "g": .3}]

    def m(self, z):
        return B.measure(self.s, z, self.R, 0, 50 * H4)

    def test_caught_kept_early(self):
        r = self.m([(15, 30, .1)])
        self.assertEqual((r["caught"], r["early"], r["false"], r["n"]), (1., 1., 0., 1))
        self.assertAlmostEqual(r["kept"], (30 - 15) * .01 / .3, places=6)   # opens lag the closes by one bar

    def test_late_and_false_signals(self):
        r = self.m([(5, 8, -.01), (30, 35, .02)])
        self.assertEqual((r["caught"], r["early"], r["false"]), (0., 0., .5))
        self.assertAlmostEqual(r["net"], .5)

    def test_window_limits(self):
        r = B.measure(self.s, [(5, 8, -.01), (15, 30, .1)], self.R, 12 * H4, 50 * H4)
        self.assertEqual((r["n"], r["trends"]), (1, 0))


class TestWindows(unittest.TestCase):
    def test_choice_window_holds_no_later_bar(self):
        n = (B.ms("2023-06-01") - B.ms("2017-11-01")) // H4
        b = B.cut(bars(np.ones(n), B.ms("2017-11-01")), "choose")
        self.assertLess(b["t"][-1], B.ms("2023-01-01"))
        self.assertEqual(b["t"][0], B.ms("2018-03-01") - B.WARM * H4)


class TestDecision(unittest.TestCase):
    def test_choice(self):
        t = {"a": {"caught": .39, "n": 99, "z_kept": 9.}, "b": {"caught": .5, "n": 19, "z_kept": 8.},
             "c": {"caught": .5, "n": 30, "z_kept": .2}, "d": {"caught": .4, "n": 20, "z_kept": .7}}
        self.assertEqual(B.choose(t), "d")
        self.assertIsNone(B.choose({"a": t["a"]}))

    def test_verdict(self):
        ok = {"caught": .4, "kept": .6, "net": .5}
        p = {"kept": .5, "net": .4}
        self.assertEqual(B.verdict(ok, p), "SHADOW")
        self.assertEqual(B.verdict({**ok, "net": .3}, p), "INFO_ONLY")
        self.assertEqual(B.verdict({**ok, "net": -.1}, {"kept": .5, "net": -.2}), "INFO_ONLY")
        self.assertEqual(B.verdict({**ok, "kept": .5}, p), "NOT_PASSED")
        self.assertEqual(B.verdict({**ok, "caught": .39}, p), "NOT_PASSED")

    def test_second_look_verdict(self):
        r = lambda caught, net, value: {"net": value, "worlds": {"caught": {"share_below": caught}, "net": {"share_below": net}}}   # noqa: E731
        self.assertEqual(B.verdict2(r(.975, .975, 1.)), "SHADOW")
        self.assertEqual(B.verdict2(r(.99, .97, 1.)), "INFO_ONLY")
        self.assertEqual(B.verdict2(r(.99, .99, -.1)), "INFO_ONLY")
        self.assertEqual(B.verdict2(r(.97, .99, 1.)), "NOT_PASSED")
        self.assertEqual(B.SECOND, "HIGH20|B")

    def test_look_needs_choice_and_opens_once(self):
        self.assertIn("choice", B.look_blocked(None, False))
        self.assertIn("already", B.look_blocked({"winner": "x"}, True))
        self.assertIn("STOP", B.look_blocked({"winner": None}, False))
        self.assertIsNone(B.look_blocked({"winner": "x"}, False))


if __name__ == "__main__":
    unittest.main()
