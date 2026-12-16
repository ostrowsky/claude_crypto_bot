"""Exits for the quiet-recovery detector (recovery-exits-1217-spec.md). Written BEFORE the code. Synthetic, offline.

Interface (files/recovery_exits.py):
  indicators(t, c, h, l) -> sd, atr of one continuous segment
  signals(P) -> bool[T, S]; P: dict t, o, c, h, l, sd, atr
  thin(flags) -> [(bar, coin)] with 24 h spacing
  run_exits(P, bars, coins) -> {rule: (exit_bar, net)}; exit_bar = fill bar, -1 if closed at the segment end
  excess(net, month, cnet, cmonth) -> per-signal excess
  pick(table) -> name or None; verdict(excess_lo, net_lo)
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import recovery_exits as R


def panel(c, sd=0.02, atr=1.0, o=None, l=None):
    c = np.asarray(c, float)[:, None]
    o = np.r_[c[:1], c[:-1]] if o is None else np.asarray(o, float)[:, None]
    l = c - 0.5 if l is None else np.asarray(l, float)[:, None]
    return dict(t=np.arange(len(c)) * R.BAR_MS, o=o, c=c, h=c + 0.5, l=l, sd=np.full_like(c, sd), atr=np.full_like(c, atr))


def one(P, rule, e=1):
    x, n = R.run_exits(P, np.array([e]), np.array([0]))[rule]
    return int(x[0]), float(n[0])


class Detector(unittest.TestCase):
    def series(self):
        c = [100.0] * 60 + [92.0] * 11 + [91.0, 92.0, 92.5, 93.0] + [93.0] * 5
        l = [x - 0.5 for x in c]
        l[74] = l[73] + 0.4
        return c, l

    def test_fires_one_bar_after_the_early_bar(self):
        c, l = self.series()
        f = R.signals(panel(c, l=l))
        self.assertEqual(np.flatnonzero(f[:, 0]).tolist(), [74])

    def test_volatile_coin_is_ignored(self):
        c, l = self.series()
        self.assertFalse(R.signals(panel(c, sd=0.031, l=l)).any())

    def test_does_not_read_the_future(self):
        c, l = self.series()
        a = R.signals(panel(c, l=l))[:75]
        c2 = c[:75] + [10.0] * 5
        self.assertTrue((a == R.signals(panel(c2, l=l))[:75]).all())

    def test_thin_keeps_24h_spacing(self):
        f = np.zeros((20, 1), bool)
        f[[2, 5, 8, 9]] = True
        self.assertEqual(R.thin(f), [(2, 0), (8, 0)])

    def test_indicators(self):
        n = 6 * 70
        t = np.arange(n) * R.BAR_MS
        c = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, n)))
        sd, atr = R.indicators(t, c, c + 1, c - 1)
        d = np.diff(np.log(c[5::6]))
        first = 60 * 6 + 5
        self.assertTrue(np.isnan(sd[:first]).all())
        self.assertAlmostEqual(sd[first], d[:60].std(ddof=1), places=12)
        self.assertAlmostEqual(atr[0], 2.0)


class Exits(unittest.TestCase):
    """Entry at bar 1's open = 100."""

    def test_every_rule_is_present(self):
        self.assertEqual(list(R.RULES), ["PATIENT", "A3", "A6", "A8", "S2", "S3", "S4", "S5", "T5", "T10", "T20", "DL5", "CLX"])

    def test_cost_both_sides_and_next_open_fill(self):
        c = [100.0] * 100
        x, n = one(panel(c), "T5")
        self.assertEqual(x, 1 + 30)
        self.assertAlmostEqual(n, 0.9985 / 1.0015 - 1)

    def test_sigma_trail(self):
        c = [100, 100, 110, 110 * math.exp(-0.039), 110 * math.exp(-0.041), 90] + [90] * 400
        self.assertEqual(one(panel(c), "S2")[0], 5)
        self.assertEqual(one(panel(c), "S3")[0], 6)

    def test_atr_trail_and_floor_never_falls(self):
        c = [100, 100, 110, 108, 106.5] + [106.5] * 400
        P = panel(c)
        P["atr"][4:] = 50                                     # ATR explodes: the floor 107 must stay
        self.assertEqual(one(P, "A3")[0], 5)
        self.assertEqual(one(P, "A6")[0], 361)                # 60-day cap

    def test_patient_lock_keeps_85_percent(self):
        c = [100, 100, 110, 108.6, 108.4] + [108.4] * 400
        self.assertEqual(one(panel(c, atr=3.0), "PATIENT")[0], 5)
        self.assertEqual(one(panel(c, atr=3.0), "A6")[0], 361)

    def test_time_exit_has_a_fixed_stop(self):
        c = [100, 100, 130, 95, 94.0] + [94.0] * 400          # 3 sigma stop = 94.18, not trailing
        self.assertEqual(one(panel(c), "T20")[0], 5)

    def test_donchian_low(self):
        c = [100.0] * 40 + [120.0] * 31 + [119.0] + [119.0] * 400
        self.assertEqual(one(panel(c), "DL5", e=39)[0], 72)

    def test_climax(self):
        c = [100, 100, 100, 100, 100, 100, 100, 109.0] + [109.0] * 400
        self.assertEqual(one(panel(c), "CLX")[0], 8)
        slow = list(100 * np.exp(np.arange(60) * 0.002)) + [112.0] * 400
        self.assertEqual(one(panel(slow), "CLX")[0], 361)

    def test_segment_end_closes_at_last_close(self):
        c = [100, 100, 101, 102, 103] + [np.nan] * 10
        x, n = one(panel(c), "S5")
        self.assertEqual(x, -1)
        self.assertAlmostEqual(n, 1.03 * 0.9985 / 1.0015 - 1)

    def test_gap_is_not_bridged(self):
        c = [100, 100, 101, np.nan, 200] + [200.0] * 400
        self.assertAlmostEqual(one(panel(c), "S5")[1], 1.01 * 0.9985 / 1.0015 - 1)


class Decide(unittest.TestCase):
    def test_excess_is_against_the_same_month(self):
        e = R.excess(np.array([0.05, 0.01]), np.array([1, 2]), np.array([0.02, 0.04, 0.0]), np.array([1, 1, 2]))
        np.testing.assert_allclose(e, [0.02, 0.01])

    def test_month_without_control_is_nan(self):
        self.assertTrue(np.isnan(R.excess(np.array([0.1]), np.array([3]), np.array([0.0]), np.array([1]))[0]))

    def test_pick(self):
        t = {"PATIENT": dict(net=.1, excess=.2), "S2": dict(net=-.1, excess=.9), "S3": dict(net=.1, excess=.3), "A3": dict(net=.2, excess=.25)}
        self.assertEqual(R.pick(t), "S3")
        t["PATIENT"]["excess"] = .5
        self.assertIsNone(R.pick(t))

    def test_verdict(self):
        self.assertEqual([R.verdict(.1, .1), R.verdict(.1, -.1), R.verdict(-.1, .1)], ["ACCEPT", "EDGE_ONLY", "NOT_SHOWN"])

    def test_bot_does_not_import_it(self):
        for f in ("bot.py", "monitor.py", "strategy.py", "config.py"):
            self.assertNotIn("recovery_exits", (HERE / f).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
