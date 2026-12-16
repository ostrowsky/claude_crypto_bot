"""Multi-day uptrend signals (multiday-trend-signals-1216-spec.md section 7). Written BEFORE the code. Synthetic, offline.

Interface the tests fix (files/multiday_trend.py):
  BPD = 6 bars a day; BAR_MS
  to_4h(t, o, c) -> (t4, o4, c4)                          bars with >= 12 of 16 quarters
  build(series, t_from, t_to) -> Panel(ts, O, C, syms)    [T, S], NaN = missing
  sigma_daily(p) -> [T, S]
  label_trends(c, sig) -> [{"t0", "t1", "third", "g"}]
  entries(p, sig, step) -> {name: bool[T, S]}; filters(p) -> {name: bool[T, S]}; exit_flags(p) -> {"MA10", "DL5"}
  simulate(p, sig, E, eidx, exits, flags, daily, cost) -> Sim(hold[V, T, S], trades)   trades: dict of arrays
  trend_metrics(hold, p, trends) -> {"early", "captured", "exposure"} per variant
  delayed(entry_bars, T, S, seed) -> bool[T, S]
In files/_backtest_multiday_trend.py: candidates(), eligible(r), admitted(r), select(res), open_test(marker, info)
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DAY = 86_400_000
D0 = 1_704_067_200_000                                   # 2024-01-01 00:00 UTC


def panel(cols, opens=None):
    import multiday_trend as M
    C = np.array(cols, dtype=float)
    if C.ndim == 1:
        C = C[:, None]
    ts = D0 + np.arange(len(C), dtype=np.int64) * M.BAR_MS
    O = np.vstack([C[:1], C[:-1]]) if opens is None else np.array(opens, dtype=float).reshape(C.shape)
    return M.Panel(ts, O, C, ["S%d" % i for i in range(C.shape[1])])


def noisy(n, seed=0, sd=0.01, s=1, drift=0.0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(drift, sd, (n, s)), axis=0))


class TestBars(unittest.TestCase):
    def test_aggregation_and_the_12_bar_rule(self):
        import multiday_trend as M
        q = 900_000
        t = D0 + np.arange(48, dtype=np.int64) * q
        o, c = np.arange(48.0), np.arange(48.0) + 0.5
        keep = np.r_[0:16, 16:27, 32:44]                  # full bar, 11 quarters, 12 quarters
        t4, o4, c4 = M.to_4h(t[keep], o[keep], c[keep])
        self.assertEqual(t4.tolist(), [D0, D0 + 2 * M.BAR_MS])
        self.assertEqual(o4.tolist(), [0.0, 32.0])
        self.assertEqual(c4.tolist(), [15.5, 43.5])
        p = M.build({"A": (t4, o4, c4)}, D0, D0 + 4 * M.BAR_MS)
        self.assertEqual(p.C.shape, (4, 1))
        self.assertTrue(math.isnan(p.C[1, 0]))
        self.assertEqual(p.C[2, 0], 43.5)


class TestSigma(unittest.TestCase):
    def test_past_days_only_and_clip(self):
        import multiday_trend as M
        c = noisy(6 * 100, 1, 0.02)
        s1 = M.sigma_daily(panel(c))
        d = c.copy()
        d[6 * 70:] *= 3
        s2 = M.sigma_daily(panel(d))
        np.testing.assert_allclose(s1[:6 * 70 - 1], s2[:6 * 70 - 1])
        self.assertTrue(np.isnan(s1[6 * 29, 0]))           # fewer than 30 daily returns
        t = 6 * 80 + 5                                     # last bar of day 80: the day counts
        day = np.log(c[5::6, 0])
        r = np.diff(day)[80 - 60:80]
        self.assertAlmostEqual(s1[t, 0], np.clip(np.std(r, ddof=1), 0.01, 0.12), places=9)
        self.assertAlmostEqual(M.sigma_daily(panel(np.full(600, 5.0)))[-1, 0], 0.01)


class TestLabels(unittest.TestCase):
    def leg(self, tail):
        up = 100 * np.exp(np.linspace(0, 0.12, 31))        # +12 % log in 5 days
        return np.r_[np.full(5, 100.0), up, tail]

    def test_trend_found_with_trough_peak_and_third(self):
        import multiday_trend as M
        c = self.leg(112.75 * np.exp(-np.linspace(0.01, 0.1, 10)))
        sig = np.full(len(c), 0.02)
        tr = M.label_trends(c, sig)
        self.assertEqual(len(tr), 1)
        x = tr[0]
        self.assertEqual(x["t1"], 35)
        self.assertAlmostEqual(x["g"], 0.12, places=6)
        self.assertGreaterEqual(math.log(c[x["third"]] / c[x["t0"]]), 0.04 - 1e-9)
        self.assertLess(math.log(c[x["third"] - 1] / c[x["t0"]]), 0.04)

    def test_shallow_pullback_does_not_end_it(self):
        import multiday_trend as M
        up1 = 100 * np.exp(np.linspace(0, 0.06, 16))
        dip = up1[-1] * np.exp(-np.array([0.02, 0.04, 0.02]))   # 0.04 < 2.5 * 0.02
        up2 = up1[-1] * np.exp(np.linspace(0.01, 0.08, 16))
        c = np.r_[up1, dip, up2, up2[-1] * np.exp(-np.linspace(0.02, 0.1, 6))]
        tr = M.label_trends(c, np.full(len(c), 0.02))
        self.assertEqual(len(tr), 1)
        self.assertAlmostEqual(tr[0]["g"], 0.14, places=6)

    def test_too_small_too_short_and_unfinished(self):
        import multiday_trend as M
        down = lambda p: p * np.exp(-np.linspace(0.02, 0.3, 10))     # noqa: E731
        small = 100 * np.exp(np.linspace(0, 0.07, 31))
        short = 100 * np.exp(np.linspace(0, 0.20, 13))     # 2 days
        c = np.r_[small, down(small[-1])]
        self.assertEqual(M.label_trends(c, np.full(len(c), 0.015)), [])
        c = np.r_[short, down(short[-1])]
        self.assertEqual(M.label_trends(c, np.full(len(c), 0.02)), [])
        c = 100 * np.exp(np.linspace(0, 0.3, 61))          # never reversed
        self.assertEqual(M.label_trends(c, np.full(len(c), 0.02)), [])

    def test_crash_below_the_trough_in_one_bar_keeps_the_finished_trend(self):
        import multiday_trend as M
        up = np.linspace(100, 130, 40)
        c = np.r_[105, up, 90, np.linspace(90, 91, 5)]     # one 4h bar from the peak to below the trough
        tr = M.label_trends(c, np.full(len(c), 0.02))
        self.assertEqual([(x["t0"], x["t1"]) for x in tr], [(1, 40)])
        self.assertAlmostEqual(tr[0]["g"], math.log(1.3))


class TestEntries(unittest.TestCase):
    def test_donchian_uses_previous_days_only(self):
        import multiday_trend as M
        c = np.r_[np.full(6 * 40, 100.0), 101.0, 101.0, 102.0]
        p = panel(c)
        e = M.entries(p, np.full(p.C.shape, 0.02), 1)["DON5"][:, 0]
        self.assertFalse(e[:240].any())
        self.assertEqual(e[240:].tolist(), [True, False, True])

    def test_turn_fires_once_on_the_rise_from_the_low(self):
        import multiday_trend as M
        c = np.r_[np.full(6 * 40, 100.0), 100 * np.exp(np.linspace(0.01, 0.10, 10))]
        p = panel(c)
        e = M.entries(p, np.full(p.C.shape, 0.02), 1)
        self.assertEqual(np.flatnonzero(e["TURN2"][:, 0]).tolist(), [243])          # 0.04 above the low
        self.assertEqual(np.flatnonzero(e["TURN3"][:, 0]).tolist(), [245])          # 0.06

    def test_ma_cross_is_a_rising_edge(self):
        import multiday_trend as M
        c = np.r_[100 * np.exp(-np.linspace(0, 0.3, 6 * 40)), 74 * np.exp(np.linspace(0.005, 0.4, 6 * 20))]
        p = panel(c)
        e = M.entries(p, np.full(p.C.shape, 0.02), 1)["MA7_25"][:, 0]
        self.assertEqual(int(e.sum()), 1)
        t = int(np.flatnonzero(e)[0])
        f = lambda n, k: c[k - n * 6 + 1:k + 1].mean()     # noqa: E731
        self.assertGreater(f(7, t), f(25, t))
        self.assertLessEqual(f(7, t - 1), f(25, t - 1))

    def test_grind_needs_a_steady_rise(self):
        import multiday_trend as M
        flat = np.full(6 * 40, 100.0)
        steady = 100 * np.exp(np.linspace(0.001, 0.08, 6 * 6))
        rng = np.random.default_rng(5)
        rough = 100 * np.exp(rng.normal(0, 0.05, 6 * 6))
        s = np.full((len(flat) + 36, 1), 0.02)
        self.assertGreaterEqual(M.entries(panel(np.r_[flat, steady]), s, 1)["GRIND4"].sum(), 1)
        self.assertEqual(M.entries(panel(np.r_[flat, rough]), s, 1)["GRIND4"].sum(), 0)

    def test_daily_step_compares_with_yesterday(self):
        import multiday_trend as M
        c = np.r_[np.full(6 * 40, 100.0), 100 * np.exp(np.linspace(0.01, 0.12, 12))]
        p = panel(c)
        e = M.entries(p, np.full(p.C.shape, 0.02), 6)["TURN2"][:, 0]
        self.assertTrue(e[245])                            # last bar of the day: true now, false a day ago
        self.assertFalse(e[251])                           # still true, but it was true a day ago

    def test_no_look_ahead(self):
        import multiday_trend as M
        c = noisy(6 * 120, 7, 0.02, 12)
        d = c.copy()
        d[500:] *= np.exp(np.random.default_rng(8).normal(0, 0.2, d[500:].shape))
        a, b = panel(c), panel(d)
        sa, sb = M.sigma_daily(a), M.sigma_daily(b)
        for step in (1, 6):
            x, y = M.entries(a, sa, step), M.entries(b, sb, step)
            self.assertEqual(set(x), {"DON5", "DON10", "DON20", "MA7_25", "MA3_10", "TURN2", "TURN3", "GRIND4", "GRIND6"})
            for k in x:
                np.testing.assert_array_equal(x[k][:500], y[k][:500], err_msg=k)
        for x, y in ((M.filters(a), M.filters(b)), (M.exit_flags(a), M.exit_flags(b))):
            for k in x:
                np.testing.assert_array_equal(x[k][:500], y[k][:500], err_msg=k)


class TestSimulate(unittest.TestCase):
    def run1(self, c, entry_at, exit_="TR2", daily=False, opens=None, sig=0.02, cost=0.003):
        import multiday_trend as M
        p = panel(c, opens)
        E = np.zeros((1,) + p.C.shape, dtype=bool)
        E[0, entry_at, 0] = True
        fl = {k: np.zeros(p.C.shape, dtype=bool) for k in ("MA10", "DL5")}
        return p, M.simulate(p, np.full(p.C.shape, sig), E, [0], [exit_], fl, daily, cost)

    def test_fill_next_open_trailing_stop_and_cost(self):
        c = [100, 100, 102, 106, 105, 101, 100, 100]
        o = [100, 100, 101, 102, 106, 105, 99, 100]
        p, s = self.run1(c, [1], opens=o)                  # peak 106, stop 106 * exp(-0.04) = 101.84 -> bar 5
        t = s.trades
        self.assertEqual(len(t["v"]), 1)
        self.assertEqual((t["e"][0], t["x"][0]), (1, 5))
        self.assertEqual((t["px_in"][0], t["px_out"][0]), (101.0, 99.0))
        self.assertAlmostEqual(t["net"][0], 99 / 101 * (1 - 0.003) - 1)
        self.assertFalse(t["censored"][0])
        self.assertEqual(s.hold[0, :, 0].tolist(), [False, True, True, True, True, False, False, False])

    def test_no_entry_on_the_exit_bar(self):
        c = [100, 100, 110, 100, 100, 100]
        _, s = self.run1(c, [1, 3])
        self.assertEqual(s.trades["e"].tolist(), [1])
        _, s = self.run1(c, [1, 4])
        self.assertEqual(s.trades["e"].tolist(), [1, 4])

    def test_flag_exit_also_has_the_3_sigma_stop(self):
        c = [100, 100, 110, 103.9, 103, 103]               # 110 * exp(-0.06) = 103.59
        _, s = self.run1(c, [1], exit_="MA10")
        self.assertEqual(s.trades["x"].tolist(), [4])

    def test_daily_cadence_decides_on_the_last_bar_of_the_day(self):
        c = [100.0] * 12 + [90.0] * 12
        _, s = self.run1(c, [3, 5], daily=True)            # bar 3 is mid-day: ignored
        self.assertEqual(s.trades["e"].tolist(), [5])
        self.assertEqual(s.trades["x"].tolist(), [17])     # the fall is seen at the close of its day

    def test_missing_bars_and_end_of_data(self):
        c = [100, 100, np.nan, 104, 105, 106]
        o = [100, 100, np.nan, 103, 104, 105]
        _, s = self.run1(c, [1], opens=o)
        self.assertEqual(s.trades["px_in"].tolist(), [103.0])      # the first bar that exists
        self.assertEqual(s.trades["px_out"].tolist(), [106.0])
        self.assertTrue(s.trades["censored"][0])


class TestMetrics(unittest.TestCase):
    def test_early_captured_exposure(self):
        import multiday_trend as M
        c = np.r_[np.full(2, 100.0), 100 * np.exp(np.linspace(0.01, 0.12, 12)), np.full(6, 100.0)]
        p = panel(c)
        tr = [dict(s=0, t0=1, t1=13, third=5, g=0.12)]
        hold = np.zeros((3, len(c), 1), dtype=bool)
        hold[0, 5:13] = True                               # in at one third, out at the peak
        hold[1, 6:18] = True                               # one bar late, held past the peak
        m = M.trend_metrics(hold, p, tr)
        self.assertEqual(m["early"].tolist(), [1.0, 0.0, 0.0])
        self.assertAlmostEqual(m["captured"][0], (0.12 - 0.04) / 0.12)
        self.assertAlmostEqual(m["captured"][1], (0.12 - 0.05) / 0.12)
        self.assertAlmostEqual(m["exposure"][0], 8 / 19)


class TestDelay(unittest.TestCase):
    def test_only_later_and_within_bounds(self):
        import multiday_trend as M
        src = np.array([[100, 0], [200, 1], [300, 0]])
        seen = set()
        for seed in range(40):
            E = M.delayed(src, 1000, 2, seed)
            for s in (0, 1):
                got = np.flatnonzero(E[:, s])
                base = src[src[:, 1] == s][:, 0]
                self.assertEqual(len(got), len(base))
                for g, b in zip(sorted(got), sorted(base)):
                    self.assertGreaterEqual(g - base.min(), 42)
            d = np.flatnonzero(E[:, 1])[0] - 200
            self.assertEqual(d % 6, 0)
            self.assertTrue(42 <= d <= 360)
            seen.add(d)
        self.assertGreater(len(seen), 10)


def res(early=0.5, sig=2.0, n=500, t=2.0, lo=0.001, ex=0.01, p95=0.005, yrs=(1, 1, 1, 1, -1, -1)):
    return {"early": early, "signals_per_day": sig, "n": n, "t_excess": t, "mean_net_lo95": lo, "mean_excess": ex,
            "delay_p95": p95, "excess_by_year": {str(2018 + i): v for i, v in enumerate(yrs)}}


class TestSelection(unittest.TestCase):
    def test_216_candidates(self):
        import _backtest_multiday_trend as B
        self.assertEqual(len(B.candidates()), 216)
        self.assertEqual(len({c.name for c in B.candidates()}), 216)

    def test_eligible(self):
        import _backtest_multiday_trend as B
        self.assertTrue(B.eligible(res()))
        for bad in (res(early=0.39), res(sig=3.01), res(n=299)):
            self.assertFalse(B.eligible(bad))

    def test_select_largest_t_among_the_eligible(self):
        import _backtest_multiday_trend as B
        r = {"a": res(t=1.0), "b": res(t=3.0, early=0.1), "c": res(t=2.0)}
        self.assertEqual(B.select(r), "c")
        self.assertIsNone(B.select({"b": res(early=0.1)}))

    def test_admitted_needs_all_three(self):
        import _backtest_multiday_trend as B
        self.assertTrue(B.admitted(res())[0])
        for bad in (res(lo=0.0), res(ex=0.005, p95=0.005), res(yrs=(1, 1, 1, -1, -1, -1))):
            self.assertFalse(B.admitted(bad)[0])

    def test_verdict(self):
        import _backtest_multiday_trend as B
        self.assertEqual(B.verdict(res()), "ACCEPT")
        self.assertEqual(B.verdict(res(lo=-0.001)), "SIGNAL_ONLY")
        self.assertEqual(B.verdict(res(ex=0.001)), "REJECT")
        self.assertEqual(B.verdict(res(early=0.3)), "REJECT")
        self.assertEqual(B.verdict(res(sig=4)), "REJECT")

    def test_the_test_half_opens_once_and_only_for_an_admitted_winner(self):
        import _backtest_multiday_trend as B
        m = Path(tempfile.mkdtemp()) / "MDT_TEST_OPENED.json"
        with self.assertRaises(RuntimeError):
            B.open_test(m, {"winner": None, "admitted": False})
        with self.assertRaises(RuntimeError):
            B.open_test(m, {"winner": "x", "admitted": False})
        self.assertFalse(m.exists())
        B.open_test(m, {"winner": "x", "admitted": True})
        with self.assertRaises(RuntimeError):
            B.open_test(m, {"winner": "x", "admitted": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
