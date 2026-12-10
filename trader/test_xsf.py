"""XSF cross-sectional funding factor (xsf-funding-factor-1210-spec.md §8). Written BEFORE xsf.py. Synthetic panels.

Interface the tests fix:
  xsf.excluded(sym) -> bool                         stablecoins, gold, index perps, non-ASCII
  xsf.cut(t, *arrays, hi_ms) -> (t, *arrays)         rows with t < hi_ms only
  xsf.bar_book_day(t_open, d0) / xsf.event_day(t, d0) -> day index (numpy-friendly)
  xsf.Daily(days, syms, C, H, Lo, qvol, Rsum, Psum, first, last)       C/H/Lo/Rsum/Psum per book day, qvol per calendar day
  xsf.universe(daily, r, N) -> sorted cols (age >= 60, turnover over [r-30, r), exactly N or [])
  xsf.signal(daily, r, cols, L) -> np.array, mean daily funding over days [r-L, r)
  xsf.legs(daily, cols, sig, n, invert=False) -> (long cols, short cols)
  xsf.stop_exit(side, entry, o, h, l) -> None | (price, "stop" | "liq")
  xsf.run(daily, N, L, H, costs, start, end, seed=None, invert=False, keep=None, refine=None) -> dict
  xsf.summary(res, daily, k=8) -> dict ; xsf.verdict(summaries, rand_p95, pbo, pbo_applicable) -> dict
"""
import unittest

import numpy as np

DAY = 86_400_000
BAR = 900_000


def daily(D=200, S=40, seed=3, first=None, last=None, rsum=None, vol=0.02, drift=None):
    import xsf
    rnd = np.random.default_rng(seed)
    r = rnd.normal(0, vol, size=(D, S))
    if drift is not None:
        r = r + drift
    C = 100 * np.exp(np.cumsum(r, axis=0))
    H, Lo = C * 1.001, C * 0.999
    qvol = np.tile(np.linspace(2e6, 1e6, S), (D, 1))
    R = np.zeros((D, S)) if rsum is None else rsum
    P = R * C
    f = np.full(S, -10 ** 6) if first is None else np.asarray(first)
    l = np.full(S, 10 ** 6) if last is None else np.asarray(last)
    return xsf.Daily(list(range(19000, 19000 + D)), [f"S{j:02d}USDT" for j in range(S)], C, H, Lo, qvol, R, P, f, l)


def zero_cost(col, i):
    return 0.0


class TestDataCut(unittest.TestCase):
    def test_excluded(self):
        import xsf
        for s in ("USDCUSDT", "FDUSDUSDT", "PAXGUSDT", "XAUTUSDT", "BTCDOMUSDT", "DEFIUSDT", "币安人生USDT"):
            self.assertTrue(xsf.excluded(s), s)
        for s in ("BTCUSDT", "ETHUSDT", "1000PEPEUSDT", "FRAXUSDT"):
            self.assertFalse(xsf.excluded(s), s)

    def test_cut_drops_test_window(self):
        import xsf
        hi = 20454 * DAY                                       # 2026-01-01
        t = np.array([hi - 2 * BAR, hi - BAR, hi, hi + BAR], dtype=np.int64)
        c = np.array([1.0, 2.0, 3.0, 4.0])
        tt, cc = xsf.cut(t, c, hi_ms=hi)
        self.assertEqual(list(cc), [1.0, 2.0])
        self.assertTrue((tt < hi).all())

    def test_book_day_and_event_day(self):
        import xsf
        d0 = 100
        self.assertEqual(int(xsf.bar_book_day(np.int64(101 * DAY), d0)), 0)          # bar0 of day 101 -> book day 100
        self.assertEqual(int(xsf.bar_book_day(np.int64(101 * DAY + BAR), d0)), 1)    # bar1 of day 101
        self.assertEqual(int(xsf.event_day(np.int64(101 * DAY), d0)), 0)             # 00:00 event -> previous day
        self.assertEqual(int(xsf.event_day(np.int64(101 * DAY + 8 * 3600_000), d0)), 1)


class TestLife(unittest.TestCase):
    def test_life_by_volume(self):
        import xsf
        d0, hi = 100, 110 * DAY
        t = np.arange(101 * DAY, hi, BAR, dtype=np.int64)
        v = np.ones(len(t))
        v[:10] = 0.0                                             # flat padding before the first trade
        v[t >= 105 * DAY] = 0.0                                  # delisted on day 104: zero-volume padding after
        first, last = xsf.life(t, v, d0, hi)
        self.assertEqual(first, 1)                               # calendar day 101 - d0
        self.assertEqual(last, int(xsf.bar_book_day(t[np.flatnonzero(v)[-1]], d0)))
        v2 = np.ones(len(t))
        self.assertEqual(xsf.life(t, v2, d0, hi)[1], 10 ** 6)     # trades in the last day -> alive
        self.assertIsNone(xsf.life(t, np.zeros(len(t)), d0, hi))
        old = np.arange(100 * DAY, hi, BAR, dtype=np.int64)
        self.assertEqual(xsf.life(old, np.ones(len(old)), d0, hi)[0], -10 ** 6)   # from the store's first day: old


class TestUniverseSignalLegs(unittest.TestCase):
    def test_universe_age_size_turnover(self):
        import xsf
        S = 40
        first = np.full(S, -10 ** 6)
        first[0] = 50                                           # age 50 at r = 100 -> excluded
        d = daily(S=S, first=first)
        d.qvol[100:, 39] = 1e12                                 # turnover on/after r must not count
        u = xsf.universe(d, 100, 30)
        self.assertEqual(len(u), 30)
        self.assertNotIn(0, u)
        self.assertNotIn(39, u)
        self.assertEqual(u, list(range(1, 31)))
        self.assertEqual(xsf.universe(d, 100, 50), [])          # fewer than N eligible -> nothing

    def test_universe_needs_live_perp(self):
        import xsf
        last = np.full(40, 10 ** 6)
        last[1] = 99                                            # data ends before r
        d = daily(last=last)
        self.assertNotIn(1, xsf.universe(d, 100, 30))

    def test_signal_window_and_scale(self):
        import xsf
        d = daily()
        d.Rsum[97:100, 5] = 0.0003                               # 3 days x 0.0003 -> mean daily 0.0003 over L=3
        d.Rsum[100, 5] = 1.0                                     # day r: not yet known
        s = xsf.signal(d, 100, [5, 6], 3)
        self.assertAlmostEqual(s[0], 0.0003)
        self.assertAlmostEqual(s[1], 0.0)
        s7 = xsf.signal(d, 100, [5], 7)
        self.assertAlmostEqual(s7[0], 0.0009 / 7)

    def test_legs_terciles_and_invert(self):
        import xsf
        d = daily()
        cols = list(range(30))
        sig = np.array([float(c) for c in cols])
        lo, hi = xsf.legs(d, cols, sig, 10)
        self.assertEqual(sorted(lo), list(range(10)))           # lowest funding -> long
        self.assertEqual(sorted(hi), list(range(20, 30)))       # highest -> short
        lo2, hi2 = xsf.legs(d, cols, sig, 10, invert=True)
        self.assertEqual(sorted(lo2), list(range(20, 30)))
        sig0 = np.zeros(30)
        lo3, hi3 = xsf.legs(d, cols, sig0, 10)                   # ties by symbol name
        self.assertEqual(sorted(lo3), list(range(10)))
        self.assertEqual(sorted(hi3), list(range(20, 30)))


class TestStops(unittest.TestCase):
    def test_short_stop_gap_and_liq(self):
        import xsf
        o = np.array([100.0, 120.0]); h = np.array([110.0, 151.0]); l = np.array([99.0, 119.0])
        self.assertEqual(xsf.stop_exit("short", 100.0, o, h, l), (150.0, "stop"))
        o2 = np.array([100.0, 160.0]); h2 = np.array([110.0, 170.0])
        self.assertEqual(xsf.stop_exit("short", 100.0, o2, h2, l), (160.0, "stop"))       # gap: open beyond level
        o3 = np.array([100.0, 250.0]); h3 = np.array([110.0, 260.0])
        self.assertEqual(xsf.stop_exit("short", 100.0, o3, h3, l)[1], "liq")
        self.assertIsNone(xsf.stop_exit("short", 100.0, o, np.array([110.0, 140.0]), l))

    def test_long_stop(self):
        import xsf
        o = np.array([100.0, 60.0]); h = np.array([101.0, 61.0]); l = np.array([90.0, 49.0])
        self.assertEqual(xsf.stop_exit("long", 100.0, o, h, l), (50.0, "stop"))
        o2 = np.array([100.0, 40.0]); l2 = np.array([90.0, 30.0])
        self.assertEqual(xsf.stop_exit("long", 100.0, o2, h, l2), (40.0, "stop"))


class TestBook(unittest.TestCase):
    def test_funding_sign(self):
        import xsf
        S = 30
        R = np.zeros((200, S))
        R[:, :10] = -0.001                                       # low funding -> long leg pays (rate < 0 -> long receives)
        R[:, 20:] = 0.001                                        # high funding -> short leg receives
        d = daily(S=S, rsum=R, vol=0.0)
        res = xsf.run(d, 30, 3, 7, zero_cost, 100, 114)
        self.assertGreater(res["fund"], 0)                       # both legs receive
        self.assertAlmostEqual(res["price"], 0.0, places=12)
        inv = xsf.run(d, 30, 3, 7, zero_cost, 100, 114, invert=True)
        self.assertLess(inv["fund"], 0)

    def test_costs_only_on_change(self):
        import xsf
        S = 30
        R = np.tile(np.arange(S, dtype=float) * 1e-5, (200, 1))
        d = daily(S=S, rsum=R, vol=0.0)
        res = xsf.run(d, 30, 3, 7, lambda c, i: 0.001, 100, 114)
        # flat prices, same legs: entry once (notional 1.0 x 0.001); rebalance at 107 trades only the funding drift
        self.assertAlmostEqual(res["cost"], 0.001, delta=2e-5)

    def test_conservation_and_series(self):
        import xsf
        d = daily(S=60, seed=9)
        d.Rsum[:] = np.random.default_rng(1).normal(0, 3e-4, d.Rsum.shape)
        d.Psum[:] = d.Rsum * d.C
        res = xsf.run(d, 50, 7, 3, lambda c, i: 0.0007, 100, 190)
        self.assertTrue(res["conservation_ok"])
        self.assertEqual(len(res["series"]), 90)
        eq = np.prod([1 + v / 100 for _, v in res["series"]])
        self.assertAlmostEqual(eq, 1 + res["price"] + res["fund"] - res["cost"], places=9)

    def test_short_stop_in_book(self):
        import xsf
        S = 30
        R = np.tile(np.arange(S, dtype=float) * 1e-5, (200, 1))
        d = daily(S=S, rsum=R, vol=0.0)
        d.H[103, 29] = d.C[99, 29] * 1.6                         # short leg name spikes on book day 103
        res = xsf.run(d, 30, 3, 7, zero_cost, 100, 107)
        self.assertEqual(res["stops"], 1)
        notional = 0.5 / 10
        self.assertAlmostEqual(res["price"], -0.5 * notional, places=9)   # stop at +50% without refine

    def test_liquidation_loses_margin(self):
        import xsf
        S = 30
        R = np.tile(np.arange(S, dtype=float) * 1e-5, (200, 1))
        d = daily(S=S, rsum=R, vol=0.0)
        d.H[103, 29] = d.C[99, 29] * 3.0

        def refine(col, bd):
            e = d.C[99, col]
            return np.array([e, e * 2.5]), np.array([e, e * 3.0]), np.array([e, e * 2.4])
        res = xsf.run(d, 30, 3, 7, zero_cost, 100, 107, refine=refine)
        self.assertEqual(res["liqs"], 1)
        self.assertAlmostEqual(res["price"], -0.5 / 10, places=9)

    def test_delisting_closes(self):
        import xsf
        S = 30
        R = np.tile(np.arange(S, dtype=float) * 1e-5, (200, 1))
        last = np.full(S, 10 ** 6)
        last[29] = 103
        d = daily(S=S, rsum=R, vol=0.0, last=last)
        res = xsf.run(d, 30, 3, 7, lambda c, i: 0.001, 100, 107)
        self.assertEqual(res["delists"], 1)
        self.assertAlmostEqual(res["cost"], 0.001 + 0.05 * 0.001, delta=1e-6)

    def test_random_control_reproducible_and_matched(self):
        import xsf
        d = daily(S=60, seed=4)
        d.Rsum[:] = np.random.default_rng(2).normal(0, 3e-4, d.Rsum.shape)
        d.Psum[:] = d.Rsum * d.C
        sig = xsf.run(d, 50, 3, 7, zero_cost, 100, 190)
        a = xsf.run(d, 50, 3, 7, zero_cost, 100, 190, seed=5, keep=sig["keeps"])
        b = xsf.run(d, 50, 3, 7, zero_cost, 100, 190, seed=5, keep=sig["keeps"])
        self.assertEqual(a["series"], b["series"])
        for r, (kl, ks) in sig["keeps"].items():
            if r in a["keeps"]:
                self.assertEqual(a["keeps"][r], (kl, ks))
        for lo, hi in a["legs"].values():
            self.assertFalse(set(lo) & set(hi))
            self.assertEqual(len(lo), 16)


class TestSummaryVerdict(unittest.TestCase):
    def test_summary_and_verdict(self):
        import xsf
        rnd = np.random.default_rng(0)
        days = list(range(19417, 19417 + 1037))                  # 2023-03-01 ..
        s = [(i, float(v)) for i, v in enumerate(rnd.normal(0.05, 1.0, 1037))]
        d = daily(D=1037)
        d.days = days
        sm = xsf.summary({"series": s, "price": 0.1, "fund": 0.2, "cost": 0.05, "equity_min": 0.9,
                          "stops": 0, "liqs": 0, "halted": None}, d)
        self.assertEqual(sorted(sm["r_by_year"]), ["2023", "2024", "2025"])
        self.assertIn("lo", sm["ci20"])
        self.assertAlmostEqual(sm["ci20"]["ci_level"], 1 - 0.05 / 8, places=6)
        self.assertEqual(sm["ci60"]["block"], 60)
        ok = {"mean": 1.0, "ci20": {"lo": 0.1}, "ci60": {"lo": 0.1}, "r_by_year": {"2023": 1, "2024": 1, "2025": -1},
              "max_dd_pct": -10.0, "halted": None}
        v = xsf.verdict({"A": ok}, {"A": 0.5}, 0.3, True)
        self.assertTrue(v["pass"])
        self.assertFalse(xsf.verdict({"A": ok}, {"A": 1.5}, 0.3, True)["pass"])
        self.assertFalse(xsf.verdict({"A": ok}, {"A": 0.5}, 0.6, True)["pass"])
        self.assertTrue(xsf.verdict({"A": ok}, {"A": 0.5}, 0.6, False)["pass"])          # PBO not applicable
        bad = dict(ok, max_dd_pct=-30.0)
        self.assertFalse(xsf.verdict({"A": bad}, {"A": 0.5}, 0.3, True)["pass"])
        bad2 = dict(ok, ci60={"lo": -0.01})
        self.assertFalse(xsf.verdict({"A": bad2}, {"A": 0.5}, 0.3, True)["pass"])


if __name__ == "__main__":
    unittest.main()
