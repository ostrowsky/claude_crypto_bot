"""Tests for _research_tf_long.py (ta-long-timeframes-1211-spec.md §3)."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _research_tf_long as T  # noqa: E402


def epoch_day(y, m, d):
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp() // 86400)


class TestDaily(unittest.TestCase):
    def test_last_close_and_min_bars(self):
        d0 = epoch_day(2024, 1, 1) * T.DAY_MS
        t = d0 + np.arange(96) * 15 * 60 * 1000
        c = np.arange(1, 97, dtype=float)
        # second day with only 50 bars -> dropped
        t2 = d0 + T.DAY_MS + np.arange(50) * 15 * 60 * 1000
        x = T.daily_from_15m(np.r_[t, t2], np.r_[c, np.ones(50)], np.ones(146))
        self.assertEqual(len(x["d"]), 1)
        self.assertEqual(x["c"][0], 96.0)

    def test_window_end_excludes_2026(self):
        d0 = epoch_day(2026, 1, 1) * T.DAY_MS
        t = d0 + np.arange(96) * 15 * 60 * 1000
        x = T.daily_from_15m(t, np.ones(96), np.ones(96))
        self.assertEqual(len(x["d"]), 0)


class TestPeriods(unittest.TestCase):
    def test_week_starts_monday_and_needs_7_days(self):
        mon = epoch_day(2024, 1, 1)                                 # 2024-01-01 is a Monday
        d = np.arange(mon, mon + 21)
        c = np.arange(1, 22, dtype=float)
        r, g = T.period_returns(d, c, "1w")
        self.assertEqual(len(r), 2)
        self.assertAlmostEqual(r[0], 14 / 7 - 1)
        # drop one day of the middle week -> both returns touching it disappear
        r2, _ = T.period_returns(np.delete(d, 10), np.delete(c, 10), "1w")
        self.assertEqual(len(r2), 0)

    def test_month_needs_full_calendar_month(self):
        d = np.arange(epoch_day(2024, 1, 1), epoch_day(2024, 4, 1))
        c = np.arange(1, len(d) + 1, dtype=float)
        r, _ = T.period_returns(d, c, "1M")
        self.assertEqual(len(r), 2)                                 # Jan->Feb, Feb->Mar (Feb 2024 has 29 days)
        self.assertAlmostEqual(r[0], 60 / 31 - 1)

    def test_daily_gap_breaks_pair(self):
        d = np.array([0, 1, 3, 4]); c = np.array([1.0, 2.0, 4.0, 8.0])
        r, g = T.period_returns(d, c, "1d")
        self.assertEqual(list(r), [1.0, 1.0])


class TestCostsAndPower(unittest.TestCase):
    def test_round_trip_and_breakeven(self):
        self.assertAlmostEqual(T.round_trip_pct("BTC/ETH"), 0.2002)
        self.assertAlmostEqual(T.round_trip_pct("rank 101+"), 2 * (0.10 + 0.114))
        self.assertAlmostEqual(T.breakeven_hit_rate(T.cost_share(0.2, 2.0)), 0.55)

    def test_lag1_ac_only_adjacent(self):
        g = np.arange(40)
        r = np.where(g % 2 == 0, 1.0, -1.0)
        ac, n = T.lag1_ac(r, g)
        self.assertAlmostEqual(ac, -1.0)
        self.assertEqual(n, 39)
        self.assertIsNone(T.lag1_ac(r[:5], g[:5])[0])

    def test_mde_and_years_consistent(self):
        # years_needed at delta = MDE equals the sample length in years
        sd, n = 3.5, 2940
        mde = T.mde_pct_per_day(sd, n, "1d")
        self.assertAlmostEqual(T.years_needed(sd, mde, "1d"), n / 365, places=6)
        mde_w = T.mde_pct_per_day(9.0, 387, "1w")
        self.assertAlmostEqual(T.years_needed(9.0, mde_w, "1w"), 387 * 7 / 365, places=6)

    def test_bucket(self):
        self.assertEqual(T.liquidity_bucket("ETHUSDT", 2), "BTC/ETH")
        self.assertEqual(T.liquidity_bucket("XUSDT", 20), "rank 3-20")
        self.assertEqual(T.liquidity_bucket("XUSDT", 21), "rank 21-100")
        self.assertEqual(T.liquidity_bucket("XUSDT", 101), "rank 101+")


if __name__ == "__main__":
    unittest.main()
