"""5m scanning, stage 1 detection (scan-5m-detection-1119-spec.md), written from the spec first."""
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import _backtest_scan_5m as X

ROOT = Path(__file__).resolve().parent.parent
D = datetime(2026, 10, 15, tzinfo=timezone.utc)
M5 = timedelta(minutes=5)


def bars(n, start=D, base=1.0, step=0.0):
    out = []
    for k in range(n):
        p = base + step * k
        out.append((start + k * M5, p, p + 0.01, p - 0.01, p, 1.0))
    return out


class TestAggregate(unittest.TestCase):
    def test_standard_grid(self):
        b = bars(6)                                   # 00:00 .. 00:25
        agg = X.aggregate(b, 0)
        self.assertEqual([a[0] for a in agg], [D, D + 3 * M5])
        self.assertEqual(agg[0][5], 3.0)              # volume summed
        self.assertAlmostEqual(agg[0][2], 1.01)       # high = max

    def test_phase_offset(self):
        agg = X.aggregate(bars(9), 5)                 # groups start at :05, :20
        self.assertEqual([a[0] for a in agg], [D + M5, D + 4 * M5])

    def test_gap_drops_the_group(self):
        b = bars(6)
        del b[1]
        self.assertEqual([a[0] for a in X.aggregate(b, 0)], [D + 3 * M5])


class TestCrossing(unittest.TestCase):
    def test_first_bar_reaching_plus_2_5(self):
        b = bars(10)
        b[4] = (b[4][0], 1.0, 1.026, 0.99, 1.02, 1.0)
        self.assertEqual(X.crossing_time(b), D + 4 * M5)

    def test_none_without_crossing_or_open(self):
        self.assertIsNone(X.crossing_time(bars(10)))
        self.assertIsNone(X.crossing_time(bars(10, start=D + M5)))   # no 00:00 bar


class TestEarly(unittest.TestCase):
    def test_window_inclusive(self):
        cross = D + timedelta(hours=10)
        self.assertEqual(X.first_early([D - M5, D + timedelta(hours=3), cross], D, cross), D + timedelta(hours=3))
        self.assertEqual(X.first_early([cross], D, cross), cross)
        self.assertIsNone(X.first_early([cross + M5], D, cross))


class TestDailyRange(unittest.TestCase):
    def test_288_bar_window(self):
        low = np.ones(300)
        low[5] = 0.5
        close = np.ones(300)
        dr = X.daily_range(low, close, 288)
        self.assertTrue(np.isnan(dr[286]))
        self.assertAlmostEqual(dr[287], 100.0)         # min low 0.5 is inside the window
        self.assertAlmostEqual(dr[293], 0.0)           # out of the window again


class TestVerdict(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(X.verdict(2.5, 0.5, 1.2, 1.0), "advance to stage 2")
        self.assertEqual(X.verdict(2.5, 0.5, 1.6, 1.0), "inconclusive")
        self.assertEqual(X.verdict(1.5, 0.5, 1.2, 1.0), "inconclusive")
        self.assertEqual(X.verdict(0.0, -1.0, 1.0, 1.0), "refuted")
        self.assertEqual(X.verdict(5.0, 2.0, 1.0, 0.7), "refuted")

    def test_pre_registration(self):
        self.assertEqual((X.ARMS, X.CROSS, X.CI, X.DR5), (("BASE15", "SHIFT15", "NATIVE5"), 0.025, 0.975, 288))

    def test_documented(self):
        self.assertIn("scan-5m-detection-1119",
                      (ROOT / "docs/specs/features/scan-5m-detection-1119-spec.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
