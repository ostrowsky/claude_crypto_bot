"""alert-cascade-1226-spec.md section 4, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import alert_cascade as C         # noqa: E402
import p6_core as P               # noqa: E402
from test_trend_picker import bars, noisy  # noqa: E402

DAY = 86_400_000


class TestDetector(unittest.TestCase):
    def setUp(self):
        self.b = [bars(noisy(2400, seed=k, step=.015)) for k in range(6)]

    def test_past_signals_do_not_depend_on_later_bars(self):
        for b in self.b:
            cut = 1800
            z = {k: v.copy() for k, v in b.items()}
            for k in "ohlc":
                z[k][cut:] *= np.linspace(1, 3, len(b["c"]) - cut)
            x, y = C.detect(P.prepare(b)), C.detect(P.prepare(z))
            for src in ("A", "D"):
                self.assertEqual([e for e in x[src] if e < cut], [e for e in y[src] if e < cut])

    def test_sources(self):
        n = {"A": 0, "D": 0}
        for b in self.b:
            s = P.prepare(b)
            x = C.detect(s)
            self.assertEqual(x["P6"], [int(e) for e in P.entries(s)["signal"] if e < len(s["c"])])
            self.assertFalse(set(x["A"]) & set(x["P6"]))
            self.assertTrue(all(b - a > C.D_GAP for a, b in zip(x["D"], x["D"][1:])))
            for k in n:
                n[k] += len(x[k])
        self.assertGreater(min(n.values()), 0)


class TestSelection(unittest.TestCase):
    def test_training_rows_end_before_the_year(self):
        t = np.array([C.ms("2019-08-30"), C.ms("2019-09-10"), C.ms("2020-01-05")])
        self.assertEqual(C.train_mask(t, 2020).tolist(), [True, False, False])

    def test_threshold_uses_earlier_days_only(self):
        rng = np.random.default_rng(0)
        t = np.sort(rng.integers(0, 300, 4000)) * DAY
        p = rng.random(4000)
        q = p.copy()
        q[t >= 200 * DAY] += 5
        a, b = C.keep(t, p, share=.5), C.keep(t, q, share=.5)
        self.assertTrue((a[t < 200 * DAY] == b[t < 200 * DAY]).all())
        late = t >= 100 * DAY
        self.assertAlmostEqual(a[late].mean(), .5, delta=.05)

    def test_cap(self):
        t = np.repeat(np.arange(200), 10) * DAY
        p = np.random.default_rng(1).random(2000)
        k = C.keep(t, p, per_day=1.5)
        self.assertLessEqual(np.bincount(t[k] // DAY).max(), 2)
        self.assertGreater(k.sum(), 150)


class TestCounting(unittest.TestCase):
    def test_random_thinning_and_unique_uptrends(self):
        trend = np.array([1, 1, 2, -1, 3])
        hit = np.array([True, True, True, False, False])
        self.assertEqual(C.caught(trend, hit), 2)
        self.assertAlmostEqual(C.thinned(trend, hit, np.full(5, .5)), .75 + .5)
        self.assertAlmostEqual(C.thinned(trend, hit, np.array([1., .5, 0, 0, 0])), 1.)

    def test_ordinary_bars_keep_away_from_signals(self):
        self.assertEqual(C.ordinary_bars(50, [20, 40], every=11, gap=6).tolist(), [11, 33])

    def test_verdict(self):
        self.assertTrue(C.beats(1., [.5, .6, .7, 1.2, .1]))
        self.assertFalse(C.beats(1., [.5, 1.6, .7, 1.2, .1]))


if __name__ == "__main__":
    unittest.main()
