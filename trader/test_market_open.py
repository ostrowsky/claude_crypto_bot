"""market-open-1226-spec.md section 4, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import market_open as M           # noqa: E402
import p6_core as P               # noqa: E402
from test_trend_picker import bars, noisy  # noqa: E402

DAY = 86_400_000


class TestState(unittest.TestCase):
    def test_state_of_a_day_uses_earlier_bars_only(self):
        A = [bars(noisy(1200, seed=k)) for k in range(4)]
        cut = 1000 // 6 * 6
        B = [{k: v.copy() for k, v in b.items()} for b in A]
        for b in B:
            for k in "ohlc":
                b[k][cut:] *= 1.5
        x, y = (M.state([M.own(P.prepare(b)) for b in z], btc=0) for z in (A, B))
        d = cut // 6
        self.assertTrue(np.isfinite(x[d]).all())
        np.testing.assert_array_equal(x[:d + 1], y[:d + 1])
        self.assertFalse(np.allclose(x[d + 1], y[d + 1]))


class TestEntries(unittest.TestCase):
    def test_every_eleventh_bar_for_any_pair_name(self):
        t = np.arange(500, dtype=np.int64) * P.BAR_MS
        for sym in ("BTCUSDT", "ETHUSDT", "ADAUSDT", "XRPUSDT"):       # the first run died here: the hash does not fit into int64
            e = M.ordinary(sym, t, np.ones(500))
            self.assertTrue((np.diff(e) == 11).all())
            self.assertGreaterEqual(e[0], 1)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.day = np.arange(M.ms("2018-01-01") // DAY, M.ms("2020-01-01") // DAY)
        self.rng = np.random.default_rng(4)
        self.X = self.rng.normal(size=(len(self.day), 4))

    def test_training_days_end_before_the_year(self):
        self.assertLess(self.day[M.train_days(self.day, 2019)].max() * DAY, M.ms("2019-01-01") - 119 * DAY)

    def test_planted_link_is_found(self):
        y = self.X[:, 1] + self.rng.normal(size=len(self.X))
        o = M.opened(self.day, self.X, y, 2019)
        k = self.day >= M.ms("2019-01-01") // DAY
        self.assertEqual(len(o), k.sum())
        self.assertGreater(y[k][o].mean() - y[k][~o].mean(), 1.)

    def test_later_results_do_not_matter(self):
        y = self.X[:, 1].copy()
        z = y.copy()
        z[self.day >= M.ms("2018-10-01") // DAY] = 99
        self.assertTrue((M.opened(self.day, self.X, y, 2019) == M.opened(self.day, self.X, z, 2019)).all())


class TestJudgement(unittest.TestCase):
    def test_shifts(self):
        o = np.zeros(200, bool)
        o[:50] = True
        y = o.astype(float)
        s = M.shifts(o, y)
        self.assertEqual(len(s), 200 - 2 * 30 + 1)
        self.assertLess(max(s), 1.)
        self.assertEqual(M.diff(o, y), 1.)

    def test_verdict_needs_all_three(self):
        ok = dict(p=.9, net_open=1., rank_shuffled=.8, rank_shifts=.8)
        self.assertTrue(M.passes(ok))
        for k, v in (("p", .7), ("net_open", -.1), ("rank_shuffled", .75), ("rank_shifts", .79)):
            self.assertFalse(M.passes({**ok, k: v}))


if __name__ == "__main__":
    unittest.main()
