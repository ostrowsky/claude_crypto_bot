"""news-warning-1225-spec.md section 5, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import news_warning as W          # noqa: E402
import outside as O               # noqa: E402


def table(days=20, coins=1):
    n = days * 6
    o = np.full((n, coins), 100.)
    return {"o": o, "net_B": np.zeros((n, coins)), "x_B": np.full((n, coins), n - 1), "HIGH5": np.zeros((n, coins), bool), "month": np.arange(n) // 180, "year": 2018 + np.arange(n) // 2190}


class TestLeave(unittest.TestCase):
    def one(self, burst, price=120., net=5., profit=None, x=60):
        D = table()
        D["HIGH5"][8] = True
        D["x_B"][8], D["net_B"][8] = x, net
        D["o"][9:] = 100.
        D["o"][30:] = price
        z = np.zeros((20, 1))
        for b in burst:
            z[b] = 2.
        return W.leave(D, z, 1.5, profit)

    def test_difference_and_fill_at_the_next_open(self):
        r = self.one([4])                                   # day 4 closes with bar 29, filled at bar 30
        self.assertEqual(r["k"].tolist(), [29])
        self.assertAlmostEqual(r["diff"][0], (120 / 100 * W.KEEP - 1) * 100 - 5)

    def test_not_before_entry_nor_after_exit(self):
        self.assertEqual(len(self.one([0])["k"]), 0)
        self.assertEqual(len(self.one([9])["k"]), 0)        # bar 59: exit B is filled at bar 60 anyway
        self.assertEqual(self.one([8])["k"].tolist(), [53])

    def test_first_burst_only_and_not_a_lasting_one(self):
        self.assertEqual(self.one([5, 7])["k"].tolist(), [35])
        self.assertEqual(self.one([0, 1, 2])["k"].tolist(), [])   # already on at the entry (day 1 holds bar 8)

    def test_profit_condition(self):
        self.assertEqual(len(self.one([3], profit=5)["k"]), 0)
        self.assertEqual(self.one([3, 6], profit=5)["k"].tolist(), [41])

    def test_one_position_per_coin(self):
        D = table()
        D["HIGH5"][[8, 20, 70]] = True
        D["x_B"][:] = 50
        D["x_B"][70] = 90
        self.assertEqual(W.trades(D)[0].tolist(), [8, 70])


class TestSkip(unittest.TestCase):
    def test_uses_the_last_midnight(self):
        z = np.arange(5.)[:, None]
        self.assertEqual(W.known(z, np.array([5, 6, 11, 4]), np.zeros(4, int)).tolist()[:3], [0., 0., 1.])
        self.assertTrue(np.isnan(W.known(z, np.array([4]), np.array([0]))[0]))

    def test_statistic(self):
        d, on, mo = np.array([3., 1., -2., -4.]), np.array([False, False, True, True]), np.array([0, 1, 0, 1])
        self.assertAlmostEqual(W.gap(d, on, mo)["value"], 5.)


class TestJudge(unittest.TestCase):
    def world(self, planted):
        g = np.random.default_rng(3)
        D = table(1500, 12)
        n = len(D["o"])
        lg = np.cumsum(g.normal(0, .01, (n, 12)), 0)
        z = np.where(g.random((1500, 12)) < .05, 2., 0.)
        if planted:
            for d, c in np.argwhere(z > 0):
                lg[d * 6 + 6:, c] -= .05
        D["o"] = 100 * np.exp(lg)
        D["HIGH5"] = g.random((n, 12)) < .02
        D["x_B"] = np.minimum(np.arange(n)[:, None] + 60 + np.zeros((1, 12), int), n - 1)
        j = np.minimum(np.arange(n) + 1, n - 1)
        D["net_B"] = 100 * (np.take_along_axis(D["o"], D["x_B"], 0) / D["o"][j] * W.KEEP - 1)
        return D, z

    def test_planted_passes_noise_does_not(self):
        for planted in (True, False):
            D, z = self.world(planted)
            r = W.judge(D, z, "LEAVE", 1.5, None)
            bad = [W.judge(D, O.false_history(z, w), "LEAVE", 1.5, None) for w in range(1, 6)]
            self.assertEqual(W.passes(r, bad, 100, .6), planted, (r, bad))

    def test_names_and_guard(self):
        self.assertEqual(len(W.names()), 12)
        self.assertIsNotNone(W.guard({"finalists": ["x"]}, True))
        self.assertIsNotNone(W.guard({"finalists": []}, False))


if __name__ == "__main__":
    unittest.main()
