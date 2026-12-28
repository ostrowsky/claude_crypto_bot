"""Tests of docs/specs/features/exit-choice-1228-spec.md."""
import unittest

import numpy as np

import exit_choice as C


class Choice(unittest.TestCase):
    def test_state_uses_closed_bars_only(self):
        c = np.array([100., 100, 102, 99, 104, 200])
        s = {"o": np.r_[100., c[:-1]], "c": c, "sd": np.full(6, .02)}
        a = C.state(s, 2, 2)                                # bought at the open of bar 2, check at the close of bar 3
        s["c"] = c.copy()
        s["c"][4:] = 1.
        self.assertEqual(a, C.state(s, 2, 2))
        self.assertAlmostEqual(a[0], np.log(.99) / .02)
        self.assertAlmostEqual(a[1], np.log(102 / 99) / .02)
        self.assertAlmostEqual(a[2], np.log(.99) / .02)

    def test_follow_in_order_of_time(self):
        # trade 0: LONG at the second check; trade 1: SELL at the first; trade 2: closed by B before any check; trade 3: nothing
        row = np.array([[0, 1, 2, 3], [4, 5, -1, -1], [-1] * 4, [6, 7, 8, 9]])
        sell = np.array([-1., 1, 9, 9, 3, 9, -1, -1, -1, 0])
        long = np.array([-1., 2, 9, 9, 1, 9, -1, -1, 0, -1])
        self.assertEqual(C.follow(row, sell, long).tolist(), [5, 1, 0, 0])   # 0 = B, 1..4 = SELL at the check, 5 = LONG

    def test_missing_forecast_keeps_b(self):
        self.assertEqual(C.follow(np.array([[0, -1, -1, -1]]), np.array([np.nan]), np.array([np.nan])).tolist(), [0])

    def test_limit(self):
        d = np.random.default_rng(1).normal(size=(4000, 2)) * 5
        z = C.limit(d[:, 0], d[:, 1])
        self.assertAlmostEqual(z["perfect"], np.maximum(d.max(1), 0).mean())
        self.assertLess(abs(z["0.0"]), .05)
        self.assertTrue(z["0.05"] < z["0.1"] < z["0.2"] < z["perfect"])

    def test_training_rows(self):
        t = np.arange(C.E.at("2020-01-01"), C.E.N, 6)
        k = C.train(t, 2022)
        self.assertLessEqual(t[k].max(), C.E.at("2022-01-01") - 120 * 6)
        self.assertGreater(k.sum(), 300)

    def test_every_condition(self):
        ok = {"p": .85, "years": {2021: 1., 2022: 1., 2023: -1.}, "gain": .3, "net": 1., "book": .2, "book_b": .1}
        fair = [0., .1, .2, .25, .9]
        self.assertTrue(C.passes(ok, fair))
        for k, v in {"p": .7, "years": {2021: 1., 2022: -1., 2023: -1.}, "gain": .15, "net": -1., "book": 0.}.items():
            self.assertFalse(C.passes({**ok, k: v}, fair), k)


if __name__ == "__main__":
    unittest.main()
