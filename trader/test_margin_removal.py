"""Tests of docs/specs/features/margin-removal-0102-spec.md."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import margin_removal as M   # noqa: E402

T, P = M.T, M.P


def market(n=400, k=30):
    px = np.full((n, k), 10.)
    last = np.full((n, k), n)
    q = np.tile(np.arange(1., k + 1), (n, 1)) * 100
    return {"px": px, "last": last, "live": np.ones((n, k), bool), "q": q}


class Table(unittest.TestCase):
    def test_every_coin_once_and_the_collapsed_ones_are_left_out(self):
        e = M.table()
        c = [v["coin"] for v in e]
        self.assertEqual((len(c), len(set(c))), (53, 53))
        self.assertEqual(sum(v["kind"] == "CROSS" for v in e), 28)
        self.assertFalse(set(c) & {"LUNA", "ANC", "MIR", "FTT", "SRM", "RAY"})
        self.assertTrue(all("2021" <= v["release"] < "2024" for v in e))


class Trade(unittest.TestCase):
    def test_bought_after_the_release(self):
        for r, want in (("2022-12-15 06:20", "2022-12-15 08:00"), ("2022-12-22 11:54", "2022-12-22 12:00"), ("2022-12-22 11:59", "2022-12-22 16:00")):
            t = T.ms(T.START) + M.bar(r) * P.BAR_MS
            self.assertEqual(str(np.datetime64(t, "ms"))[:16].replace("T", " "), want)

    def test_neighbours_by_past_turnover_without_event_coins(self):
        D = market()
        D["q"][250:] = 7.                                               # the future must not matter
        g = M.neighbours(D, 250, 10, {11, 9})
        self.assertEqual(len(g), M.NEAR)
        self.assertFalse({9, 10, 11} & set(g.tolist()))
        self.assertIn(12, g)

    def test_excess_and_a_pair_that_stops(self):
        D = market()
        D["px"][242:, 5] = 11.
        t = M.trade(D, 200, 5, {5})
        self.assertAlmostEqual(t["net"], 100 * (1.1 * P.KEEP - 1))
        self.assertAlmostEqual(t["excess"], 10 * P.KEEP)
        D["last"][:, 5] = 230                                           # stops before the rise
        self.assertAlmostEqual(M.trade(D, 200, 5, {5})["excess"], 0)

    def test_no_trade_without_a_price(self):
        D = market()
        D["live"][200, 5] = False
        self.assertIsNone(M.trade(D, 200, 5, {5}))


class Judge(unittest.TestCase):
    def t(self, mean, sd=1.):
        x = np.random.default_rng(1).normal(mean, sd, 27)
        return [{"excess": float(v), "net": float(v), "notice": i // 3} for i, v in enumerate(x)]

    def test_all_conditions(self):
        ok = lambda t, a=0., b=0.: M.judge(t, [a] * 100, [b] * 50)["verdict"]      # noqa: E731
        json.dumps(M.judge(self.t(3), [0.] * 100, [0.] * 50))
        self.assertEqual(ok(self.t(3)), "PASSED")
        self.assertEqual(ok(self.t(-3), -9., -9.), "NOT_PASSED")
        self.assertEqual(ok(self.t(3), 9.), "NOT_PASSED")
        self.assertEqual(ok(self.t(3), 0., 9.), "NOT_PASSED")
        one = self.t(-.1, .01)
        one[0]["excess"] = one[0]["net"] = 90.
        self.assertEqual(ok(one, -9., -9.), "NOT_PASSED")
        half = [{**v, "excess": 9. if v["notice"] < 4 else -1.} for v in self.t(1)]
        self.assertEqual(ok(half, -9., -9.), "NOT_PASSED")

    def test_notices_are_drawn_whole(self):
        a = M.judge([{"excess": v, "net": v, "notice": n} for n, v in enumerate([5., -5., 5., -5.]) for _ in range(50)], [0.] * 100, [0.] * 50)
        self.assertGreater(a["80"][1] - a["80"][0], 4)


if __name__ == "__main__":
    unittest.main()
