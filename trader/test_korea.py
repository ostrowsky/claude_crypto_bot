"""Tests of korea.py (korea-surge-0101-spec.md), written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import korea as M  # noqa: E402

H = M.HOUR


class Number(unittest.TestCase):
    def setUp(self):
        self.q = np.full((3000, 2), 10.)
        self.first = np.array([0, 1000])
        self.end = np.arange(800, 3000, 4)

    def at(self, h):
        return int(np.flatnonzero(self.end == h)[0])

    def test_surge(self):
        self.q[2000:2024, 0] = 50
        k, _ = M.surge(self.q, self.first, self.end)
        self.assertAlmostEqual(k[self.at(2024), 0], np.log(5))
        self.assertAlmostEqual(k[self.at(2000), 0], 0)

    def test_only_closed_candles(self):
        a, _ = M.surge(self.q, self.first, self.end)
        self.q[2000:] = 999
        b, _ = M.surge(self.q, self.first, self.end)
        i = self.at(2000) + 1
        np.testing.assert_array_equal(a[:i], b[:i])
        self.assertFalse(np.array_equal(a[i], b[i]))

    def test_young_and_silent_markets(self):
        self.q[2000:2024, 0] = 0
        k, old = M.surge(self.q, self.first, self.end)
        self.assertFalse(old[self.at(2436), 1])
        self.assertTrue(old[self.at(2440), 1])
        self.assertFalse(old[self.at(2024), 0])
        self.assertTrue(old[self.at(2028), 0])

    def test_first_bars_without_a_past(self):
        k, old = M.surge(self.q, self.first, np.array([4, 700, 1440]))
        self.assertEqual(old[:, 0].tolist(), [False, False, True])

    def test_premium_and_another_coin(self):
        p = M.premium(np.array([[102., 200.]]), np.array([100.]), np.array([[1., 1.]]), np.array([1.]))
        np.testing.assert_allclose(p, [[np.log(1.02), np.log(2)]])
        self.assertEqual(M.covered(np.array([[True, True]]), np.array([[True, True]]), p).tolist(), [[True, False]])
        self.assertFalse(M.covered(np.array([[True]]), np.array([[True]]), np.array([[np.nan]])).any())

    def test_last_price_of_a_day(self):
        c = np.full((100, 1), np.nan)
        c[10] = 7
        self.assertEqual(M.latest(c, np.array([10, 11, 34, 35]))[:, 0].tolist()[1:3], [7, 7])
        self.assertTrue(np.isnan(M.latest(c, np.array([10, 11, 34, 35]))[[0, 3], 0]).all())


class Rule(unittest.TestCase):
    def one(self, k, b, p, z, cov=True):
        f = lambda v: np.r_[np.zeros((20, 1)), [[v]]]  # noqa: E731
        r = M.rules(f(k), f(b), f(p), f(z), np.r_[np.ones((20, 1), bool), [[cov]]])
        return {n for n, m in r.items() if m[20, 0]}

    def test_every_condition(self):
        five, three = np.log(5) + .001, np.log(3) + .001
        self.assertEqual(self.one(five, five, 0, 3), {"SURGE"})
        self.assertEqual(self.one(five, five - np.log(2) - .001, 0, 3), {"SURGE", "LED"})
        self.assertEqual(self.one(five, five, .011, 3), {"SURGE", "PAID"})
        self.assertEqual(self.one(three, 0, .02, .9), {"EARLY"})
        self.assertEqual(self.one(three, 0, .02, 1.1), set())
        self.assertEqual(self.one(three, three - .3, 0, 0), set())
        self.assertEqual(self.one(five, 0, .02, 0, False), set())

    def test_unknown_numbers_give_nothing(self):
        self.assertEqual(self.one(9, np.nan, np.nan, np.nan), {"SURGE"})

    def test_first_in_18(self):
        k = np.zeros((60, 1))
        k[[20, 21, 30, 50]] = 3
        z = np.zeros((60, 1))
        self.assertEqual(np.flatnonzero(M.rules(k, z, z, z, np.ones((60, 1), bool))["SURGE"]).tolist(), [20, 50])


class Shift(unittest.TestCase):
    def test_together_and_kept(self):
        n = 6000
        k = np.random.default_rng(0).normal(size=(n, 2))
        k[:500, 0] = np.nan
        p = k * 2
        a, b = M.moved((k, p), 7)
        np.testing.assert_allclose(b, a * 2)
        self.assertTrue(np.isnan(a[:500, 0]).all())
        np.testing.assert_allclose(np.sort(a[500:, 0]), np.sort(k[500:, 0]))
        i = int(np.flatnonzero(a[500:, 0] == k[500, 0])[0])
        self.assertTrue(180 * 6 <= i <= 5500 - 180 * 6)


class First(unittest.TestCase):
    def test_event_first_in_72_hours(self):
        q = np.full((3000, 1), 1.)
        q[[2000, 2030, 2100]] = 1000
        self.assertEqual([h for h, _ in M.events(q, np.array([0]))], [2000])
        q[[2030, 2100]] = 1
        q[2900] = 1000
        self.assertEqual([h for h, _ in M.events(q, np.array([0]))], [2000, 2900])
        self.assertEqual(M.events(q, np.array([1000])), [(2900, 0)])

    def test_lead_is_found_where_it_is(self):
        rng = np.random.default_rng(1)
        r, month = rng.normal(0, .001, (9000, 1)), np.arange(9000) // 720
        ev = [(h, 0) for h in range(200, 8800, 100)]
        for h, _ in ev:
            r[h + 1] += .02
        x = M.path(ev, r, month)
        self.assertGreater(x["next 1h"][1], 5)
        self.assertAlmostEqual(x["next 1h"][0], 2, 1)
        self.assertLess(abs(x["hour before"][1]), 3)
        self.assertLess(abs(x["the hour"][1]), 3)


GOOD = {"least": 30, "net": 1., "years": {2020: 1., 2021: .5}, "p": .9, "above": 95, "cut": .5, "random_cut": .1, "edge": 2., "excess": 1., "book_both": .5, "book_start": .4}


class Verdicts(unittest.TestCase):
    def test_one_candidate(self):
        self.assertEqual(M.L.choose({"SURGE|B": GOOD, "LED|B": {**GOOD, "edge": 3.}, "PAID|X8": {**GOOD, "edge": 9., "above": 89}}), "LED|B")

    def test_no_check_without_a_choice_or_twice(self):
        for q in ({"chosen": None}, {"chosen": "LED|B", "candidate": {}}):
            with self.assertRaises(SystemExit):
                M.need(q)
        self.assertEqual(M.need({"chosen": "LED|B"}), "LED|B")


class Pages(unittest.TestCase):
    def test_joined_without_gaps_and_doubles(self):
        t = [h * H for h in range(1000, 1500) if h % 7]
        ask = lambda to: [(x, 1., 2.) for x in t if x <= to][-200:][::-1]  # noqa: E731   an exchange that includes the edge
        self.assertEqual([r[0] for r in M.pages(ask, 1100 * H, 1450 * H)], [x for x in t if 1100 * H <= x < 1450 * H])
        self.assertEqual(M.pages(lambda to: [], 0, 10 * H), [])

    def test_time_zones(self):
        t = M.T.ms("2021-06-01")
        self.assertIn("2021-06-01T00:00:00Z", M.url("upbit", "BTC", t))
        self.assertIn("2021-06-01%2009:00:00", M.url("bithumb", "BTC", t))


if __name__ == "__main__":
    unittest.main()
