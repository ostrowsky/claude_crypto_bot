"""Tests of fees_published.py from fees-as-published-1222-spec.md (written before the code)."""
import unittest

import numpy as np

import fees_published as G

DAY = 86_400_000


class TestAssign(unittest.TestCase):
    S = [(100, {"A": (70., 30.), "B": (7., 30.), "C": (6., 30.)}), (104, {"A": (1., 30.), "B": (70., 30.), "C": (6., 30.), "D": (0., 5.)})]

    def test_entries_start_the_day_after_and_use_the_latest_snapshot(self):
        t = np.array([100, 101, 104, 105, 111, 112]) * DAY
        w, s = G.assign(np.array(["A"] * 6), t, self.S, 7)
        self.assertEqual(w.tolist(), [-1, 100, 100, 104, 104, -1])
        self.assertEqual(s.tolist(), [False, True, True, False, False, False])

    def test_old_snapshot_expires_and_unknown_or_zero_fee_coins_are_out(self):
        w, _ = G.assign(np.array(["A", "X", "D"]), np.array([108, 101, 105]) * DAY, self.S[:1], 7)
        self.assertEqual(w.tolist(), [-1, -1, -1])
        w, _ = G.assign(np.array(["D"]), np.array([105]) * DAY, self.S, 7)
        self.assertEqual(w.tolist(), [-1])

    def test_later_snapshot_changes_nothing_before_it(self):
        c, t = np.array(["A", "B"]), np.array([102, 104]) * DAY
        a, b = G.assign(c, t, self.S, 7), G.assign(c, t, self.S[:1], 7)
        self.assertEqual([x.tolist() for x in a], [x.tolist() for x in b])


class TestPast(unittest.TestCase):
    def test_week_before_the_fill_and_a_gap(self):
        H = 4 * 3_600_000
        t = np.arange(60) * H
        c = np.exp(np.arange(60) * .01)
        x = G.past_week(t, c, np.array([50 * H, 10 * H]))
        self.assertAlmostEqual(x[0], .42)                              # closes 49 and 7, never the bar of the fill
        self.assertTrue(np.isnan(x[1]))
        k = np.arange(60) != 30
        self.assertTrue(np.isnan(G.past_week(t[k], c[k], np.array([50 * H]))[0]))


def world(effect, seed=1, coins=90, days=600):
    g = np.random.default_rng(seed)
    d0 = int(np.datetime64("2023-05-01", "D").astype(int))
    name = np.array([f"C{i:02d}" for i in range(coins)])
    coin, day = (x.ravel() for x in np.meshgrid(name, np.arange(d0, d0 + days, 2)))
    n = len(coin)
    snaps = [(int(d), {c: (float(np.exp(g.normal(0, .4))) * 7, 30.) for c in name[:60]}) for d in range(d0, d0 + days, 14)]
    r = {"coin": coin, "t": day * DAY, "turn": g.lognormal(0, 1, n), "pos": g.normal(3, 1, n), "age": g.integers(1, 60, n).astype(float),
         "sd": g.lognormal(-3, .2, n), "net": g.normal(0, 6, n), "early": np.zeros(n), "r7": g.normal(0, .1, n), "src": np.zeros(n, bool)}
    w, s = G.assign(coin, r["t"], snaps, 7)
    r["held"] = r["net"] + effect * s
    return r, snaps


class TestJudge(unittest.TestCase):
    def test_a_planted_effect_is_found(self):
        o = G.judge(*world(2.), boot=1000)
        self.assertEqual(o["verdict"], "PASSED", o)
        self.assertAlmostEqual(o["selected_minus_rest"]["mean"], 2., delta=.5)

    def test_no_effect_does_not_pass(self):
        self.assertEqual([G.judge(*world(0., s), boot=1000)["verdict"] for s in (1, 2, 3)], ["NOT_PASSED"] * 3)

    def test_too_little_data_is_an_error_not_a_result(self):
        r, s = world(2.)
        with self.assertRaises(ValueError):
            G.judge(r, s[:3], boot=100)


if __name__ == "__main__":
    unittest.main()
