"""Tests of book_shift.py from book-shift-1222-spec.md (written before the code)."""
import unittest

import numpy as np

import book_shift as S
import p6_core as P
from test_p6_null import walk

DAY = 86_400_000


class TestSelected(unittest.TestCase):
    def test_threshold_uses_only_the_previous_180_days(self):
        t = np.arange(1000) * DAY // 4
        x = np.random.default_rng(1).normal(size=1000)
        a, ka = S.selected(t, x)
        y = x.copy()
        y[600:] += 100
        b, kb = S.selected(t, y)
        np.testing.assert_array_equal(a[:601 - 1], b[:600])
        np.testing.assert_array_equal(ka, kb)
        self.assertFalse(ka[:200].any())
        self.assertTrue(ka[200:].all())
        i = 900
        w = (t >= t[i] - 180 * DAY) & (t < t[i])
        self.assertEqual(a[i], x[i] >= np.quantile(x[w], 2 / 3))

    def test_same_time_values_do_not_see_each_other_and_missing_is_left_out(self):
        t = np.r_[np.arange(300), 300, 300] * DAY // 4
        x = np.r_[np.zeros(300), 5., -5.]
        x[10] = np.nan
        s, k = S.selected(t, x)
        self.assertTrue(s[300] and not s[301])
        self.assertFalse(k[10])


class TestReturn(unittest.TestCase):
    def test_last_day_return_ends_at_the_close_before_the_fill(self):
        b = walk(200)
        r = S.last_day(b["t"], b["c"], b["t"][[50, 3]])
        self.assertAlmostEqual(r[0], np.log(b["c"][49] / b["c"][43]))
        self.assertTrue(np.isnan(r[1]))


def world(effect, seed=3, n=9000, share=.4):
    g = np.random.default_rng(seed)
    t = np.sort(g.integers(0, 33 * 30, n)) * DAY
    x = g.normal(size=n)
    src = g.random(n) < share
    pos = g.uniform(0, 5, n)
    money = g.normal(0, 8, n) + 2 * pos + effect * ((x > .43) & src)
    r = {"coin": g.integers(0, 60, n).astype(str), "src": src, "t": t, "sd": g.uniform(.02, .08, n), "pos": pos,
         "age": g.integers(1, 60, n).astype(float), "turn": g.lognormal(15, 1, n), "r24": g.normal(0, .05, n), "x": np.where(src, x, np.nan)}
    return {**r, "held": money, "reb": money, "net": money, "early": np.where(g.random(n) < .1, 100., 0.)}


class TestJudge(unittest.TestCase):
    def test_a_planted_effect_advances_and_noise_does_not(self):
        a, b = (S.judge(world(e, n=40_000, share=.1), boot=2000) for e in (3., 0.))
        self.assertTrue(a["advances"])
        self.assertAlmostEqual(a["selected"]["mean"], 3, delta=1)
        self.assertAlmostEqual(a["selected_minus_rest"]["mean"], 3, delta=1.2)
        self.assertFalse(b["advances"])

    def test_position_alone_is_not_an_effect(self):
        r = world(0.)
        r["x"] = np.where(r["src"], r["pos"], np.nan)                  # the feature only repeats the distance from the low
        self.assertFalse(S.judge(r, boot=2000)["advances"])
        self.assertFalse(S.judge(r, boot=2000)["checks"]["balanced"])  # few candidates: the matching is loose and must be refused


class TestStores(unittest.TestCase):
    def test_both_depth_stores_are_read_from_the_folder_of_the_bars(self):
        import experiment_p6_newdata as E
        self.assertEqual(S.stores(), (E.DATA / "bookdepth", E.DATA / "p6_depth" / "book"))

    def test_an_empty_group_is_an_error_not_a_result(self):
        r = {k: v[:0] for k, v in world(0., n=50).items()}
        with self.assertRaises(ValueError):
            S.judge(r, boot=100)


class TestPopulations(unittest.TestCase):
    def test_general_bars_are_their_own_group_and_signals_stay_out_of_it(self):
        r = {"coin": np.array(["A", "A", "B", "C"]), "src": np.array([True, False, False, False]), "t": np.arange(4) * P.BAR_MS, "x": np.array([1., 2., 3., np.nan])}
        g = S.general(r, {"A", "C"})
        self.assertEqual(g["src"].tolist(), [True, False, False, False])     # A's ordinary bar, then all ordinary bars as controls
        self.assertEqual(g["x"][0], 2.)
        self.assertEqual(len(g["t"]), 4)


if __name__ == "__main__":
    unittest.main()
