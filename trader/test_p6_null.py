"""Tests of p6_null.py from p6-matched-control-1221-spec.md (written before the code)."""
import unittest

import numpy as np

import p6_core as P
import p6_null as U

DAY = 86_400_000


def walk(n, seed=0, drift=0.):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(drift, .012, n)))
    o = np.r_[100., c[:-1]]
    return {"t": np.arange(n, dtype=np.int64) * P.BAR_MS, "o": o, "c": c, "h": np.maximum(o, c) * 1.004, "l": np.minimum(o, c) * .996,
            "q": g.uniform(1e6, 2e6, n)}


class TestShuffle(unittest.TestCase):
    def test_keeps_the_bars_and_only_changes_their_order_inside_a_block(self):
        b = walk(900)
        s = U.shuffle(b, np.random.default_rng(1), 360)
        self.assertFalse(np.allclose(s["c"], b["c"]))
        for a in (0, 360, 720):
            k = slice(a, a + 360)
            for f in "ohl":
                np.testing.assert_allclose(np.sort((s[f] / s["c"])[k]), np.sort((b[f] / b["c"])[k]))
            np.testing.assert_allclose(np.sort(s["q"][k]), np.sort(b["q"][k]))
        np.testing.assert_allclose(s["c"][[359, 719, 899]], b["c"][[359, 719, 899]])
        np.testing.assert_array_equal(s["t"], b["t"])


class TestRows(unittest.TestCase):
    def test_control_bars_are_never_the_seven_bars_from_a_signal_on(self):
        r = U.rows("AAA", walk(6000, 3), 0, 10 ** 15, live=False)
        sig = r["t"][r["src"]]
        self.assertGreater(len(sig), 5)
        ctl = r["t"][~r["src"]]
        self.assertGreater(len(ctl), 300)
        for t in sig:
            self.assertFalse(((ctl >= t) & (ctl <= t + 6 * P.BAR_MS)).any())

    def test_choice_of_control_bars_and_their_position_do_not_use_the_future(self):
        a, n = walk(6000, 3), 4000
        b = {k: v.copy() for k, v in a.items()}
        for k in "ohlc":
            b[k][n + 1:] *= np.linspace(1, 3, 6000 - n - 1)
        x, y = (U.rows("AAA", z, 0, n * P.BAR_MS, live=False) for z in (a, b))
        for k in ("t", "src", "sd", "pos", "age", "turn"):
            np.testing.assert_array_equal(x[k], y[k])


def fake(n=6000, seed=2, effect=0.):
    g = np.random.default_rng(seed)
    src = g.random(n) < .2
    pos = np.where(src, g.uniform(.3, 1.5, n), g.uniform(0, 5, n))
    early = g.random(n) < np.clip(.4 - .12 * pos + effect * src, .01, 1)
    return {"coin": g.integers(0, 60, n).astype(str), "src": src, "t": np.sort(g.integers(0, 20 * 30 * DAY, n)), "sd": g.uniform(.02, .08, n),
            "pos": pos, "age": g.integers(1, 60, n).astype(float), "turn": g.lognormal(15, 1, n), "early": 100. * early}


class TestMatch(unittest.TestCase):
    def test_neighbours_same_month_other_coin(self):
        r = fake()
        i, nb = U.neighbours(r)
        self.assertGreater(len(i), 1000)
        m = P.months(r["t"])
        self.assertTrue((m[nb] == m[i][:, None]).all())
        self.assertTrue((r["coin"][nb] != r["coin"][i][:, None]).all())
        self.assertFalse(r["src"][nb].any())

    def test_geometry_disappears_and_a_real_effect_stays(self):
        r = fake()
        raw = r["early"][r["src"]].mean() - r["early"][~r["src"]].mean()
        self.assertGreater(raw, 10)
        d = U.compare(r, "early", *U.neighbours(r))
        self.assertLess(abs(d["mean"]), 4)
        self.assertLess(d["lo"], 0)
        r = fake(effect=.12)
        self.assertGreater(U.compare(r, "early", *U.neighbours(r))["lo"], 0)

    def test_balance(self):
        r = fake(30000)
        for k, v in U.balance(r, *U.neighbours(r)).items():
            self.assertLess(abs(v), .15, k)


class TestRecheck(unittest.TestCase):
    def test_only_result_fields_are_compared(self):
        r = {"a": 1, "b": {"lo": .5}}
        saved = {"spec": "x.md", **r, "provenance": {"head": "1"}}
        self.assertEqual(U.differences(r, saved), [])
        self.assertEqual(U.differences({"a": 1, "b": {"lo": .6}}, saved), ["b"])
        self.assertEqual(U.differences({"a": 1}, saved), ["b"])


if __name__ == "__main__":
    unittest.main()
