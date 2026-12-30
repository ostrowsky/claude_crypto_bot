"""Tests of trader/impulse_warning.py (impulse-warning-1230-spec.md), written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import impulse_warning as I  # noqa: E402


def built(n=300, at=250):
    """Flat coin, +3% within the three hours that end at `at`, on three times the usual turnover."""
    c, q, b = np.full(n, 100.), np.full(n, 10.), np.full(n, 50.)
    c[at - 2:] = [101, 102, 103] + [103] * (n - at - 1)
    low = c - .5
    q[at] = 30.
    return c, low, q, b


class Impulse(unittest.TestCase):
    def test_fires_at_the_bar(self):
        self.assertEqual(np.flatnonzero(I.impulse(*built())).tolist(), [250])

    def test_every_condition(self):
        c, low, q, b = built()
        x = c.copy(); x[230] = 104.
        self.assertFalse(I.impulse(x, low, q, b).any())
        x = 100 + (c - 100) * .6
        self.assertFalse(I.impulse(x, x - .5, q, b).any())
        y = b.copy(); y[248:] = 51.
        self.assertFalse(I.impulse(c, low, q, y).any())
        y = q.copy(); y[250] = 19.
        self.assertFalse(I.impulse(c, low, y, b).any())
        y = low.copy(); y[250] = y[249]
        self.assertFalse(I.impulse(c, y, q, b).any())

    def test_missing_hour_and_later_hours(self):
        for v in range(3):
            z = list(built())
            z[v] = z[v].copy(); z[v][249 if v == 1 else 245] = np.nan
            self.assertFalse(I.impulse(*z).any(), v)
        z = [np.r_[v[:251], v[251:] * 3] for v in built()]
        self.assertEqual(I.impulse(*z)[:251].tolist(), I.impulse(*built())[:251].tolist())

    def test_warning_is_the_last_day(self):
        h = np.zeros(4 * 20, bool)
        h[4 * 5 + 3] = True                                         # the last hour of bar 5
        self.assertEqual(np.flatnonzero(I.warned(h)).tolist(), [5, 6, 7, 8, 9, 10])


class Turned(unittest.TestCase):
    def test_hours_follow_their_bar(self):
        rng = np.random.default_rng(1)
        c = 100 * np.exp(np.cumsum(rng.normal(0, .01, 40)))
        low = c * .99
        real = np.r_[100., c[3::4]]
        same = I.turn(c, low, real, real)
        np.testing.assert_allclose(same[0], c)
        np.testing.assert_allclose(same[1], low)
        fair = 50 * np.exp(np.r_[0, np.cumsum(-np.diff(np.log(real)) + .001)])
        a, b = I.turn(c, low, real, fair)
        np.testing.assert_allclose(a[3::4], fair[1:])
        self.assertTrue((b <= a + 1e-9).all())
        g, h = np.diff(np.log(c[4:8])), np.diff(np.log(a[4:8]))
        self.assertLess(np.corrcoef(g, h)[0, 1], -.99)


class Uses(unittest.TestCase):
    def setUp(self):
        n = 100
        self.D = {"stop": np.minimum(np.arange(n)[:, None] + 10, n - 1), "ok": np.ones((n, 1), bool), "last": np.full((n, 1), n)}
        self.m, self.w = np.zeros((n, 1), bool), np.zeros((n, 1), bool)
        self.m[20:30], self.w[20:25] = True, True

    def bars(self, use):
        return np.flatnonzero(I.use(self.D, self.m, self.w, use)[:, 0]).tolist()

    def test_wait_and_delay(self):
        self.assertEqual(self.bars("WAIT")[0], 25)                  # the bench does not buy a held coin again
        self.assertEqual(self.bars("DELAY"), [38])
        self.w[:] = False
        self.assertEqual(self.bars("WAIT")[0], 20)
        self.assertEqual(self.bars("DELAY"), [20])

    def test_not_eligible_any_more(self):
        self.D["ok"][38] = False
        self.assertEqual(self.bars("DELAY"), [])
        self.D["ok"][38] = True
        self.D["last"][:30] = 35                                    # the stretch ended before
        self.assertEqual(self.bars("DELAY"), [])


class Judge(unittest.TestCase):
    good = {"p": .95, "years": {1: .2, 2: .3, 3: .1, 4: -.1}, "net": 1., "cut": .2, "cut_live": .1, "book": .1, "book_years": {1: .1, 2: .1, 3: .1, 4: -.1}, "least": 100, "z": 1.5,
            "without_best_year": .1}

    def test_every_condition_is_needed(self):
        f = [1., 1., 1., 1., 2.]
        self.assertTrue(I.passed(self.good, f, .9))
        for k, v in (("p", .85), ("years", {1: .2, 2: .3, 3: -.1, 4: -.1}), ("net", -.1), ("cut", 0.), ("book", -.1), ("book_years", {1: .1, 2: .1, 3: -.1, 4: -.1}), ("least", 20),
                     ("z", .9), ("without_best_year", -.1)):
            self.assertFalse(I.passed({**self.good, k: v}, f, .9), k)
        self.assertFalse(I.passed(self.good, f, .7))

    def test_chance(self):
        rng = np.random.default_rng(0)
        month, bad = np.repeat(np.arange(24), 40), np.tile(np.arange(40) < 10, 24)
        v = rng.normal(0, 1, 960)
        self.assertGreater(I.by_chance(v - 2 * bad, bad, month), .99)
        self.assertLess(I.by_chance(v + 2 * bad, bad, month), .01)


if __name__ == "__main__":
    unittest.main()
