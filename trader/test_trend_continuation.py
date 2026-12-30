"""Tests of trend_continuation.py (trend-continuation-1230-spec.md), written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trend_continuation as M  # noqa: E402

N = 260


def path(low=130., peak=160., start=100., end=150.):
    """100 for long, up to the peak at bar 199, down to low at 219, then up to end."""
    return np.r_[np.full(180, start), np.linspace(start, peak, 20), np.linspace(peak, low, 21)[1:], np.linspace(low, end, 11)[1:], np.full(30, end)]


def fire(c, n=6, last=None):
    c = np.asarray(c, float)[:, None]
    return np.flatnonzero(M.shape(c, np.full(c.shape, len(c)) if last is None else last, n)[:, 0])


class Shape(unittest.TestCase):
    def test_fires_at_the_turn(self):
        j = fire(path())
        self.assertGreater(len(j), 0)
        self.assertGreater(j[0], 219)
        c = path()
        self.assertGreater(c[j[0]], c[j[0] - 6:j[0]].max())
        self.assertLess(c[j[0]], 160)

    def test_what_is_not_a_continuation(self):
        self.assertEqual(len(fire(path(low=99.))), 0)               # lower low
        self.assertEqual(len(fire(path(low=150., end=158.))), 0)    # shallow
        self.assertEqual(len(fire(path(peak=115., low=108., end=113.))), 0)   # small leg
        c = path(end=150.)
        c[220:] = 170.
        self.assertEqual(len(fire(c)), 0)                           # straight to a new high

    def test_future_changes_nothing(self):
        c = path()
        j = fire(c)[0]
        d = c.copy()
        d[j + 1:] = 1.
        self.assertIn(j, fire(d))

    def test_gap_or_other_series(self):
        c = path()
        c[150] = np.nan
        self.assertEqual(len(fire(c)), 0)
        last = np.full((N, 1), N)
        last[:150] = 150
        self.assertEqual(len(fire(path(), last=last)), 0)


class Strong(unittest.TestCase):
    def test_share_of_eligible(self):
        c = np.ones((200, 12))
        c[-1] = 1 + np.arange(12) / 10
        ok = np.ones(c.shape, bool)
        ok[:, 11] = False
        s = M.strong(c, np.full(c.shape, 200), ok, 84, .2)[-1]
        self.assertEqual(np.flatnonzero(s).tolist(), [9, 10])       # 20% of 11, the ineligible one left out


class Choice(unittest.TestCase):
    good = {"least": 60, "net": 1., "years": {2020: .5, 2021: .5}, "p": .9, "80": [.1, 1.]}

    def test_every_condition(self):
        self.assertEqual(M.choose({"a": self.good, "b": {**self.good, "80": [.2, 1.]}}), "b")
        for k, v in (("least", 49), ("net", -.1), ("years", {2020: -.1, 2021: 2.}), ("p", .79)):
            self.assertIsNone(M.choose({"a": {**self.good, k: v}}))

    def test_check(self):
        r = {**self.good, "years": {2022: .1, 2023: .1}, "excess": 1.}
        self.assertTrue(M.passed(r, [0, 0, 0, 0, 2.]))
        self.assertFalse(M.passed(r, [0, 0, 0, 2., 2.]))
        self.assertFalse(M.passed({**r, "net": -1.}, [0] * 5))
        with self.assertRaises(SystemExit):
            M.check({"chosen": None})

    def test_grid(self):
        self.assertEqual(len(M.GRID), 16)


class Stats(unittest.TestCase):
    def test_months_and_years(self):
        D = {"year": np.repeat([2020, 2021], 12), "month": np.arange(24) + 600}
        t = {"j": np.arange(24), "c": np.zeros(24, int), "e": np.arange(24) + 1, "x": np.arange(24) + 2, "w": np.ones(24), "net": np.ones(24), "excess": np.r_[np.ones(12), np.full(12, 2.)]}
        r = M.stats(D, t, (2020, 2021))
        self.assertAlmostEqual(r["excess"], 1.5)
        self.assertEqual(r["years"], {2020: 1., 2021: 2.})
        self.assertEqual(r["p"], 1.)
        self.assertEqual(r["least"], 12)


if __name__ == "__main__":
    unittest.main()
