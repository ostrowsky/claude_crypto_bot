"""Tests of trader/multiday_notice.py (multiday-notice-1230-spec.md), written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multiday_notice as M  # noqa: E402


def world(own, market=0., n=200):
    """40 coins; coin 0 follows `own` (log path), the others drift by `market` in seven days."""
    c = np.exp(np.outer(np.arange(n), np.full(40, market / 42)))
    c[:, 0] = np.exp(own)
    return c, np.ones(c.shape, bool)


class Rule(unittest.TestCase):
    up = np.r_[np.zeros(60), np.linspace(0, 1.2, 141)[1:]]          # +43% in seven days, steady

    def test_steady_rise_once_in_two_weeks(self):
        m = M.rule(*world(self.up))
        j = np.flatnonzero(m[:, 0])
        self.assertGreaterEqual(len(j), 2)
        self.assertTrue((np.diff(j) >= 84).all())
        self.assertFalse(m[:, 1:].any())

    def test_not_these(self):
        jump = np.r_[np.zeros(100), np.full(100, .5)]
        self.assertFalse(M.rule(*world(jump)).any())
        self.assertFalse(M.rule(*world(self.up, market=.2)).any())
        back = np.r_[np.zeros(60), np.linspace(0, .5, 30), np.full(110, .37)]      # still +45% in the week, but 12% below the top
        m = M.candidates(*world(back))[:, 0]
        self.assertTrue(m[85:90].any())
        self.assertFalse(m[90:].any())
        c, ok = world(self.up)
        ok[:, 0] = False
        self.assertFalse(M.rule(c, ok).any())

    def test_later_bars_change_nothing(self):
        c, ok = world(self.up)
        a = M.rule(c, ok)
        j = np.flatnonzero(a[:, 0])[0]
        d = c.copy()
        d[j + 1:] = 1.
        self.assertTrue((M.rule(d, ok)[:j + 1] == a[:j + 1]).all())


class First(unittest.TestCase):
    def test_which_level_first(self):
        self.assertEqual(M.first_level(np.array([1., 1.1, 1.25, .5])), 1)
        self.assertEqual(M.first_level(np.array([1., .89, 1.3])), -1)
        self.assertEqual(M.first_level(np.array([1., 1.05])), 0)


if __name__ == "__main__":
    unittest.main()
