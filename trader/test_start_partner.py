"""Tests of start_partner.py (start-partner-1230-spec.md), written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import start_partner as M  # noqa: E402

BPD = M.BPD


class Territory(unittest.TestCase):
    def test_silence(self):
        s = np.zeros((20, 2), bool)
        s[8, 1] = True
        q = M.silent(s)
        self.assertFalse(q[:5].any())                               # not yet six bars
        self.assertTrue(q[5:8].all())
        self.assertFalse(q[8:14].any())
        self.assertTrue(q[14:].all())
        s[19] = True
        self.assertEqual(M.silent(s)[:19].tolist(), q[:19].tolist())

    def test_floor(self):
        d = 60
        v = np.full((d * BPD, 3), np.nan)
        rng = np.random.default_rng(0)
        v[:] = rng.random(v.shape)
        q = np.ones(len(v), bool)
        f = M.floors(v, q)
        self.assertTrue(np.isnan(f[:15 * BPD]).all())
        self.assertTrue(np.isfinite(f[15 * BPD:]).all())
        day = v.reshape(d, BPD, 3).max(1)
        self.assertAlmostEqual(f[20 * BPD], np.sort(day[:20].ravel())[::-1][int(1.5 * 20) - 1])
        w = v.copy()
        w[20 * BPD:] = 9.
        self.assertEqual(M.floors(w, q)[20 * BPD], f[20 * BPD])     # today and later are not read
        q[5 * BPD:] = False
        self.assertTrue(np.isnan(M.floors(v, q)).all())


class Ahead(unittest.TestCase):
    def test_first_level_wins(self):
        n = 300
        up, down, flat = np.full(n, 100.), np.full(n, 100.), np.full(n, 100.)
        up[50:], down[40], down[50:] = 126., 89., 126.
        c = np.column_stack([up, down, flat])
        y = M.ahead(c, c, np.full(c.shape, n))
        self.assertEqual(y[10].tolist(), [1., 0., 0.])
        self.assertEqual(y[45, 1], 1.)
        self.assertTrue(np.isnan(y[200, 2]))                        # the series ends first
        self.assertTrue(np.isnan(y[-1]).all())


class CrossFit(unittest.TestCase):
    def test_no_year_scored_by_its_own_model(self):
        year = np.repeat([2018, 2019, 2020], 40)
        train = np.arange(120) < 100
        seen = []

        def fit(k):
            seen.append(k.copy())
            return lambda r: np.full(len(r), len(seen) - 1.)
        s = M.crossfit(year, train, fit)
        for i in range(120):
            self.assertFalse(seen[int(s[i])][i])
            self.assertFalse((seen[int(s[i])] & ~train).any())


class Verdict(unittest.TestCase):
    good = {"least": 30, "net": 1., "excess": 1., "years": {2020: .5, 2021: .5}, "p": .9, "80": [.1, 1.], "random": .4, "cut": .1}

    def test_choice(self):
        self.assertEqual(M.choose({"a": self.good, "b": {**self.good, "80": [.2, 1.]}}), "b")
        for k, v in (("least", 24), ("net", -.1), ("years", {2020: -.1, 2021: 2.}), ("p", .79), ("random", 1.1), ("cut", -.1)):
            self.assertIsNone(M.choose({"a": {**self.good, k: v}}), k)

    def test_check(self):
        self.assertTrue(M.passed(self.good, [0, 0, 0, 0, 2.]))
        self.assertFalse(M.passed(self.good, [0, 0, 0, 2., 2.]))
        self.assertFalse(M.passed({**self.good, "random": 2.}, [0] * 5))
        self.assertFalse(M.passed({**self.good, "p": .85}, [0] * 5, .9))
        self.assertEqual(M.ADDED, {"CASCADE|B": .9})
        with self.assertRaises(SystemExit):
            M.need({"chosen": None})

    def test_ten(self):
        self.assertEqual(len(M.GRID), 10)


class Caught(unittest.TestCase):
    def test_first_half_only(self):
        c = np.exp(np.linspace(0, 1, 101))[:, None]
        up = np.array([[0, 0, 33, 100]])
        self.assertEqual(M.half(c, up).tolist(), [50])
        self.assertTrue(M.caught(up, np.array([50]), np.array([40]), np.array([0]))[0])
        self.assertFalse(M.caught(up, np.array([50]), np.array([60]), np.array([0]))[0])
        self.assertFalse(M.caught(up, np.array([50]), np.array([40]), np.array([1]))[0])


if __name__ == "__main__":
    unittest.main()
