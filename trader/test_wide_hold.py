"""wide-hold-1226-spec.md section 3, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import wide_hold as W             # noqa: E402

B = 6                              # bars a day


class TestBook(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.bar = np.sort(r.integers(0, 400 * B, 6000))
        self.coin = r.integers(0, 60, 6000)
        self.end = self.bar + r.integers(1, 90 * B, 6000)
        self.k = W.book(self.bar, self.coin, self.end, seed=1)

    def test_limits(self):
        k = self.k
        self.assertLessEqual(np.bincount(self.bar[k] // B).max(), W.PER_DAY)
        for t in range(0, 400 * B, 5):
            live = k[(self.bar[k] <= t) & (self.end[k] > t)]
            self.assertLessEqual(len(live), W.SLOTS)
            self.assertEqual(len(live), len(set(self.coin[live])))
        self.assertGreater(len(k), 100)

    def test_seeds_differ_and_repeat(self):
        self.assertEqual(self.k.tolist(), W.book(self.bar, self.coin, self.end, seed=1).tolist())
        self.assertNotEqual(self.k.tolist(), W.book(self.bar, self.coin, self.end, seed=2).tolist())

    def test_slot_is_free_only_after_the_sale(self):
        k = W.book(np.array([0, 1, 7, 13]), np.array([5, 5, 5, 5]), np.array([12, 90, 90, 90]), seed=0)
        self.assertIn(3, k.tolist())
        self.assertEqual(len(k), 2)


class TestMoney(unittest.TestCase):
    def test_marks_add_up_to_the_net_result(self):
        px = np.exp(np.cumsum(np.random.default_rng(3).normal(0, .02, 300)))
        d = W.marks(px, 10, 201)
        net = 100 * (px[201] / px[10] * W.P.KEEP - 1)
        self.assertAlmostEqual(d[1].sum(), net, places=6)
        self.assertEqual(d[0][0], 10 // B)
        self.assertEqual(d[0][-1], 201 // B)

    def test_draws_of_a_constant(self):
        m = np.repeat(np.arange(24), 5)
        q = W.draws(np.ones(120), m)
        self.assertTrue(np.allclose(q, 1))
        wave = np.where(m < 12, 1., -1.)                             # a year up, a year down: blocks must give a wider spread than single months
        self.assertGreater(W.draws(wave, m).std(), 1.2 * W.draws(wave, m, block=1).std())

    def test_verdict(self):
        ok = dict(p_net=.9, p_money=.9, p_money_minus_B=.9, net_without_best=1., money_without_best=1., rank_shuffled=.8)
        self.assertTrue(W.passes(ok))
        for k, v in (("p_net", .7), ("p_money", .7), ("p_money_minus_B", .7), ("net_without_best", -.1), ("money_without_best", -.1), ("rank_shuffled", .75)):
            self.assertFalse(W.passes({**ok, k: v}))


if __name__ == "__main__":
    unittest.main()
