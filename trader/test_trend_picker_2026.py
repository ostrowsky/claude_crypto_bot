"""trend-picker-2026-1226-spec.md section 3, written before the code."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import trend_picker_2026 as L    # noqa: E402

Q = 900_000


def store(folder, a, n, c=None):
    folder.mkdir(exist_ok=True)
    t = (a + np.arange(n)) * Q
    c = 1. + (a + np.arange(n)) / 1e4 if c is None else c
    np.savez(folder / "XUSDT_15m.npz", t=t, o=c, h=c, l=c, c=c, v=np.ones(n))


class TestLook(unittest.TestCase):
    def test_store_continues_the_archive(self):
        import experiment_p6_newdata as E
        with tempfile.TemporaryDirectory() as d:
            d, keep = Path(d), (E.DATA, E.STORES)
            store(d / "history_bh", 0, 320)
            store(d / "history", 320, 320)
            store(d / "look2026", 600, 360)
            try:
                E.DATA = d
                L.use_new_store()
                L.use_new_store()
                b = E.own_bars("XUSDT")
            finally:
                E.DATA, E.STORES = keep
        self.assertTrue((np.diff(b["t"]) == 16 * Q).all())
        self.assertEqual(len(b["t"]), 60)

    def test_overlap(self):
        t = np.arange(10)
        self.assertEqual(L.overlap(t, t * 1., t[5:], t[5:] * 1.), (5, 0))
        self.assertEqual(L.overlap(t, t * 1., t[5:], t[5:] * 1.01)[1], 5)

    def test_once(self):
        self.assertIsNotNone(L.refuse(True))
        self.assertIsNone(L.refuse(False))

    def test_cut_both_sides(self):
        x, c = np.r_[np.zeros(98), 50., 50.], [np.r_[np.ones(49), 30.]] * 100
        a, b = L.without_best(x, c, .02)
        self.assertAlmostEqual(a, 0)
        self.assertAlmostEqual(b, 1)

    def test_training_ends(self):
        t = np.array([L.T.ms("2025-09-02"), L.T.ms("2025-09-04")])
        self.assertEqual(L.T.train_mask(t, 2026).tolist(), [True, False])

    def test_verdict(self):
        ok = dict(p_early=.9, p_money=.8, net=.1)
        self.assertTrue(L.passes(ok, 4))
        self.assertFalse(L.passes(ok, 3))
        self.assertFalse(L.passes({**ok, "p_money": .79}, 5))
        self.assertFalse(L.passes({**ok, "net": -.1}, 5))


if __name__ == "__main__":
    unittest.main()
