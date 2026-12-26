"""hold-model-1226-spec.md section 4, written before the code."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hold_model as H            # noqa: E402
import p6_core as P               # noqa: E402
from test_trend_picker import bars, noisy  # noqa: E402


def plain(s, e):
    pk = s["o"][e]
    for j in range(e, min(e + H.MAX_BARS, len(s["c"]) - 1)):
        pk = max(pk, s["c"][j])
        if s["c"][j] < pk - H.WIDE * s["atr"][j]:
            return j + 1
    return min(e + H.MAX_BARS, len(s["c"]) - 1)


class TestPath(unittest.TestCase):
    def test_wide_stop_equals_a_plain_loop(self):
        s = P.prepare(bars(noisy(1500, seed=2, step=.02)))
        for e in range(400, 1490, 37):
            self.assertEqual(H.path(s, e)[0], plain(s, e))

    def test_rows_do_not_see_later_bars(self):
        b = bars(noisy(1500, seed=2, step=.02))
        z = {k: v.copy() for k, v in b.items()}
        for k in "ohlc":
            z[k][1000:] *= 1.7
        A, B = (H.path(P.prepare(q), 900)[1] for q in (b, z))
        n = min(1000 - 900, len(A), len(B))
        self.assertGreater(n, 5)
        np.testing.assert_allclose(A[:n - 1, :4], B[:n - 1, :4])

    def test_target_is_what_is_left_after_the_sale_price(self):
        s = P.prepare(bars(noisy(1500, seed=5, step=.02)))
        x, r = H.path(s, 700)
        self.assertEqual(len(r), x - 700)
        np.testing.assert_allclose(r[:, 4], s["o"][701:x + 1] / s["o"][700], rtol=1e-5)
        y = H.left(r[:, 4], np.array([0, len(r)]))
        self.assertAlmostEqual(float(y[-1]), 0., places=5)
        self.assertAlmostEqual(float(y[0]), float(100 * (s["o"][x] / s["o"][701] - 1)), places=3)


class TestPolicy(unittest.TestCase):
    def test_first_forecast_at_or_below_zero(self):
        f = np.array([1., 0., 5., 2., 3., 4., -1.])
        self.assertEqual(H.sell(f, np.array([0, 3, 6, 7])).tolist(), [1, 2, 0])

    def test_training_entries(self):
        t = np.array([H.ms("2018-08-30"), H.ms("2018-09-10")])
        self.assertEqual(H.train_mask(t, 2019).tolist(), [True, False])

    def test_verdict(self):
        ok = dict(p_money_B=.9, p_net_B=.9, p_money_WIDE=.9, without_best_year=.1, rank_shuffled=.8)
        self.assertTrue(H.passes(ok))
        for k, v in (("p_money_B", .7), ("p_net_B", .7), ("p_money_WIDE", .7), ("without_best_year", -.1), ("rank_shuffled", .6)):
            self.assertFalse(H.passes({**ok, k: v}))


if __name__ == "__main__":
    unittest.main()
