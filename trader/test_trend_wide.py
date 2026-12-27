"""Tests of docs/specs/features/trend-wide-training-1227-spec.md section 5."""
import unittest

import numpy as np

import trend_picker as T
import trend_wide as W


class Wide(unittest.TestCase):
    def test_market_columns_equal_the_dense_table(self):
        x = np.random.default_rng(1).normal(size=(5, 4, len(T.OWN))).astype(np.float32)
        d = T.market(x, 0)
        bar, coin = np.repeat(np.arange(5), 4), np.tile(np.arange(4), 5)
        got = W.with_market(x[bar, coin], bar, W.market_lines(d))
        np.testing.assert_allclose(got, d[bar, coin], rtol=1e-6)

    def test_target_is_trade_minus_all_coins_of_the_bar(self):
        y = W.minus_bar(np.array([0, 0, 0, 2, 2]), np.array([1., 2., 90., -4., np.nan]), 3)
        np.testing.assert_allclose(y[:4], [1 - 11, 2 - 11, 30 - 11, 0])
        self.assertTrue(np.isnan(y[4]))

    def test_training_rows(self):
        n = (T.ms("2020-06-01") - T.ms(T.START)) // T.P.BAR_MS
        bar = np.arange(n)
        k = W.train_rows(bar, 2020)
        t = T.ms(T.START) + bar * T.P.BAR_MS
        self.assertTrue((t[k] < T.ms("2020-01-01") - 120 * T.DAY).all() and (bar[k] % 3 == 0).all())
        self.assertGreater(k.sum(), 1000)

    def test_equal_sets_have_no_difference(self):
        d, m = np.random.default_rng(2).normal(size=60), np.repeat(np.arange(12), 5)
        z = W.pair_draws(d, m, d, m, 500)
        np.testing.assert_allclose(z, 0, atol=1e-12)
        self.assertGreater(W.pair_draws(d + 1, m, d, m, 500).min(), .99)

    def test_decision_needs_every_condition(self):
        ok = {"p_diff": .85, "p_wide": .9, "years_better": 4, "net_diff": .1, "early_diff": -1.}
        self.assertTrue(W.wide_wins(ok))
        for k, v in {"p_diff": .79, "p_wide": .5, "years_better": 3, "net_diff": -.1, "early_diff": -2.5}.items():
            self.assertFalse(W.wide_wins({**ok, k: v}), k)


if __name__ == "__main__":
    unittest.main()
