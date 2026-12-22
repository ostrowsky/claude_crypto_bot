"""Tests of _backtest_btc_early_signs.py from btc-early-signs-1222-spec.md (written before the code)."""
import unittest

import numpy as np

import _backtest_btc_early_signs as B


class TestEvents(unittest.TestCase):
    def grid(self, n=200, coins=40):
        return np.full((coins, n), 100.), np.full(n, 100.)

    def test_market_up_and_btc_behind_is_an_event_once_in_four_hours(self):
        c, b = self.grid()
        c[:, 50:] *= 1.01
        b[50:] *= 1.002
        self.assertEqual(B.events(c, b).tolist(), [50])                # bar 51 qualifies too, but is inside 4 h

    def test_no_event_when_btc_leads_or_few_coins_rise_or_little_data(self):
        c, b = self.grid()
        c[:, 50:] *= 1.01
        b2 = b.copy()
        b2[50:] *= 1.02
        self.assertEqual(len(B.events(c, b2)), 0)
        c2, _ = self.grid()
        c2[:30, 50:] *= 1.01
        self.assertEqual(len(B.events(c2, b)), 0)
        self.assertEqual(len(B.events(c[:20], b)), 0)

    def test_future_bars_do_not_change_an_event(self):
        c, b = self.grid()
        c[:, 50:] *= 1.01
        d = c.copy()
        d[:, 60:] = 1.
        self.assertEqual(B.events(d, b)[0], 50)


class TestMatched(unittest.TestCase):
    def test_planted_lead_is_found_and_noise_is_not(self):
        g = np.random.default_rng(3)
        n = 60_000
        month = np.arange(n) // 2900
        ev = np.sort(g.choice(np.arange(200, n - 200, 40), 300, replace=False))
        for add, want in ((.01, True), (0., False)):
            r = g.normal(0, .002, n)
            for e in ev:
                r[e + 1:e + 17] += add / 16
            d, m = B.matched(100 * np.exp(np.cumsum(r)), ev, month, 16)
            o = B.interval(d, m)
            self.assertEqual(o["lo"] > 0, want, o)


class TestTrail(unittest.TestCase):
    def test_exit_uses_closes_after_the_entry_only(self):
        c = np.r_[np.full(20, 100.), 110., 120., 100., 200.]
        self.assertEqual(B.trail(c, np.full(len(c), .1), 19), 22)      # 120 -> 100 breaks the stop
        self.assertEqual(B.trail(c, np.full(len(c), .1), 23), 23)


class TestFeatures(unittest.TestCase):
    def test_equal_to_the_bot_indicators_and_same_rule_answers(self):
        import indicators
        import strategy
        g = np.random.default_rng(1)
        r = g.normal(0, .002, 1500)
        v = g.lognormal(0, .2, 1500)
        for i in range(300, 1450, 100):                          # a jump out of a quiet range on volume
            r[i:i + 2] += .017
            v[i:i + 2] *= 6
        c = 100 * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]]
        x = (o, np.maximum(o, c) * 1.001, np.minimum(o, c) * .999, c, v)
        a, b = B.features(*x), indicators.compute_features(*x)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-6, atol=1e-8, err_msg=k)
        for rule in (strategy.check_impulse_conditions, strategy.check_trend_surge_conditions):
            z = [rule(b, i)[0] for i in range(1500)]
            self.assertGreater(sum(z), 0)
            self.assertEqual([rule(a, i)[0] for i in range(1500)], z)


if __name__ == "__main__":
    unittest.main()
