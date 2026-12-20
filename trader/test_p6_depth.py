"""Tests of p6_depth.py from p6-own-depth-1220-spec.md (written before the code)."""
import unittest

import numpy as np

import p6_core as P
import p6_depth as D

H = 3_600_000
DAY = 24 * H


def seg(c, atr=1.0, sd=.03):
    c = np.array(c, float)
    n = len(c)
    return {"t": np.arange(n) * P.BAR_MS, "c": c, "o": np.r_[c[0], c[:-1]], "atr": np.full(n, atr), "sd": np.full(n, sd),
            "low": np.full(n, -1), "high": np.full(n, -1)}


class TestExitB(unittest.TestCase):
    def test_same_as_base_when_never_armed(self):
        s = seg([100, 100, 99, 98, 97, 95, 94, 93])
        self.assertEqual(D.exit_b(s, 1), P.exit_from(s, 1))

    def test_six_atr_after_three_rising_closes_and_two_atr(self):
        # entry 100 at bar 1; closes 101 102 103 -> armed; peak 103: base floor 99, B floor 97
        s = seg([100, 101, 102, 103, 98, 96.5, 96, 96])
        self.assertEqual(P.exit_from(s, 1)["x"], 5)
        self.assertEqual(D.exit_b(s, 1)["x"], 6)

    def test_three_closes_must_rise(self):
        s = seg([100, 101, 103, 103, 98, 96.5, 96, 96])
        self.assertEqual(D.exit_b(s, 1), P.exit_from(s, 1))

    def test_floor_never_falls(self):
        # the 4-ATR floor reached before arming stays: closes 100.5 99 103 ... not armed, peak 103 floor 99; armed later at 104.5
        s = seg([100, 100.5, 99.8, 101.5, 101.9, 102.1, 98.05, 98, 98])
        r = D.exit_b(s, 1)
        # armed at bar 4 or 5 (peak 101.9 -> base floor 97.9 already set); 98.05 stays above it
        self.assertEqual(r["x"], -1)


class TestMarket(unittest.TestCase):
    def test_two_measures(self):
        B = P.BAR_MS
        t = np.arange(4) * B
        opens = {"A%d" % i: (t, np.array([1., 2, 2, 2])) for i in range(3)}
        opens |= {"B%d" % i: (t, np.array([1., 1, .5, 1])) for i in range(3)}
        m = D.Market(opens)
        self.assertAlmostEqual(m.rebalanced([0], [2])[0], 1.5 * .75 - 1)
        self.assertAlmostEqual(m.held([0], [2])[0], (2 + .5) / 2 - 1)

    def test_delisted_keeps_last_price_and_new_pair_is_not_bought(self):
        B = P.BAR_MS
        t = np.arange(4) * B
        o = {"A%d" % i: (t, np.ones(4)) for i in range(5)}
        o["DEAD"] = (t[:2], np.array([1., .4]))
        o["NEW"] = (t[2:], np.array([1., 9]))
        self.assertAlmostEqual(D.Market(o).held([0], [3])[0], 5.4 / 6 - 1)


def book(t_end, hours, bid=100., ask=100.):
    t = t_end - np.arange(hours)[::-1] * H
    one = np.ones((hours, 6))
    return {"t": t, "bid": one * bid, "ask": one * ask, "imb1_mean": np.zeros(hours)}


class TestFeatures(unittest.TestCase):
    T = 1000 * DAY + 8 * H

    def test_flat_book_gives_zeros(self):
        np.testing.assert_allclose(D.features(book(self.T, 24 * 40), self.T), np.zeros(6), atol=1e-12)

    def test_future_hours_do_not_matter(self):
        b = book(self.T + 30 * H, 24 * 40)
        a = D.features(b, self.T)
        k = b["t"] > self.T
        b["bid"][k] = 1e9
        np.testing.assert_array_equal(a, D.features(b, self.T))

    def test_only_listed_days_are_read(self):
        b = book(self.T, 24 * 40)
        days = set(D.days_needed(self.T))
        k = np.array([int((t - 1) // DAY) in days for t in b["t"]])
        b["bid"][~k] = 1e9
        np.testing.assert_allclose(D.features(b, self.T), np.zeros(6), atol=1e-12)

    def test_values(self):
        b = book(self.T, 24 * 40)
        b["bid"][b["t"] > self.T - DAY] = 200.
        f = dict(zip(D.NAMES, D.features(b, self.T)))
        for k in ("bid_norm", "net_1d", "net_3d"):
            self.assertAlmostEqual(f[k], np.log(2))
        self.assertAlmostEqual(f["ask_norm"], 0)
        self.assertAlmostEqual(f["skew"], 1 / 3)
        self.assertAlmostEqual(f["recovery"], np.log(1.5))

    def test_missing_is_nan_not_zero(self):
        self.assertTrue(np.isnan(D.features(None, self.T)).all())
        self.assertTrue(np.isnan(D.features(book(self.T, 24 * 5), self.T))[0])
        self.assertTrue(np.isnan(D.features(book(self.T - 3 * DAY, 24 * 40), self.T)).all())


class TestJudge(unittest.TestCase):
    def rows(self, effect, seed=1):
        g = np.random.default_rng(seed)
        n = 9000
        t = np.sort(g.integers(D.ms("2023-02-01"), D.ms("2026-01-01"), n))
        X = g.normal(size=(n, 6))
        early = g.random(n) < np.clip(.14 + effect * X[:, 0], .01, .9)
        rel = np.where(early, 17., -3.) + g.normal(0, 8, n)
        return X, {"t": t, "early": early, "known": np.ones(n, bool), "sd": g.uniform(.02, .08, n), "rel_b_reb": rel, "rel_b_held": rel}

    def test_planted_effect_passes_and_noise_does_not(self):
        self.assertEqual(D.judge(*self.rows(.08), boot=2000)["verdict"], "PASSED")
        self.assertEqual(D.judge(*self.rows(0.), boot=2000)["verdict"], "NOT_PASSED")

    def test_training_never_sees_the_look(self):
        X, r = self.rows(.08)
        a = D.judge(X, r, boot=500)
        r2 = {k: v.copy() for k, v in r.items()}
        k = r2["t"] >= D.ms("2025-01-01") - 30 * DAY
        r2["early"][k & (r2["t"] >= D.ms("2025-01-01"))] ^= True
        b = D.judge(X, r2, boot=500)
        self.assertEqual((a["weights"], a["lambda"], a["cut"]), (b["weights"], b["lambda"], b["cut"]))


if __name__ == "__main__":
    unittest.main()
