"""Tests of stage 3: features from new sources and the judge (p6-new-data-1218-spec.md section 7)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment_p6_newdata as E                                       # noqa: E402
import p6_core as P                                                     # noqa: E402
import p6_features as F                                                 # noqa: E402

B = P.BAR_MS


def grid(n, px=100., q=1e6):
    return {"t": np.arange(n) * B, "c": np.full(n, px), "q": np.full(n, q)}


class Venue(unittest.TestCase):
    def setUp(self):
        n = 400
        self.bn, self.btc = grid(n), grid(n, 5e4)
        self.v = {"t": np.arange(n) * B, "c": np.full(n, 101.), "q": np.full(n, 2e5)}
        self.vb = {"t": np.arange(n) * B, "c": np.full(n, 5.05e4), "q": np.full(n, 1e6)}

    def test_premium_is_relative_to_btc_and_the_change_is_one_day(self):
        self.v["c"][390:] = 102.
        x = F.venue(self.bn, self.btc, self.v, self.vb, [395 * B, 399 * B])
        self.assertAlmostEqual(x[0][0], np.log(1.02 / 1.01), 12)
        self.assertAlmostEqual(x[0][1], np.log(1.02 / 1.01), 12)         # last bar 394, a day earlier 388
        self.assertAlmostEqual(x[1][1], 0., 12)                          # 398 against 392

    def test_volume_share_against_its_month(self):
        self.v["q"][389:] = 8e5
        x = F.venue(self.bn, self.btc, self.v, self.vb, [395 * B])
        self.assertGreater(x[0][2], np.log(4) * .95)

    def test_only_bars_closed_by_the_fill_are_read(self):
        a = F.venue(self.bn, self.btc, self.v, self.vb, [395 * B])
        for k in (self.bn, self.v, self.vb, self.btc):
            k["c"][395:] *= 3
            k["q"][395:] *= 9
        np.testing.assert_array_equal(a, F.venue(self.bn, self.btc, self.v, self.vb, [395 * B]))

    def test_missing_is_nan_not_zero_and_another_coin_is_refused(self):
        v = {k: x[:380] for k, x in self.v.items()}
        self.assertTrue(np.isnan(F.venue(self.bn, self.btc, v, self.vb, [395 * B])).all())
        self.v["c"][:] = 180.
        self.assertTrue(np.isnan(F.venue(self.bn, self.btc, self.v, self.vb, [395 * B])).all())

    def test_hourly_candles_to_4h(self):
        h = 3_600_000
        x = F.hours_to_4h([(0, 5., 1.), (h, 6., 1.), (3 * h, 7., 2.), (4 * h, 8., 1.), (9 * h, 9., 1.)])
        self.assertEqual((list(x["t"]), list(x["c"]), list(x["q"])), ([0, B, 2 * B], [7., 8., 9.], [4., 1., 1.]))


class Taker(unittest.TestCase):
    def test_shares_divergence_and_trades(self):
        n = 120
        b = {"t": np.arange(n) * B, "c": np.full(n, 10.), "qv": np.full(n, 100.), "tq": np.full(n, 50.), "n": np.full(n, 20.)}
        b["tq"][97:100] = 80.
        b["n"][94:100] = 40.
        x = F.taker(b, [100 * B])[0]
        self.assertAlmostEqual(x[0], .30, 12)                            # 12 h: 3 bars at 80%
        self.assertAlmostEqual(x[1], .15, 12)                            # 1 day
        self.assertAlmostEqual(x[2], .05, 12)                            # 3 days
        self.assertAlmostEqual(x[3], .65 - (81 * 50 + 3 * 80) / 8400, 12)
        self.assertAlmostEqual(x[4], x[3], 12)                           # flat price: the divergence counts
        self.assertAlmostEqual(x[5], np.log(40 / ((78 * 20 + 6 * 40) / 84)), 12)
        b["c"][99] = 11.
        self.assertEqual(F.taker(b, [100 * B])[0][4], 0.)

    def test_future_and_gaps(self):
        n = 120
        b = {"t": np.arange(n) * B, "c": np.full(n, 10.), "qv": np.full(n, 100.), "tq": np.full(n, 50.), "n": np.full(n, 20.)}
        a = F.taker(b, [100 * B])
        for k in ("c", "qv", "tq", "n"):
            b[k][100:] = 999.
        np.testing.assert_array_equal(a, F.taker(b, [100 * B]))
        g = {k: np.delete(v, 98) for k, v in b.items()}
        self.assertTrue(np.isnan(F.taker(g, [100 * B])).all())


class Futures(unittest.TestCase):
    def setUp(self):
        n = 9 * 288
        self.t0 = 10 * 86_400_000
        self.m = {"t": self.t0 + np.arange(n) * 300_000, "oi": np.full(n, 100.), "top_pos": np.full(n, 2.), "ls_all": np.full(n, 1.5),
                  "taker": np.full(n, 1.1)}
        self.f = {"t": self.t0 + np.arange(27) * 8 * 3_600_000, "rate": np.full(27, 1e-4)}
        self.at = self.t0 + 8 * 86_400_000

    def test_values(self):
        i = np.searchsorted(self.m["t"], self.at)
        self.m["oi"][i - 100:] = 120.
        self.f["rate"][15:25] = 4e-4
        x = F.futures(self.m, self.f, [self.at])[0]
        self.assertAlmostEqual(x[0], np.log(1.2), 12)
        self.assertAlmostEqual(x[1], np.log(1.2), 12)
        self.assertAlmostEqual(x[2], 4e-4, 12)
        self.assertAlmostEqual(x[3], 0., 12)
        self.assertAlmostEqual(x[5], np.log(1.1), 12)

    def test_a_row_is_known_five_minutes_after_its_stamp(self):
        i = np.searchsorted(self.m["t"], self.at)
        a = F.futures(self.m, self.f, [self.at])
        self.m["oi"][i:] = 500.                                          # the row stamped exactly at the fill
        self.f["rate"][np.searchsorted(self.f["t"], self.at):] = 9.
        np.testing.assert_array_equal(a, F.futures(self.m, self.f, [self.at]))
        self.m["oi"][i - 1] = 500.                                       # stamped 5 minutes before: known
        self.assertNotEqual(a[0][0], F.futures(self.m, self.f, [self.at])[0][0])

    def test_stale_or_missing_is_nan(self):
        k = self.m["t"] < self.at - 14 * 3_600_000
        m = {a: v[k] for a, v in self.m.items()}
        x = F.futures(m, None, [self.at])[0]
        self.assertTrue(np.isnan(x).all())


class Judge(unittest.TestCase):
    def data(self, effect, seed=1, n=6000):
        g = np.random.default_rng(seed)
        X = g.normal(size=(n, 6))
        t = np.sort(g.integers(E.ms("2021-12-01"), E.ms("2026-01-01"), n))
        net = effect * X[:, 0] + g.normal(0, .12, n)
        rows = [dict(coin="A", t=int(t[i]), net=float(net[i]), days=5., sd=float(g.uniform(.02, .08)), known=True, early=bool(g.random() < .15),
                     ahead=float(g.random() * .5)) for i in range(n)]
        return X, rows

    def test_a_planted_effect_passes_and_noise_does_not(self):
        X, r = self.data(.04)
        v = E.judge(X, r, boot=2000)
        self.assertTrue(v["checks"]["selected_vs_rest"] and v["checks"]["vs_random_same_month_and_volatility"])
        X, r = self.data(0.)
        v = E.judge(X, r, boot=2000)
        self.assertEqual(v["verdict"], "NOT_PASSED")

    def test_training_never_sees_2024(self):
        X, r = self.data(.04)
        a = E.fit(X, r)
        for q in r:
            if q["t"] + q["days"] * 86_400_000 >= E.ms("2024-01-01"):
                q["net"] = 99.
        b = E.fit(X, r)
        np.testing.assert_array_equal(a["w"], b["w"])
        self.assertEqual(a["cut"], b["cut"])

    def test_signals_without_any_feature_are_outside_both_arms(self):
        X, r = self.data(.04)
        X[::3] = np.nan
        v = E.judge(X, r, boot=500)
        self.assertLess(v["n_test"], .7 * sum(q["t"] >= E.ms("2024-01-01") for q in r))

    def test_too_few(self):
        X, r = self.data(.04, n=900)
        self.assertEqual(E.judge(X, r, boot=200)["verdict"], "TOO_FEW")


if __name__ == "__main__":
    unittest.main()
