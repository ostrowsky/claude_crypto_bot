"""IMOM tests, written from imom-intraday-momentum-1210-spec.md §9 before the code."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import imom as I  # noqa: E402

H = 3_600_000
M15 = 900_000
D0 = 1_700_006_400_000 - (1_700_006_400_000 % 86_400_000)   # some UTC midnight


def make_bars(n_days=3, start=D0 - 86_400_000, price=lambda k: 100.0 + 0.01 * k):
    t = np.arange(start, start + n_days * 86_400_000, M15, dtype=np.int64)
    c = np.array([price(k) for k in range(len(t))], dtype=float)
    return I.Bars(t, c.copy(), c.copy(), c.copy(), c.copy())


def empty_funding():
    return {"t": np.array([], dtype=np.int64), "rate": np.array([]), "mark": np.array([])}


class TestPrices(unittest.TestCase):
    def test_price_at_is_close_of_bar_ending_at_x(self):
        b = make_bars()
        k = int(np.where(b.t == D0 + 23 * H - M15)[0][0])
        self.assertEqual(I.price_at(b, D0 + 23 * H), b.c[k])

    def test_missing_bar_none(self):
        b = make_bars()
        keep = b.t != D0 + 23 * H - M15
        b2 = I.Bars(b.t[keep], b.o[keep], b.h[keep], b.l[keep], b.c[keep])
        self.assertIsNone(I.price_at(b2, D0 + 23 * H))


class TestWindows(unittest.TestCase):
    def test_signal_windows(self):
        b = make_bars()
        s = I.signal(b, D0, (0, 0.5))
        self.assertAlmostEqual(s, I.price_at(b, D0 + H // 2) / I.price_at(b, D0) - 1)
        s = I.signal(b, D0, (-10, 12))
        self.assertAlmostEqual(s, I.price_at(b, D0 + 12 * H) / I.price_at(b, D0 - 10 * H) - 1)

    def test_candidates_frozen(self):
        c = I.candidates()
        self.assertEqual(len(c), 8)
        got = {x.name: (x.s, x.h, x.thr) for x in c}
        self.assertEqual(got, {
            "O30_LAST1": ((0, 0.5), (23, 24), False), "HALF_LAST1": ((0, 12), (23, 24), False),
            "L22_LAST1": ((1, 23), (23, 24), False), "O30_PM": ((0, 0.5), (12, 24), False),
            "HALF_PM": ((0, 12), (12, 24), False), "L22_PM": ((-10, 12), (12, 24), False),
            "L22_LAST1_T": ((1, 23), (23, 24), True), "O30_PM_T": ((0, 0.5), (12, 24), True)})


class TestSign(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(I.direction(0.01), 1)
        self.assertEqual(I.direction(-0.01), -1)
        self.assertEqual(I.direction(0.0), 0)
        self.assertEqual(I.direction(None), 0)


class TestThreshold(unittest.TestCase):
    def test_past_only_and_min_history(self):
        rng = np.random.default_rng(1)
        s = list(rng.normal(0, 1, 100))
        thr = I.thresholds(s, 60)
        self.assertTrue(all(x is None for x in thr[:60]))
        self.assertAlmostEqual(thr[60], float(np.median(np.abs(s[:60]))))
        s2 = s[:70] + [99.0] * 30
        self.assertEqual(I.thresholds(s2, 60)[70], thr[70])

    def test_none_days_skipped(self):
        s = [None] + [1.0] * 60 + [2.0]
        thr = I.thresholds(s, 60)
        self.assertIsNone(thr[60])
        self.assertEqual(thr[61], 1.0)


class TestCosts(unittest.TestCase):
    def test_round_trip(self):
        self.assertAlmostEqual(2 * (I.TAKER.fee + I.TAKER.slip) * 1e4, 10.02, places=6)
        self.assertAlmostEqual(2 * (I.MAKER.fee + I.MAKER.slip) * 1e4, 4.0, places=6)

    def test_net(self):
        b = make_bars()
        tr = I.leg_trade(b, empty_funding(), D0, I.Cand("x", (0, 12), (23, 24), False), None, I.TAKER)
        p_in, p_out = I.price_at(b, D0 + 23 * H), I.price_at(b, D0 + 24 * H)
        self.assertEqual(tr["dir"], 1)
        self.assertAlmostEqual(tr["gross"], p_out / p_in - 1)
        self.assertAlmostEqual(tr["net"], p_out / p_in - 1 - 2 * (I.TAKER.fee + I.TAKER.slip))


class TestFunding(unittest.TestCase):
    def test_strictly_inside(self):
        f = {"t": np.array([D0 + 16 * H, D0 + 24 * H, D0 + 12 * H]), "rate": np.array([0.001, 0.5, 0.5]),
             "mark": np.array([110.0, 100.0, 100.0])}
        self.assertAlmostEqual(I.funding_pnl(1, f, D0 + 12 * H, D0 + 24 * H, 100.0), -0.001 * 1.1)
        self.assertAlmostEqual(I.funding_pnl(-1, f, D0 + 12 * H, D0 + 24 * H, 100.0), 0.001 * 1.1)
        self.assertEqual(I.funding_pnl(1, f, D0 + 23 * H, D0 + 24 * H, 100.0), 0.0)


class TestLiquidation(unittest.TestCase):
    def test_short(self):
        self.assertTrue(I.liquidated(-1, 100.0, 199.7, 90.0))
        self.assertFalse(I.liquidated(-1, 100.0, 199.0, 90.0))
        self.assertTrue(I.liquidated(1, 100.0, 110.0, 0.3))
        self.assertFalse(I.liquidated(1, 100.0, 110.0, 1.0))

    def test_leg_loses_all(self):
        b = make_bars(price=lambda k: 100.0)
        k = int(np.where(b.t == D0 + 23 * H)[0][0])
        b.h[k] = 300.0
        b.c[:] = 100.0
        # signal down: make 00:00 -> 12:00 negative
        k0 = int(np.where(b.t == D0 + 12 * H - M15)[0][0])
        b.c[k0] = 99.0
        tr = I.leg_trade(b, empty_funding(), D0, I.Cand("x", (0, 12), (23, 24), False), None, I.TAKER)
        self.assertEqual(tr["dir"], -1)
        self.assertTrue(tr["liq"])
        self.assertAlmostEqual(tr["net"], -1.0 - (I.TAKER.fee + I.TAKER.slip))


class TestPortfolio(unittest.TestCase):
    def test_mean_of_legs(self):
        a = np.array([0.01, 0.0, -0.02])
        b = np.array([0.03, 0.01, 0.0])
        self.assertTrue(np.allclose(I.portfolio([a, b]), [0.02, 0.005, -0.01]))


class TestNoLookahead(unittest.TestCase):
    def test_future_prices_do_not_change_day(self):
        cand = I.Cand("x", (0, 12), (23, 24), False)
        b = make_bars()
        tr = I.leg_trade(b, empty_funding(), D0, cand, None, I.TAKER)
        b2 = make_bars()
        b2.c[b2.t >= D0 + 24 * H] *= 3
        b2.h[b2.t >= D0 + 24 * H] *= 3
        tr2 = I.leg_trade(b2, empty_funding(), D0, cand, None, I.TAKER)
        self.assertEqual(tr, tr2)

    def test_signal_ignores_prices_after_entry(self):
        b = make_bars()
        s = I.signal(b, D0, (1, 23))
        b.c[b.t >= D0 + 23 * H] *= 0.5
        self.assertEqual(I.signal(b, D0, (1, 23)), s)


class TestLoader(unittest.TestCase):
    def test_truncates_test_window(self):
        t = np.array([I.T_TEST - M15, I.T_TEST, I.T_TEST + M15], dtype=np.int64)
        z = {"t": t, "o": np.ones(3), "h": np.ones(3), "l": np.ones(3), "c": np.ones(3), "v": np.ones(3)}
        b = I.bars_from(z)
        self.assertEqual(len(b.t), 1)
        f = I.funding_from({"t": t, "rate": np.ones(3), "mark": np.ones(3)})
        self.assertEqual(len(f["t"]), 1)
        self.assertTrue((b.t < I.T_TEST).all())


class TestRandomSign(unittest.TestCase):
    def test_deterministic_same_schedule(self):
        rng = np.random.default_rng(3)
        n = 50
        traded = rng.random(n) < 0.7
        nl = np.where(traded, rng.normal(0, 0.01, n), 0.0)
        ns = np.where(traded, -nl - 0.001, 0.0)
        leg = {"traded": traded, "net_long": nl, "net_short": ns}
        r1 = I.random_sign_means([leg, leg], seeds=20)
        r2 = I.random_sign_means([leg, leg], seeds=20)
        self.assertTrue(np.array_equal(r1, r2))
        self.assertEqual(len(r1), 20)
        one = I.random_sign_daily([leg], seed=5)
        self.assertTrue((one[~traded] == 0).all())
        self.assertTrue(np.all((one[traded] == nl[traded]) | (one[traded] == ns[traded])))


class TestOOS(unittest.TestCase):
    def test_past_only(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=400)
        y = 0.5 * x + rng.normal(size=400)
        p = I.oos_predictions(x, y, 250)
        y2 = y.copy()
        y2[300:] = 1000.0
        p2 = I.oos_predictions(x, y2, 250)
        self.assertTrue(np.isnan(p[:250]).all())
        self.assertTrue(np.allclose(p[250:301], p2[250:301]))
        self.assertGreater(I.oos_r2(x, y, 250), 0.0)


class TestVerdict(unittest.TestCase):
    base = {"lo_adj": 0.001, "R": 0.01, "rand_p95": 0.005, "pbo": 0.3, "years_pos": 2}

    def test_pass(self):
        self.assertEqual(I.verdict(self.base)["verdict"], "PASS")

    def test_each_condition_fails(self):
        for k, v in (("lo_adj", -0.001), ("rand_p95", 0.02), ("pbo", 0.5), ("years_pos", 1)):
            self.assertEqual(I.verdict({**self.base, k: v})["verdict"], "STOP", k)


class TestRunnerWindow(unittest.TestCase):
    """Added with the code commit (the hook wants a staged test); checks the runner's frozen window, not a result."""

    def test_train_days_only(self):
        import experiment_imom as E
        days = E._days(*I.TRAIN)
        self.assertEqual(len(days), 1037)
        self.assertLess(days[-1] + I.DAY_MS, I.T_TEST + 1)
        self.assertEqual(E.K, len(I.candidates()))


class TestFundingNanMark(unittest.TestCase):
    """Reproduces the run-1 defect: the funding store has mark = NaN before 2023-10-30 (API gave ""); the payment
    must then use the entry notional (mark / p_in = 1), not turn the day into NaN."""

    def test_nan_mark_uses_entry_notional(self):
        f = {"t": np.array([D0 + 16 * H]), "rate": np.array([0.001]), "mark": np.array([np.nan])}
        self.assertAlmostEqual(I.funding_pnl(1, f, D0 + 12 * H, D0 + 24 * H, 100.0), -0.001)
        self.assertAlmostEqual(I.funding_pnl(-1, f, D0 + 12 * H, D0 + 24 * H, 100.0), 0.001)


if __name__ == "__main__":
    unittest.main()
