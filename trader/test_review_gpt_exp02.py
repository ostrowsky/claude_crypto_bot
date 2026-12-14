"""Tests for review_gpt_exp02 (spec docs/specs/features/gpt-exp02-phase-review-1214-spec.md), written before the code."""
import unittest

import numpy as np

import review_gpt_exp02 as R


class TestBootstrap(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(R.verdict(0.1, 2.0), "SHOWN")
        self.assertEqual(R.verdict(-2.0, -0.1), "NEGATIVE")
        self.assertEqual(R.verdict(-0.1, 0.1), "NOT_SHOWN")
        self.assertEqual(R.verdict(0.0, 1.0), "NOT_SHOWN")   # strictly above zero

    def test_ci_contains_mean_and_is_deterministic(self):
        x = np.random.default_rng(1).normal(0.5, 1.0, 120)
        a = R.boot_mean(x, block=4, draws=999, seed=27011)
        b = R.boot_mean(x, block=4, draws=999, seed=27011)
        self.assertEqual(a, b)
        self.assertLess(a["lo"], a["mean"])
        self.assertGreater(a["hi"], a["mean"])
        self.assertAlmostEqual(a["mean"], float(np.mean(x)))
        self.assertEqual(a["n"], 120)

    def test_constant_series_has_zero_width(self):
        a = R.boot_mean([2.0] * 30, block=4, draws=199, seed=1)
        self.assertAlmostEqual(a["lo"], 2.0)
        self.assertAlmostEqual(a["hi"], 2.0)

    def test_circular_indices_wrap(self):
        idx = R.circular_indices(5, block=3, rng=np.random.default_rng(0))
        self.assertEqual(len(idx), 5)
        self.assertTrue(all(0 <= i < 5 for i in idx))


class TestPhaseMatrix(unittest.TestCase):
    ROWS = [
        # case, block, base, h09
        ("time-0-1", 0, "1", "2"), ("time-1-1", 0, "3", "4"), ("time-0-1", 1, "", "1"),
        ("time-1-1", 1, "5", "6"), ("time-0-2", 0, "9", "9"),
    ]

    def rows(self):
        return [{"case": c, "block": str(b), "base": x, "h09": y} for c, b, x, y in self.ROWS]

    def test_parse_case(self):
        self.assertEqual(R.parse_case("time-3-6"), (3, 6))

    def test_mean_over_phases_only_complete_blocks(self):
        m = R.cell_means(self.rows(), phases=(0, 1), delays=(1,))
        # block 1 has an unknown Clean35 at phase 0 -> dropped for both policies (one common set)
        self.assertEqual(sorted(m), [0])
        self.assertAlmostEqual(m[0]["base"], 2.0)
        self.assertAlmostEqual(m[0]["h09"], 3.0)
        self.assertAlmostEqual(m[0]["p0_base"], 1.0)

    def test_block_missing_a_cell_is_dropped(self):
        # block 1 lacks phase 0 / delay 2 entirely -> not complete for phases (0,1) x delays (1,2)
        rows = self.rows() + [{"case": "time-1-2", "block": "0", "base": "1", "h09": "1"}]
        m = R.cell_means(rows, phases=(0, 1), delays=(1, 2))
        self.assertEqual(sorted(m), [0])
        self.assertAlmostEqual(m[0]["rest_base"], 2.0)   # phase 1: delay 1 = 3, delay 2 = 1

    def test_delay_filter(self):
        m = R.cell_means(self.rows(), phases=(0,), delays=(2,))
        self.assertAlmostEqual(m[0]["base"], 9.0)


class TestLeveraged(unittest.TestCase):
    U = {"BTCUPUSDT", "BTCDOWNUSDT", "JUPUSDT", "SYRUPUSDT", "ETHBULLUSDT", "ETHBEARUSDT",
         "UPUSDT", "DOWNUSDT", "BTCUSDT", "SUPERUSDT"}

    def test_pairs_and_exceptions(self):
        self.assertTrue(R.is_leveraged("BTCUPUSDT", self.U))
        self.assertTrue(R.is_leveraged("BTCDOWNUSDT", self.U))
        self.assertTrue(R.is_leveraged("ETHBEARUSDT", self.U))
        self.assertTrue(R.is_leveraged("UPUSDT", self.U))         # empty root
        self.assertFalse(R.is_leveraged("JUPUSDT", self.U))
        self.assertFalse(R.is_leveraged("SYRUPUSDT", self.U))
        self.assertFalse(R.is_leveraged("SUPERUSDT", self.U))
        self.assertFalse(R.is_leveraged("BTCUSDT", self.U))


class TestFactors(unittest.TestCase):
    def test_slot_time(self):
        self.assertEqual(R.slot_time(1440), 1572566400)
        self.assertEqual(R.slot_time(1441), 1572566400 + 1800)

    def test_daily_needs_all_eight_slots(self):
        day0 = 1572566400  # 2019-11-01 00:00 UTC
        slots = {day0 + 3 * 3600 * k: 0.01 for k in range(1, 9)}
        d = R.daily_returns(slots)
        self.assertAlmostEqual(d["2019-11-01"], (1.01 ** 8 - 1) * 100)
        del slots[day0 + 3 * 3600 * 4]
        self.assertNotIn("2019-11-01", R.daily_returns(slots))

    def test_daily_ignores_off_grid_slots(self):
        day0 = 1572566400
        slots = {day0 + 3 * 3600 * k: 0.0 for k in range(1, 9)}
        slots[day0 + 1800] = 0.5           # a 30-min slot that is not a 3 h boundary
        self.assertAlmostEqual(R.daily_returns(slots)["2019-11-01"], 0.0)

    def test_btc_daily(self):
        day0_ms = 1572566400 * 1000
        rows = np.array([[day0_ms - 300000, 100.0], [day0_ms + 86400000 - 300000, 110.0]])
        self.assertAlmostEqual(R.btc_daily(rows)["2019-11-01"], 10.0)


class TestRegression(unittest.TestCase):
    def test_ols_recovers_coefficients(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(400, 2))
        y = 0.2 + 1.5 * X[:, 0] - 0.5 * X[:, 1]
        c = R.ols(y, X)
        self.assertAlmostEqual(c[0], 0.2, places=6)
        self.assertAlmostEqual(c[1], 1.5, places=6)
        self.assertAlmostEqual(c[2], -0.5, places=6)

    def test_boot_ols_shapes(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(200, 2))
        y = 0.1 + X[:, 0] + rng.normal(0, 0.1, 200)
        r = R.boot_ols(y, X, block=20, draws=199, seed=27011)
        self.assertEqual(len(r["coef"]), 3)
        self.assertLess(r["lo"][1], 1.0)
        self.assertGreater(r["hi"][1], 1.0)


class TestEquityAndCosts(unittest.TestCase):
    def test_equity_diffs_start_at_100(self):
        self.assertEqual(R.equity_diffs([101.0, 100.5]), [1.0, -0.5])

    def test_extra_cost(self):
        orders = [{"fills": [[0, 2.0, 10.0, 0.0, 0], [5, 3.0, -10.0, 0.0, 0]]}]
        # notional 20 + 30 = 50; (44 - 22) / 2 / 1e4 * 50 = 0.055
        self.assertAlmostEqual(R.extra_cost(orders, 44), 0.055)
        self.assertAlmostEqual(R.extra_cost(orders, 22), 0.0)


if __name__ == "__main__":
    unittest.main()
