"""corr_guard H1 swap / H2 confirmed cluster / H3 prune choice (corr-guard-swap-1126-spec.md).
Written from the spec before the backtest code."""
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _backtest_corr_guard_swap as X

ROOT = Path(__file__).resolve().parent.parent
T = datetime(2026, 11, 26, 0, 32, tzinfo=timezone.utc)


class TestPreRegistration(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.THRESHOLD, 0.65)
        self.assertEqual(X.H1_ARMS, ("H1a", "H1b"))
        self.assertEqual(X.H1_MARGIN, {"H1a": 0.0, "H1b": 0.02})
        self.assertEqual(X.H2_MIN_U, 0.01)
        self.assertEqual(X.H3_ARMS, ("H3a", "H3b"))
        self.assertEqual((X.CI_H1, X.CI_H2, X.CI_H3), (0.975, 0.95, 0.975))
        self.assertEqual((X.TAIL_TOL, X.MONTH_SHARE, X.MIN_UNITS, X.BOOT, X.SEED), (0.10, 2 / 3, 30, 2000, 1126))
        self.assertEqual((X.SINCE, X.END), ("2026-07-07", "2026-11-24"))
        self.assertEqual(X.RHO_1H_CLOSED, 47)
        self.assertEqual(X.VALIDITY_MIN, 0.70)

    def test_occupancy_default_is_the_pre_registered_replay(self):
        # median / none are post-hoc sensitivities added after the run (spec: Sensitivity)
        self.assertEqual(X.OCCUPANCY, "replay")
        self.assertEqual(X.RESULT.name, "CORR_SWAP_1126.json")

    def test_cap3_window(self):
        self.assertFalse(X.in_cap3_window(datetime(2026, 10, 16, 23, tzinfo=timezone.utc)))
        self.assertTrue(X.in_cap3_window(datetime(2026, 10, 17, 0, tzinfo=timezone.utc)))
        self.assertTrue(X.in_cap3_window(datetime(2026, 11, 17, 23, 59, tzinfo=timezone.utc)))
        self.assertFalse(X.in_cap3_window(datetime(2026, 11, 18, 0, tzinfo=timezone.utc)))

    def test_documented(self):
        txt = (ROOT / "docs/specs/features/corr-guard-swap-1126-spec.md").read_text(encoding="utf-8")
        self.assertIn("corr-guard-swap-1126", txt)
        self.assertIn("H1a", txt)
        self.assertIn("H3b", txt)


class TestCluster(unittest.TestCase):
    def test_rho_closes_take_47_closed_hours_plus_last_15m_close(self):
        h0 = T.replace(minute=0)                     # forming hour at t = 00:32
        bars1h = [(h0 - timedelta(hours=60 - i), 0, 0, 0, float(i + 1), 0) for i in range(61)]
        # the last element of bars1h opens at h0 (forming) and must be excluded
        closes = X.rho_closes(bars1h, T, last_close=999.0)
        self.assertEqual(len(closes), 48)
        self.assertEqual(closes[-1], 999.0)
        self.assertEqual(closes[-2], 60.0)          # bar that opened at h0 - 1h, closed at h0
        self.assertIsNone(X.rho_closes(bars1h[:10], T, last_close=1.0))

    def test_members_use_own_rho_and_threshold(self):
        rho = {("A", "B"): 0.70, ("A", "C"): 0.64, ("A", "D"): 0.65}
        f = lambda a, b: rho.get((a, b), rho.get((b, a)))
        self.assertEqual(sorted(X.members("A", ["B", "C", "D", "E"], f)), ["B", "D"])

    def test_single_linkage_is_transitive(self):
        rho = {("A", "B"): 0.9, ("B", "C"): 0.9, ("A", "C"): 0.1, ("C", "D"): 0.2}
        f = lambda a, b: rho.get((a, b), rho.get((b, a)))
        groups = X.single_linkage(["A", "B", "C", "D"], f)
        self.assertIn(sorted(["A", "B", "C"]), [sorted(g) for g in groups])
        self.assertIn(["D"], [sorted(g) for g in groups])

    def test_open_at_with_overlay(self):
        pos = {"A": [(T - timedelta(hours=2), T + timedelta(hours=1))],
               "B": [(T - timedelta(hours=5), T - timedelta(hours=1))]}
        self.assertEqual(X.open_at(T, pos, removed={}, added={}), {"A"})
        self.assertEqual(X.open_at(T, pos, removed={"A": T + timedelta(hours=1)}, added={}), set())
        self.assertEqual(X.open_at(T, pos, removed={}, added={"Z": T + timedelta(minutes=5)}), {"A", "Z"})
        self.assertEqual(X.open_at(T, pos, removed={}, added={"Z": T}), {"A"})


class TestRules(unittest.TestCase):
    def test_victim_is_lowest_u_below_entry(self):
        st = [{"sym": "A", "u": 0.01}, {"sym": "B", "u": -0.004}, {"sym": "C", "u": -0.02}]
        self.assertEqual(X.pick_victim(st)["sym"], "C")
        self.assertIsNone(X.pick_victim([{"sym": "A", "u": 0.0}, {"sym": "B", "u": 0.03}]))
        self.assertIsNone(X.pick_victim([]))

    def test_h1_margin(self):
        self.assertTrue(X.h1_swap("H1a", r_c=0.010, r_v=0.010))
        self.assertFalse(X.h1_swap("H1a", r_c=0.009, r_v=0.010))
        self.assertTrue(X.h1_swap("H1b", r_c=0.030, r_v=0.010))
        self.assertFalse(X.h1_swap("H1b", r_c=0.0299, r_v=0.010))
        self.assertFalse(X.h1_swap("H1a", r_c=None, r_v=0.0))

    def test_h2_admit(self):
        self.assertTrue(X.h2_admit(2, [0.01, 0.05]))
        self.assertFalse(X.h2_admit(2, [0.0099, 0.05]))
        self.assertFalse(X.h2_admit(3, [0.02, 0.02, 0.02]))
        self.assertFalse(X.h2_admit(2, []))
        self.assertFalse(X.h2_admit(None, [0.02, 0.02]))

    def test_h3_bypnl_pick(self):
        legs = [{"sym": "OLD", "u": 0.0189, "age": 20}, {"sym": "NEW", "u": -0.01, "age": 2},
                {"sym": "MID", "u": -0.005, "age": 5}, {"sym": "WIN", "u": 0.05, "age": 9}]
        self.assertEqual(X.prune_pick_bypnl(legs, min_bars=4, protect_pct=2.0)["sym"], "MID")
        self.assertIsNone(X.prune_pick_bypnl([{"sym": "W", "u": 0.03, "age": 9}], min_bars=4, protect_pct=2.0))

    def test_truncate(self):
        self.assertAlmostEqual(X.truncate_pnl(100.0, 101.89), 1.89)


class TestDecision(unittest.TestCase):
    def test_within(self):
        self.assertTrue(X.within(-105.0, -100.0))
        self.assertFalse(X.within(-111.0, -100.0))
        self.assertTrue(X.within(4.6, 5.0))           # a positive current worst day: bound is cur - 10%|cur|
        self.assertFalse(X.within(4.4, 5.0))

    def test_month_share(self):
        cur = {"2026-07-01": [-10.0], "2026-07-02": [1.0], "2026-08-01": [-10.0], "2026-09-01": [-10.0]}
        new = {"2026-07-01": [-10.5], "2026-07-02": [1.0], "2026-08-01": [-12.0], "2026-09-01": [-10.0]}
        self.assertAlmostEqual(X.month_tail_share(cur, new), 2 / 3)

    def test_verdict(self):
        ok = dict(dd_cur=-100, dd_new=-105, worst_cur=-90, worst_new=-95, month_share=0.8, n_units=40)
        self.assertEqual(X.verdict(1.0, 0.2, -0.05, **ok), "supported")
        self.assertEqual(X.verdict(1.0, -0.1, -0.05, **ok), "inconclusive")
        self.assertEqual(X.verdict(0.0, -0.5, 0.0, **ok), "refuted")
        self.assertEqual(X.verdict(1.0, 0.2, -0.2, **ok), "refuted")
        self.assertEqual(X.verdict(1.0, 0.2, -0.05, **dict(ok, dd_new=-115)), "refuted")
        self.assertEqual(X.verdict(1.0, 0.2, -0.05, **dict(ok, worst_new=-100)), "refuted")
        self.assertEqual(X.verdict(1.0, 0.2, -0.05, **dict(ok, month_share=0.5)), "refuted")
        self.assertEqual(X.verdict(1.0, 0.2, -0.05, **dict(ok, n_units=29)), "inconclusive")
        self.assertEqual(X.verdict(0.3, 0.1, -0.05, **ok), "inconclusive")

    def test_relaxed_match(self):
        ev = [{"sym": "A", "tf": "15m", "_dt": T - timedelta(minutes=20)},
              {"sym": "A", "tf": "1h", "_dt": T - timedelta(minutes=5)}]
        self.assertTrue(X.is_relaxed("A", "15m", T, ev))
        self.assertFalse(X.is_relaxed("A", "15m", T + timedelta(minutes=15), ev))
        self.assertFalse(X.is_relaxed("B", "15m", T, ev))


if __name__ == "__main__":
    unittest.main(verbosity=2)
