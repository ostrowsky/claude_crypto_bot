"""ML gate on the GOAL-label model behind a flag (ml-goal-gate-1202-spec.md §4), written before the code."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import botlog
import config

ROOT = Path(__file__).resolve().parent.parent
D = datetime(2026, 11, 20, tzinfo=timezone.utc)


def row(day_offset, hour, score, live):
    return {"dec": D + timedelta(days=day_offset, hours=hour), "goal_score": score, "live_pass": live}


def week(n_per_day=60, share=0.25, days=7, null_every=0):
    """n_per_day rows on each of `days` days before D; scores 1..n per day; the old rule passes `share` of them."""
    out = []
    for d in range(-days, 0):
        for k in range(n_per_day):
            score = None if null_every and k % null_every == 0 else float(k + 1)
            out.append(row(d, k % 24, score, k < share * n_per_day))
    return out


def _g():
    import ml_goal_gate
    return ml_goal_gate


class TestFloor(unittest.TestCase):
    def test_floor_at_the_old_rules_share(self):
        G = _g()
        rows = week(n_per_day=60, share=0.25)                       # 420 rows, 105 old-rule passes
        f = G.compute_gate_floor(rows, "2026-11-20", window_days=7, min_rows=300)
        self.assertEqual(f["n_rows"], 420)
        self.assertAlmostEqual(f["share"], 0.25)
        ranked = sorted((r["goal_score"] for r in rows), reverse=True)
        self.assertEqual(f["floor"], ranked[105 - 1])                 # rank round(s*n)
        self.assertEqual((f["from"], f["to"]), ("2026-11-13", "2026-11-19"))

    def test_decision_day_and_later_are_not_used(self):
        G = _g()
        rows = week(n_per_day=60, share=0.25)
        a = G.compute_gate_floor(rows, "2026-11-20", window_days=7, min_rows=300)
        rows2 = rows + [row(0, 3, 9999.0, True) for _ in range(500)] + [row(1, 3, 9999.0, True) for _ in range(500)]
        b = G.compute_gate_floor(rows2, "2026-11-20", window_days=7, min_rows=300)
        self.assertEqual(a, b)
        old = [row(-9, 3, 9999.0, True) for _ in range(500)]          # before the window
        self.assertEqual(G.compute_gate_floor(rows + old, "2026-11-20", window_days=7, min_rows=300), a)

    def test_nulls_are_counted_not_ranked(self):
        G = _g()
        rows = week(n_per_day=60, share=0.5, null_every=4)            # every 4th row has no score
        f = G.compute_gate_floor(rows, "2026-11-20", window_days=7, min_rows=300)
        n = len(rows)
        ranked = sorted((r["goal_score"] for r in rows if r["goal_score"] is not None), reverse=True)
        self.assertEqual(f["n_rows"], n)
        self.assertEqual(f["floor"], ranked[int(round(0.5 * n)) - 1])

    def test_too_few_rows_gives_no_floor(self):
        G = _g()
        self.assertIsNone(G.compute_gate_floor(week(n_per_day=40), "2026-11-20", window_days=7, min_rows=300))
        self.assertIsNone(G.compute_gate_floor([], "2026-11-20", window_days=7, min_rows=300))


class TestFloorFile(unittest.TestCase):
    def test_write_then_read_and_age(self):
        G = _g()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "floor.json"
            info = {"floor": 0.0123, "share": 0.3, "n_rows": 900, "from": "2026-11-13", "to": "2026-11-19",
                    "computed_at": "2026-11-20T01:00:00+00:00", "model_trained_at": "2026-11-20T00:55:00+00:00"}
            G.write_floor(info, p)
            self.assertFalse(any(x.name.endswith(".part") for x in Path(d).iterdir()))
            got = G.read_floor(p, now=datetime(2026, 11, 20, 12, tzinfo=timezone.utc), max_age_h=36)
            self.assertEqual(got["floor"], 0.0123)
            self.assertIsNone(G.read_floor(p, now=datetime(2026, 11, 21, 13, 1, tzinfo=timezone.utc), max_age_h=36))
            self.assertIsNone(G.read_floor(Path(d) / "none.json", now=D, max_age_h=36))
            p.write_text("{not json", encoding="utf-8")
            self.assertIsNone(G.read_floor(p, now=D, max_age_h=36))


class TestDecision(unittest.TestCase):
    FLOOR = {"floor": 0.02, "computed_at": "2026-11-20T01:00:00+00:00"}
    NOW = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)

    def dec(self, **kw):
        G = _g()
        a = dict(goal_score=0.03, floor_info=self.FLOOR, ml_proba=0.10, ml_min=0.15, ml_max=1.01, enabled=True,
                 now=self.NOW, max_age_h=36)
        a.update(kw)
        return G.gate_decision(**a)

    def test_flag_off_is_the_old_rule(self):
        self.assertEqual(self.dec(enabled=False), (False, "ml", None))
        self.assertEqual(self.dec(enabled=False, ml_proba=0.20), (True, "ml", None))

    def test_flag_on_decides_by_the_goal_floor(self):
        self.assertEqual(self.dec(), (True, "goal", 0.02))                       # old rule would block
        self.assertEqual(self.dec(goal_score=0.01, ml_proba=0.5), (False, "goal", 0.02))
        self.assertEqual(self.dec(goal_score=0.02), (True, "goal", 0.02))         # score == floor passes

    def test_no_score_or_stale_floor_falls_back_to_the_old_rule(self):
        self.assertEqual(self.dec(goal_score=None), (False, "ml_fallback", None))
        self.assertEqual(self.dec(goal_score=None, ml_proba=0.5), (True, "ml_fallback", None))
        stale = {"floor": 0.02, "computed_at": "2026-11-18T01:00:00+00:00"}
        self.assertEqual(self.dec(floor_info=stale), (False, "ml_fallback", None))
        self.assertEqual(self.dec(floor_info=None, ml_proba=0.5), (True, "ml_fallback", None))


class TestBotlog(unittest.TestCase):
    def test_new_fields_and_old_ones_kept(self):
        got = []
        with mock.patch.object(botlog, "_write", side_effect=got.append):
            botlog.log_ml_goal_shadow("ICPUSDT", "15m", 1760187600000, "trend", 3.1, 0.03, 0.10, 0.15, 1.01,
                                      False, "2026-11-20T00:55:00Z", goal_floor=0.02, gate_source="goal",
                                      gate_pass=True)
            botlog.log_ml_goal_shadow("ICPUSDT", "15m", 1760187600000, "trend", 3.1, 0.03, 0.10, 0.15, 1.01,
                                      False, "2026-11-20T00:55:00Z")
        e = got[0]
        for k in ("sym", "tf", "bar_ts", "mode", "price", "goal_score", "ml_proba", "ml_min", "ml_max",
                  "live_pass", "model_trained_at"):
            self.assertIn(k, e)
        self.assertEqual((e["goal_floor"], e["gate_source"], e["gate_pass"]), (0.02, "goal", True))
        self.assertIs(e["live_pass"], False)                                     # still the OLD rule's decision
        self.assertEqual((got[1]["gate_source"], got[1]["gate_pass"]), (None, None))


class TestNightly(unittest.TestCase):
    def test_main_writes_the_floor_after_training(self):
        import ml_goal_shadow as S
        G = _g()
        written = []
        with mock.patch.object(config, "ML_GOAL_SHADOW_ENABLED", True), \
                mock.patch.object(S, "train", return_value={"trained_at": "2026-11-20T00:55:00+00:00"}), \
                mock.patch.object(G, "load_rows", return_value=week(n_per_day=60, share=0.25)), \
                mock.patch.object(G, "write_floor", side_effect=lambda info, path=None: written.append(info)), \
                mock.patch.object(G, "utc_now", return_value=datetime(2026, 11, 20, 1, tzinfo=timezone.utc)):
            self.assertEqual(S.main(), 0)
        self.assertEqual(len(written), 1)
        self.assertEqual(written[0]["n_rows"], 420)
        self.assertEqual(written[0]["model_trained_at"], "2026-11-20T00:55:00+00:00")


class TestConfigAndWiring(unittest.TestCase):
    def test_defaults(self):
        self.assertIs(config.ML_GOAL_GATE_ENABLED, True)                         # operator switched on 2026-12-03
        self.assertEqual((config.ML_GOAL_GATE_WINDOW_DAYS, config.ML_GOAL_GATE_MIN_ROWS,
                          config.ML_GOAL_GATE_FLOOR_MAX_AGE_H), (7, 300, 36))

    def test_monitor_log_keeps_live_pass_as_the_old_rule(self):
        import numpy as np
        import monitor
        got = []
        data = {"t": np.array([1764000000000], dtype=np.int64), "c": np.array([3.1])}
        with mock.patch.object(botlog, "_write", side_effect=got.append):
            # old rule blocks (0.10 < 0.15), the goal gate passes
            monitor._ml_goal_shadow_log("ICPUSDT", "15m", "trend", data, 0, 0.03, 0.10, 0.15, 1.01,
                                        0.02, "goal", True)
        e = got[0]
        self.assertIs(e["live_pass"], False)
        self.assertEqual((e["goal_score"], e["goal_floor"], e["gate_source"], e["gate_pass"]), (0.03, 0.02, "goal", True))

    def test_monitor_decides_through_the_gate(self):
        mon = (ROOT / "files" / "monitor.py").read_text(encoding="utf-8")
        self.assertIn("gate_decision", mon)
        self.assertIn('"ml_goal_gate"', mon)


def gev(k, gate_source, gate_pass, live_pass, score=0.01, day=0):
    t = D + timedelta(days=day, minutes=15 * k)
    return {"event": "ml_goal_shadow", "sym": f"S{k}USDT", "tf": "15m", "bar_ts": int(t.timestamp() * 1000),
            "mode": "trend", "goal_score": score, "live_pass": live_pass, "gate_source": gate_source,
            "gate_pass": gate_pass, "model_trained_at": "2026-11-20T00:55:00+00:00", "_dt": t + timedelta(minutes=20)}


def grow(day, src="goal", gate=True, old=True, score=0.01):
    return {"dec": D + timedelta(days=day, hours=1), "goal_score": score, "live_pass": gate, "old_pass": old,
            "gate_source": src}


class TestGateReadout(unittest.TestCase):
    def test_gate_rows_swap_the_roles(self):
        import readouts as R
        evs = [gev(0, "goal", True, False), gev(1, "ml_fallback", False, False), gev(2, None, None, True),
               gev(0, "goal", True, False)]                                       # a duplicate bar
        rows = R.gate_rows(evs)
        self.assertEqual(len(rows), 2)                                           # no gate_source: flag was off
        self.assertEqual([(x["live_pass"], x["old_pass"], x["gate_source"]) for x in rows],
                         [(True, False, "goal"), (False, False, "ml_fallback")])
        self.assertEqual(rows[0]["dec"] - rows[0]["bo"], timedelta(minutes=15))

    def test_anomaly_conditions(self):
        import readouts as R
        clean = [grow(d) for d in range(7) for _ in range(20)]
        self.assertFalse(R.goal_gate_anomaly(clean, [], model_age_days=0.5))
        fb = [grow(d, src="ml_fallback" if (d in (2, 3) and k < 5) else "goal") for d in range(7) for k in range(20)]
        self.assertTrue(R.goal_gate_anomaly(fb, [], 0.5))                       # 25% fallback two days running
        fb1 = [grow(d, src="ml_fallback" if (d == 2 and k < 5) else "goal") for d in range(7) for k in range(20)]
        self.assertFalse(R.goal_gate_anomaly(fb1, [], 0.5))                     # one day only
        wide = [grow(d, gate=True, old=(k < 6)) for d in range(7) for k in range(20)]
        self.assertTrue(R.goal_gate_anomaly(wide, [], 0.5))                     # gate admits 20 vs 6: ratio 3.3
        nulls = [grow(d, score=None if k < 2 else 0.01) for d in range(7) for k in range(20)]
        self.assertTrue(R.goal_gate_anomaly(nulls, [], 0.5))                    # 10% null scores
        self.assertTrue(R.goal_gate_anomaly(clean, [], model_age_days=4.0))

    def test_readout_swaps_flips_and_judges(self):
        import readouts as R
        evs = [gev(k, "goal", k % 2 == 0, k < 3) for k in range(6)]
        seen = {}

        def fake_core(r, ctx, rows, alt, out):
            seen["rows"], seen["alt"] = rows, alt
            out.update(goal={"winner_days": 50, "entered_early_now": 9, "delta_pp": -2.0, "lo95": -3.5, "hi95": -0.5,
                             "days_lost": 1, "expected_gained": 0.3},
                       per_trade={"combined_minus_current_pp": -0.05, "lo95": -0.2, "hi95": 0.1, "current": 40},
                       _n_trades=30)
            return out
        reg = {"id": "ML-GOAL-GATE", "window_from": "2026-11-20", "due": "2026-12-30", "min_days": 28, "min_trades": 20}
        with mock.patch.object(R, "scan_events", return_value=evs), mock.patch.object(R, "_goal_vs_alt", side_effect=fake_core):
            out = R.readout_ml_goal_gate(reg, {"days": ["2026-11-20"], "now": D})
        self.assertEqual([x["live_pass"] for x in seen["rows"]], [True, False, True, False, True, False])
        self.assertEqual(seen["alt"], {0, 1, 2})                                 # the rows the old rule passed
        g, t = out["goal"], out["per_trade"]
        self.assertEqual((g["delta_pp"], g["lo95"], g["hi95"]), (2.0, 0.5, 3.5))
        self.assertEqual((t["goal_minus_old_pp"], t["lo95"], t["hi95"]), (0.05, -0.1, 0.2))
        self.assertEqual(out["old_minus_goal"]["goal"]["delta_pp"], -2.0)        # raw numbers kept beside
        self.assertEqual(out["_verdict"], "KEEP")
        self.assertIn("readout_ml_goal_gate", R.FNS)

    def test_registry_entry_exists_iff_the_flag_is_on(self):
        import readouts as R
        reg = [x for x in R.load_registry() if x.get("fn") == "readout_ml_goal_gate"]
        if not config.ML_GOAL_GATE_ENABLED:
            self.assertEqual(reg, [])                                            # spec §3: added at switch-on
            return
        self.assertEqual(len(reg), 1)
        e = reg[0]
        self.assertEqual((e["id"], e["flag"], e["min_days"], e["min_trades"]),
                         ("ML-GOAL-GATE", "ML_GOAL_GATE_ENABLED", 28, 20))
        self.assertEqual((e["window_from"], e["due"]), ("2026-12-04", "2027-01-01"))
        self.assertTrue(e["switched_on_utc"].startswith("2026-12-03"))
        for k in ("keep", "rollback", "otherwise", "anomaly"):
            self.assertIn(k, e["criteria"])
        self.assertIn("ML_GOAL_GATE_ENABLED = False", e["rollback"])             # rollback names the flag (TH-07)

    def test_shadow_readout_delegates_with_the_weekly_admission(self):
        import readouts as R
        seen = {}

        def fake_core(r, ctx, rows, alt, out):
            seen["alt"] = alt
            return out
        with mock.patch.object(R, "scan_events", return_value=[gev(0, None, None, True)]), \
                mock.patch.object(R, "goal_shadow_admit", return_value={7}), \
                mock.patch.object(R, "_goal_vs_alt", side_effect=fake_core):
            R.readout_ml_goal_shadow({"id": "ML-GOAL-SHADOW", "window_from": "2026-10-13"},
                                     {"days": ["2026-10-13"], "now": D})
        self.assertEqual(seen.get("alt"), {7})


if __name__ == "__main__":
    unittest.main(verbosity=2)
