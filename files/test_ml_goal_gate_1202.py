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
        self.assertIs(config.ML_GOAL_GATE_ENABLED, False)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
