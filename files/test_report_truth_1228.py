"""Tests of docs/specs/features/report-truth-1228-spec.md."""
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import block_reasons
import bot_health_report as H
import incident_analyst as IA
import model_health as MH
import pipeline_lib as PL
import pipeline_notify as PN
import portfolio_alpha as PA
import readouts as RO
import trend_signals as TS

UTC = timezone.utc


class Fees(unittest.TestCase):
    def test_net_return_is_lower_by_the_fee_of_every_trade(self):
        t = [{"day": "2026-12-01", "pnl_pct": 1.0}] * 10
        self.assertAlmostEqual(PA.bot_return_pct(t, slots=10)[0], 1.0)
        self.assertAlmostEqual(PA.bot_return_pct(t, slots=10, fee_pct=.2)[0], .8)

    def test_scorecard_value_is_net_and_says_so(self):
        res = {"available": True, "alpha_vs_buy_and_hold_pct": 5., "alpha_net_pct": -8., "bot_net_pct": -23.9, "buy_and_hold_net_pct": -15.9, "bot_return_pct": -10.9,
               "buy_and_hold_pct": -15.7, "n_trades": 3, "window": "w", "win_rate_pct": 1., "fee_pct": .2}
        with mock.patch.object(PA, "compute", return_value=res):
            a = H._portfolio_alpha_entry()
        self.assertEqual((a["value"], a["bot_return_pct"], a["bot_gross_pct"], a["fee_pct"]), (-8., -23.9, -10.9, .2))


class Names(unittest.TestCase):
    E = {"signal_type": "ml_proba_zone", "reason_code": "ml_goal_gate", "reason": "ML goal score 0.0023 below floor 0.0059"}

    def test_the_gate_that_decided_is_named(self):
        self.assertEqual(IA.gate_name(self.E), "ml_goal_gate")
        self.assertEqual(block_reasons.normalize_block_reason(self.E["reason"], self.E["signal_type"]), "ml_goal_gate")
        self.assertEqual(block_reasons.normalize_block_reason("ml_goal_gate"), "ml_goal_gate")
        self.assertEqual(block_reasons.normalize_block_reason("ml_zone"), "ml_proba_zone")


def rows(n_gate, n_old, day=date(2026, 12, 20)):
    d = datetime(day.year, day.month, day.day, tzinfo=UTC)
    return [{"dec": d, "live_pass": i < n_gate, "old_pass": i < n_old, "gate_source": "goal", "goal_score": .1} for i in range(100)]


class Anomalies(unittest.TestCase):
    def test_reason_is_given_exactly_when_there_is_an_anomaly(self):
        self.assertEqual(RO.goal_gate_reasons(rows(50, 45), [], 1), [])
        r = RO.goal_gate_reasons(rows(86, 50), [], 1)
        self.assertIn("1.72", r[0])
        self.assertTrue(RO.goal_gate_anomaly(rows(86, 50), [], 1))
        self.assertTrue(RO.goal_gate_reasons(rows(50, 45), [], 9))

    def test_block_never_prints_an_empty_reason(self):
        b = RO.render_block([{"id": "X", "status": "ANOMALY", "due": "d", "result": {}, "date": "t"}], "t")
        self.assertFalse(b.rstrip().endswith(":"), b)

    def test_admission_match_is_closed(self):
        r = {x["id"]: x for x in RO.load_registry()}["ML-ADMISSION-MATCH"]
        self.assertTrue(r["closed"]["date"] and r["closed"]["reason"])
        self.assertEqual(RO.status_of(r, {"_anomaly": True}, "2026-12-28"), "CLOSED")
        self.assertIn("CLOSED", RO.FINAL_STATUSES)


class GoalModel(unittest.TestCase):
    def test_auc_is_measured_inside_days(self):
        R, y = [], {}
        for d in range(10):
            for i in range(20):                               # the level differs between days, the order inside is perfect
                R.append({"sym": f"C{i}", "dec": datetime(2026, 12, 1 + d, 12, tzinfo=UTC), "goal_score": d + i / 100, "live_pass": i >= 10})
                y[(f"2026-12-{1 + d:02d}", f"C{i}")] = i >= 18
        q = MH.goal_quality(R, lambda r: y[(r["dec"].strftime("%Y-%m-%d"), r["sym"])])
        self.assertAlmostEqual(q["auc"], 1.0)
        self.assertEqual((q["days"], q["rows"], q["early"], q["early_admitted"]), (10, 200, 20, 20))
        self.assertAlmostEqual(q["base_rate"], .1)

    def test_too_little_is_said(self):
        self.assertIsNone(MH.goal_quality([], lambda r: True).get("auc"))
        self.assertIn("мало данных", MH.render_block({"quality": {}, "goal": {"days": 0}}))

    def test_no_advice_to_retrain(self):
        rep = {"quality": {}, "shifted": ["adx"], "input_drift": {"adx": .4}, "alerts": ["input_drift:adx"]}
        self.assertNotIn("повод переобучить", MH.render_block(rep))


class Steps(unittest.TestCase):
    def test_a_refuted_test_stays_refuted(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "backtests").mkdir()
            (Path(d) / "backtests/alert_budget_result.json").write_text('{"date": "2026-10-01"}')
            with mock.patch.object(PL, "RUNTIME", Path(d)):
                self.assertTrue(H._alert_budget_tested(date(2027, 10, 1)))

    def test_proposals_on_the_replaced_filter_are_not_listed(self):
        import config
        with mock.patch.object(config, "ML_GOAL_GATE_ENABLED", True):
            self.assertTrue(PL.inactive_key("ML_GENERAL_HARD_BLOCK_BULL_DAY_MIN"))
            self.assertFalse(PL.inactive_key("LEADER_EXIT_RANK_MAX"))
            self.assertFalse(PN._ready_for_review({"status": "pending_validation", "config_key": "ML_GENERAL_HARD_BLOCK_MIN"}, set()))
        with mock.patch.object(config, "ML_GOAL_GATE_ENABLED", False):
            self.assertFalse(PL.inactive_key("ML_GENERAL_HARD_BLOCK_MIN"))

    def test_queue_counts_accepted_only(self):
        h = [{"hypothesis_id": f"h{i}", "status": "pending_validation", "rule": "r"} for i in range(5)]
        with mock.patch.object(PN, "collect_review_candidates", return_value=h), mock.patch.object(PL, "awaiting_decision", return_value=[]):
            self.assertNotIn("в очереди", PN.build_next_step_block())


class Decisions(unittest.TestCase):
    def test_decisions_without_hypothesis_are_shown_newest_last(self):
        old, new = "2026-01-01T00:00:00Z", (datetime.now(UTC) - timedelta(days=1)).isoformat()
        L = [{"decision_id": "b", "ts": new, "stage": "approved", "rule": "ordmsg", "config_key": "ORDINARY_TRADE_MESSAGES_ENABLED", "diff": {"to": False}},
             {"decision_id": "a", "ts": old, "hypothesis_id": "h1", "stage": "approved", "rule": "x_rule"}]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "decisions.jsonl"
            f.write_text("\n".join(map(json.dumps, L)))
            with mock.patch.object(PL, "DECISIONS_LOG", f), mock.patch.object(PL, "PIPELINE", Path(d)):
                out = H._past_decisions_resume()
        self.assertEqual(len(out), 2)
        self.assertIn("обычные сообщения", out[-1])


class EarlyAlarm(unittest.TestCase):
    def flags(self, moves):
        g = [{"symbol": f"C{i}", "day_change_pct": m, "status": "no_signal"} for i, m in enumerate(moves)]
        return {f["id"] for f in H.detect_red_flags({"available": True, "watchlist_top_total": len(g), "watchlist_top_early_capture_pct": 0.0}, {}, {}, {},
                                                    {"available": True, "data": {"watchlist_top_gainers": g}})}

    def test_coins_that_did_not_rise_are_not_missed_leaders(self):
        self.assertNotIn("RF_early_capture", self.flags([6.6, 3.] + [.1] * 13))
        self.assertIn("RF_early_capture", self.flags([9.] * 6 + [.1] * 9))


class Trend(unittest.TestCase):
    def test_block_tells_a_quiet_day_from_a_silent_process(self):
        now = 1_798_444_800_000
        with tempfile.TemporaryDirectory() as d, mock.patch.object(TS, "FOLDER", Path(d)):
            self.assertIn("⚠", TS.report_block(now))
            TS.save_json(TS.FOLDER / "state.json", {"open": {"AUSDT": {}}, "year": {"n": 450, "gap": .7, "net": 1.9}})
            TS.journal({"event": "step", "bar": now - 2 * TS.C.BAR_MS, "coins": 93, "new": [{"kind": "buy", "coin": "AUSDT"}]})
            TS.journal({"event": "step", "bar": now - 40 * TS.C.BAR_MS, "coins": 93, "new": [{"kind": "buy", "coin": "OLDUSDT"}]})
            b = TS.report_block(now)
        self.assertIn("AUSDT", b)
        self.assertNotIn("OLDUSDT", b)
        self.assertIn("450", b)

    def test_entries_are_not_called_messages(self):
        src = Path(H.__file__).read_text(encoding="utf-8")
        self.assertNotIn("сообщений: {_v(msg", src)


if __name__ == "__main__":
    unittest.main()
