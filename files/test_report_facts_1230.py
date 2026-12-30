"""Tests of docs/specs/features/report-facts-1230-spec.md."""
import json
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bot_health_report as H
import exit_validator as XV
import incident_analyst as IA
import model_health as MH
import pipeline_lib as PL
import pipeline_notify as PN
import portfolio_alpha as PA
import readouts as RO
import report_check as RC
import report_facts as RF
import trend_signals as TS

UTC = timezone.utc
TODAY = date(2026, 12, 30)


def ev(kind, sym, t, **kw):
    return {"event": kind, "sym": sym, "tf": "15m", "_dt": datetime.fromisoformat(t).replace(tzinfo=UTC), **kw}


def bars(day, rise_at=40, peak=1.10, close=1.08):
    d = datetime.fromisoformat(day).replace(tzinfo=UTC)
    out = []
    for i in range(96):
        c = 100. if i < rise_at else 100 * (peak if i == rise_at else close)
        out.append((d + timedelta(minutes=15 * i), 100. if i == 0 else c, max(c, 100.), min(c, 100.), c))
    return out


def case(day, stage, score, pnl=None, move=10., **kw):
    return {"case_id": f"{day}:X{score}{stage}", "sym": "X", "day": day, "stage": stage, "move_pct": move, "rocket": False, "score": score, "score_move": 0.,
            "missed_pct": 0., **({"exit": {"pnl_pct": pnl, "class": "ATR trail"}} if pnl is not None else {}), **kw}


def facts(**kw):
    f = {"available": True, "from": "2026-12-16", "to": "2026-12-29", "days_window": 14, "days_full": 14, "n": 27, "score": .12, "score_move": .002, "n_move": 27, "no_candles": 0,
         "stages": {"caught_early": 6, "caught_late": 12, "held_from_before": 3, "blocked": 6}, "gates": {"ml_goal_gate": 6}, "entered": 18,
         "share_of_peak": .12, "n_closed": 18, "mean_pnl": 2.1, "lost_share": .2,
         "trend": {"prev": .10, "n_prev": 25, "days_prev": 14, "from_prev": "2026-12-02", "to_prev": "2026-12-15", "diff": .02, "lo95": -.08, "hi95": .13},
         "entries": 350, "hits": 19, "precision_pct": 5.43, "base_pct": 2.15, "lift": 2.5, "entries_per_day": 25., "tts_n": 18, "tts_median_h": .5, "tts_early": 6,
         "mode_impulse_speed": {"n": 140, "gross": -.04, "net": -.24}}
    f.update(kw)
    return f


class Verdict(unittest.TestCase):
    def head(self, **t):
        f = facts()
        f["trend"].update(t)
        return H._progress_verdict(f)

    def test_a_change_inside_the_noise_is_not_progress(self):
        e, h, t = self.head()
        self.assertEqual(h, "ИЗМЕНЕНИЕ НЕ ДОКАЗАНО")
        self.assertIn("[-8.0; +13.0]", t)

    def test_only_an_interval_outside_zero_decides(self):
        self.assertEqual(self.head(lo95=.01)[1], "СТАЛО ЛУЧШЕ")
        self.assertEqual(self.head(diff=-.05, lo95=-.09, hi95=-.01)[1], "СТАЛО ХУЖЕ")

    def test_small_samples_are_too_early(self):
        self.assertEqual(self.head(n_prev=12, lo95=.01)[1], "РАНО СУДИТЬ")
        self.assertEqual(self.head(days_prev=6, lo95=.01)[1], "РАНО СУДИТЬ")

    def test_no_facts_no_verdict(self):
        self.assertEqual(H._progress_verdict({"available": False, "reason": "x"})[1], "НЕ ПОСЧИТАНО")

    def test_interval_draws_days(self):
        a = [case(f"2026-12-{d:02d}", "caught_early", .1) for d in range(1, 11)]
        b = [case(f"2026-12-{d:02d}", "caught_early", .5) for d in range(16, 26)]
        t = RF.trend(a, b)
        self.assertAlmostEqual(t["diff"], .4)
        self.assertAlmostEqual(t["lo95"], .4)
        self.assertEqual((t["n_prev"], t["days_prev"]), (10, 10))


class Cases(unittest.TestCase):
    def build(self, evs, **kw):
        return RF.winner_case("2026-12-20", "X", 8., bars("2026-12-20"), evs, [], True, 24)

    def test_first_purchase_keeps_its_own_result(self):
        c = self.build([ev("entry", "X", "2026-12-20T02:00", price=100., mode="trend"), ev("exit", "X", "2026-12-20T04:00", pnl_pct=-1., reason="ATR"),
                        ev("entry", "X", "2026-12-20T12:00", price=108., mode="trend"), ev("exit", "X", "2026-12-20T15:00", pnl_pct=4., reason="ATR")])
        self.assertEqual((c["stage"], c["exit"]["pnl_pct"], c["score"]), ("caught_early", -1., 0.))

    def test_score_and_earliness_from_the_start_of_the_move(self):
        c = self.build([ev("entry", "X", "2026-12-20T06:00", price=100., mode="trend"), ev("exit", "X", "2026-12-20T20:00", pnl_pct=4., reason="ATR")])
        self.assertAlmostEqual(c["score"], .5 * .75)
        self.assertAlmostEqual(c["score_move"], .5 * (1 - 6 / 10.25))

    def test_share_of_the_peak_counts_losses(self):
        s = RF.summary([case("2026-12-20", "caught_early", 0., -2.), case("2026-12-21", "caught_late", 0., 4.), case("2026-12-22", "blocked", 0., first_gate="ml_goal_gate"),
                        case("2026-12-23", "held_from_before", 0., 9.)])
        self.assertAlmostEqual(s["share_of_peak"], .1)
        self.assertEqual((s["n"], s["entered"], s["n_closed"], s["gates"]), (4, 2, 2, {"ml_goal_gate": 1}))
        self.assertAlmostEqual(s["lost_share"], .5)

    def test_window_is_completed_days(self):
        cur, prev = RF.windows(TODAY)
        self.assertEqual((cur[0], cur[-1], len(cur), prev[0], prev[-1]), ("2026-12-16", "2026-12-29", 14, "2026-12-02", "2026-12-15"))

    def test_precision_has_its_base_rate(self):
        p = RF.precision({("d1", "A"), ("d1", "B"), ("d2", "A"), ("d2", "C")}, {("d1", "A"), ("d2", "D")}, ["d1", "d2"], 10)
        self.assertEqual((p["entries"], p["hits"]), (4, 1))
        self.assertAlmostEqual(p["base_pct"], 10.)
        self.assertAlmostEqual(p["lift"], 2.5)

    def test_mode_result_counts_every_trade_of_the_journal(self):
        t = [ev("exit", "X", "2026-12-20T04:00", mode="impulse_speed", pnl_pct=1.), ev("exit", "Y", "2026-12-21T04:00", mode="impulse_speed", pnl_pct=-1.2),
             ev("exit", "Y", "2026-12-30T04:00", mode="impulse_speed", pnl_pct=50.), ev("exit", "Y", "2026-12-21T04:00", mode="trend", pnl_pct=9.)]
        m = RF.mode_result(t, "impulse_speed", RF.windows(TODAY)[0])
        self.assertEqual(m["n"], 2)
        self.assertAlmostEqual(m["gross"], -.1)
        self.assertAlmostEqual(m["net"], -.3)


class Text(unittest.TestCase):
    def report(self, **kw):
        r = {"target_date": "2026-12-30", "facts": facts(), "red_flags": [], "next_steps": [], "deployment_health": {"available": True}, "canonical_scorecard": {},
             "mode_curtail": {"available": True, "enabled": True, "curtailed": False, "trailing_mean_pnl": .30, "n_trades": 66, "window_days": 14}}
        r.update(kw)
        with mock.patch.object(H, "_past_decisions_resume", return_value=[]), mock.patch.object(H, "_render_agent_block", return_value=None), \
                mock.patch.object(PL, "awaiting_decision", return_value=[]):
            return H.render_telegram(r)

    def test_main_block(self):
        t = self.report()
        self.assertIn("12%", t)
        self.assertNotIn("26%", t)
        self.assertNotIn("РАЗВИВАЕТСЯ", t)
        self.assertIn("вошли 18", t)
        self.assertIn("до +2.5% — 6", t)
        self.assertIn("ml_goal_gate 6", t)
        self.assertNotIn("Покрытие работы", t)
        self.assertIn("0.2 из 100", t)

    def test_downtime_is_shown_only_when_there_was_one(self):
        self.assertIn("12 полных дней из 14", self.report(facts=facts(days_full=12)))

    def test_impulse_speed_shows_all_trades_after_fees(self):
        t = self.report()
        self.assertIn("140", t)
        self.assertIn("-0.24%", t)
        self.assertIn("66", t)

    def test_alarms_are_named(self):
        t = self.report(red_flags=[{"id": "RF_losing_mode_impulse_speed", "severity": "critical", "value": -9.03, "threshold": -3., "metric": "m", "evidence": {}},
                                   {"id": "RF_something_new", "severity": "red", "value": 1., "threshold": 2., "metric": "m", "evidence": {}, "root_cause_hypothesis": "причина"}])
        self.assertIn("-9.0%", t)
        self.assertIn("RF_something_new", t)

    def test_time_of_purchase_is_said_in_words(self):
        for v, w in ((-.73, "на 0.7 ч раньше"), (.52, "на 0.5 ч позже")):
            self.assertIn(w, self.report(canonical_scorecard={"time_to_signal": {"value": v, "n": 17, "status": "measured"}}))

    def test_old_mode_report_is_not_todays(self):
        with tempfile.TemporaryDirectory() as d:
            for m, h in (("trend", 5), ("impulse", 90)):
                (Path(d) / m).mkdir()
                (Path(d) / m / "report.json").write_text(json.dumps({"summary": {"total_realized_pnl_pct": -9.}, "config": {
                    "window_end": (datetime.now(UTC) - timedelta(hours=h)).isoformat()}}), encoding="utf-8")
            with mock.patch.object(PL, "PER_MODE_DIR", Path(d)):
                self.assertEqual(list(H.collect_per_mode_signals()["modes"]), ["trend"])

    def test_stale_metrics_still_raise_their_alarm(self):
        self.assertIn("RF_metrics_daily_stale", H.ALARM_RU)
        self.assertIn("не посчитан", H._alarm_text({"id": "RF_facts_unavailable", "root_cause_hypothesis": "главный показатель не посчитан: x"}))

    def test_facts_missing_is_said(self):
        t = self.report(facts={"available": False, "reason": "нет свечей"})
        self.assertIn("НЕ ПОСЧИТАНО", t)
        self.assertIn("нет свечей", t)

    def test_agent_purposes_add_up(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "claude_calls.jsonl").write_text("\n".join(json.dumps({"ts": "2026-12-29", "purpose": p}) for p in
                                                                  ["weekly_generation"] * 3 + ["incident_grouping"] * 5 + ["readout_X", "readout_Y", "new_thing"]), encoding="utf-8")
            with mock.patch.object(PL, "PIPELINE", Path(d)):
                t = H._render_agent_block()
        self.assertIn("успешных 11", t)
        self.assertEqual(RC.agent_sum(t), (11, 11))

    def test_decisions_show_the_registered_deadline(self):
        now = datetime.now(UTC).isoformat()
        rows = [{"decision_id": "a", "ts": now, "stage": "approved", "rule": "trendsignals", "config_key": "TREND_SIGNALS_ENABLED", "reason": "Readout TREND-SIGNALS due 2099-06-27."},
                {"decision_id": "b", "ts": now, "stage": "approved", "rule": "ordmsg", "config_key": "ORDINARY_TRADE_MESSAGES_ENABLED", "reason": "Operator."}]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "decisions.jsonl"
            p.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with mock.patch.object(PL, "DECISIONS_LOG", p), mock.patch.object(PL, "PIPELINE", Path(d)), \
                    mock.patch.object(H, "_registered_checks", return_value={"TREND-SIGNALS": {"due": "2099-06-27", "flag": "TREND_SIGNALS_ENABLED"}}):
                a, b = H._past_decisions_resume()
        self.assertIn("2099-06-27", a)
        self.assertNotIn("ещё ~", a + b)
        self.assertIn("отдельной проверки нет", b)


class Proposals(unittest.TestCase):
    MONTHS = {f"2026-{m:02d}": {"mean": v, "n": 10} for m, v in zip(range(3, 13), [-.01, -.02, .1, .05, 0., -.07, .2, .3, 0., -.04])}

    def test_a_zero_month_does_not_agree(self):
        self.assertAlmostEqual(XV.month_agreement(self.MONTHS), .4)

    def test_already_accepted_proposal_is_held_back(self):
        res = {"validator": "exit_validator", "verdict": "accept", "rocket_months": self.MONTHS}
        self.assertFalse(XV.still_accepted(res))
        self.assertTrue(XV.still_accepted({**res, "rocket_months": {k: {"mean": .1, "n": 9} for k in self.MONTHS}}))
        self.assertTrue(XV.still_accepted({"validator": "goal_validator", "verdict": "accept"}))

    def test_unproven_idea_has_no_command(self):
        h = {"hypothesis_id": "h-1", "rule": "r", "config_key": "K", "status": "pending_validation", "diff": {"from": 1, "to": 2},
             "validation_report": {"result": {"validator": "exit_validator", "verdict": "needs_review"}}}
        with mock.patch.object(PN, "collect_review_candidates", return_value=[h]), mock.patch.object(PL, "awaiting_decision", return_value=[]):
            t = PN.build_next_step_block()
        self.assertNotIn("pipeline_approve", t)
        self.assertNotIn("Лучшая", t)

    def test_empty_queue_does_not_repeat_the_main_block_with_another_target(self):
        with mock.patch.object(PN, "_latest_metrics_row", return_value={"_compute_early_capture.py": {"early_capture": .14, "decomp_coverage": .7, "decomp_capture_mean": .26, "decomp_time_lead_mean": .6}}), \
                mock.patch.object(PN, "_generator_state", return_value=(1, "2026-12-29", 0)), mock.patch.object(PN, "_today_red_flags", return_value=[]):
            t = PN.build_progress_block()
        self.assertNotIn("цели 25", t)
        self.assertNotIn("Главная потеря", t)


class Blocks(unittest.TestCase):
    def leaders(self):
        cs = [case("2026-12-29", s, 0., p, move=m, sym=n) for n, s, p, m in
              [("ZRX", "caught_late", 4.23, 40.6), ("STRK", "blocked", None, 12.), ("WIF", "caught_early", 2.41, 11.2), ("ALGO", "caught_early", -.74, 9.)]]
        return {"day": "2026-12-29", "status": "ok", "cases": cs, "summary": IA.summarise(cs)}

    def test_every_leader_with_its_result(self):
        with mock.patch.object(IA, "ordinary_messages_on", return_value=False):
            t = IA.render_block(self.leaders())
        for x in ("ZRX", "STRK", "WIF", "ALGO", "+4.2%", "+2.4%", "-0.7%", "только в журнале"):
            self.assertIn(x, t)
        self.assertEqual(RC.leaders_listed(t), (4, 4))

    def test_models_are_named_once(self):
        m = [{"model": x, "changed": True} for x in ("a", "b", "a", "b")]
        self.assertEqual(RC.repeated_names(MH.render_block({"quality": {}}, manifests=m)), [])

    def test_both_windows_of_the_goal_model(self):
        t = MH.render_block({"quality": {}, "goal": {"auc": .7, "lo95": .57, "hi95": .85, "auc_days": 12, "days": 26, "early": 29, "early_admitted": 24, "admitted": 50, "rows": 100}})
        self.assertIn("12 дн.", t)
        self.assertIn("26 дн.", t)

    def test_overdue_check_says_what_is_missing(self):
        x = {"id": "W", "status": "TOO_EARLY", "due": "2026-11-30", "date": "2026-12-30", "min_days": 42, "min_trades": 40, "n_trades": 5, "result": {"days": 66}}
        t = RO.render_block([x], "2026-12-30")
        self.assertIn("срок прошёл 2026-11-30", t)
        self.assertIn("5 из 40", t)

    def test_portfolio_and_basket_cover_the_same_completed_days(self):
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        y = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%d")
        with mock.patch.object(PA, "load_closed_trades", return_value=[{"day": y, "pnl_pct": 1.}, {"day": today, "pnl_pct": 50.}]), \
                mock.patch.object(PA, "buy_and_hold_pct", return_value=(0., {"symbols_used": 1, "watchlist": 1})) as b:
            r = PA.compute(30)
        self.assertEqual(r["n_trades"], 1)
        self.assertTrue(r["window"].endswith(y))
        self.assertNotIn(today, b.call_args[0][0])


class SelfCheck(unittest.TestCase):
    def test_contradictions_are_found(self):
        f = facts()
        bad = ("📈 <b>СТАЛО ЛУЧШЕ</b> · 👉 нужно твоё решение (1)\nреализованный потенциал: неизвестно / 0.50\nуспешных 10: генерация 3\nзначение nan\n"
               "<b>Лидеры 2026-12-29</b> (top-20 биржи в watchlist: 2)\n• A +1%\nобновлены a, b, a")
        p = " | ".join(RC.problems(bad, f, None))
        for x in ("вывод", "неизвестно", "агент", "пустое", "лидер", "повтор", "решени"):
            self.assertIn(x, p)

    def test_stage_counts_must_add_up(self):
        self.assertTrue(RC.problems("x", facts(n=40), None))

    def test_a_clean_report_passes_and_a_bad_one_is_marked(self):
        with mock.patch.object(PN, "report_problems", return_value=["вывод не следует из данных"]):
            parts = PN._message_parts(TODAY, health_text="h", review_block=None, agent_blocks=[])
        self.assertIn("Самопроверка", parts[0])
        self.assertIn("вывод не следует", parts[0])
        with mock.patch.object(PN, "report_problems", return_value=[]):
            self.assertEqual(PN._message_parts(TODAY, health_text="h", review_block=None, agent_blocks=[]), ["h"])

    CHECKS = ("<b>Проверки изменений</b>\n• A-1: идёт сбор (3/60 дн., срок 2027-03-27)\n"
              "• ML-GOAL-GATE: АНОМАЛИЯ (23/28 дн., срок 2027-01-01): пропустил в 1.75 раза больше (допуск 0.5–1.5)\n"
              "• B-2: ошибка расчёта (срок 2027-02-01)")

    def parts(self, head):
        with mock.patch.object(PL, "read_json", return_value={}):
            return PN._message_parts(TODAY, health_text=head, review_block=None, agent_blocks=[self.CHECKS])

    def test_anomalies_of_the_checks_are_alarms(self):
        p = self.parts("🩺\n\n🚨 <b>Тревоги: 1</b> (1 серьёзн.)\n  • старая\n\n🧠 <b>Обучение</b>")
        self.assertNotIn("Самопроверка", p[0])
        self.assertIn("Тревоги: 3</b> (1 серьёзн.)\n  • старая\n  • проверка ML-GOAL-GATE: аномалия — пропустил в 1.75 раза больше (допуск 0.5–1.5)\n"
                      "  • проверка B-2: ошибка расчёта\n\n🧠", p[0])
        self.assertEqual(p[1], self.CHECKS)

    def test_no_alarms_before_becomes_an_alarm_and_an_action(self):
        p = self.parts("🩺 👉 от тебя ничего не требуется\n\n✅ Тревог нет\n\n🧠 x")
        self.assertNotIn("Тревог нет", p[0])
        self.assertNotIn("ничего не требуется", p[0])
        self.assertIn("🚨 <b>Тревоги: 2</b>\n  • проверка ML-GOAL-GATE", p[0])
        self.assertNotIn("Самопроверка", p[0])

    def test_quiet_checks_add_nothing(self):
        self.assertEqual(RC.add_check_alarms("✅ Тревог нет", "• A-1: идёт сбор (3/60 дн., срок 2027-03-27)"), "✅ Тревог нет")

    def test_a_lost_anomaly_and_a_wrong_count_are_found(self):
        p = " | ".join(RC.problems("🚨 <b>Тревоги: 2</b>\n  • одна\n\n" + self.CHECKS, None, None))
        self.assertIn("тревог объявлено 2, перечислено 1", p)
        self.assertIn("ML-GOAL-GATE", p)
        self.assertIn("ML-GOAL-GATE", " | ".join(RC.problems("✅ Тревог нет\n\n" + self.CHECKS, None, None)))

    def test_worse_than_chance_is_not_called_better(self):
        self.assertEqual(H._lift_text(2.4), "в 2.4 раза лучше")
        self.assertEqual(H._lift_text(.5), "в 2.0 раза хуже")
        self.assertEqual(H._lift_text(1.02), "столько же")


if __name__ == "__main__":
    unittest.main()
