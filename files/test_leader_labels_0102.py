"""Tests of docs/specs/features/leader-labels-coins-only-0102-spec.md (TH-01, TH-04, TH-05)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _compute_early_capture as E
import analyze_learning_progress as A
import bot_health_report as H
import config
import immutable_labels as IL
import not_coins as NC
import pipeline_run as PR
import readouts as RO
import universe as U
from test_learning_progress_comparable import ns_row
from test_north_star_labels import _Store, rec
from test_report_facts_1230 import facts

DAY = "2026-12-30"
SHARES = ["AAPLBUSDT", "TSLABUSDT", "ANTBUSDT", "BBBUSDT", "BNCBUSDT", "QNTBUSDT", "STXBUSDT", "USDEBUSDT"]
STABLE = ["USDCUSDT", "FDUSDUSDT", "EURUSDT", "RLUSDUSDT", "USDPUSDT", "UUSDT"]
REAL = ["ARBUSDT", "BNBUSDT", "SHIBUSDT", "BBUSDT", "YBUSDT", "STXUSDT", "QNTUSDT", "PAXGUSDT", "GLMRUSDT", "MOVRUSDT", "USTCUSDT", "TUSDT", "AUSDT"]


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.file = Path(d.name) / "u" / "not_coins.json"
        p = mock.patch.object(NC, "FILE", self.file)
        p.start()
        self.addCleanup(p.stop)

    def day(self):
        """Every share and stablecoin rose more than every coin."""
        rows = [rec(s, DAY, 60. - i) for i, s in enumerate(SHARES + STABLE)]
        return _Store(rows + [rec(s, DAY, 40. - i) for i, s in enumerate(REAL)] + [rec(f"C{i:02d}USDT", DAY, 20. - i) for i in range(20)])


class TheList(Base):
    def test_shares_and_stablecoins_in_coins_out(self):
        x = NC.load()
        self.assertEqual([s for s in SHARES + STABLE if s not in x], [])
        self.assertEqual([s for s in REAL if s in x], [])
        self.assertEqual(x & set(config.load_watchlist()), set())

    def test_it_grows_and_heals(self):
        n = len(NC.load())
        NC.remember({"NEWBUSDT"}, {"BTCUSDT"})
        NC.remember(set(), {"BTCUSDT"})                            # the share left the exchange: past days still need it
        self.assertIn("NEWBUSDT", NC.load())
        self.assertEqual(len(NC.load()), n + 1)
        NC.remember(set(), {"NEWBUSDT", "AAPLBUSDT"})              # the exchange calls them coins now
        self.assertEqual({"NEWBUSDT", "AAPLBUSDT"} & NC.load(), set())
        NC.remember({"AAPLBUSDT"}, set())
        self.assertIn("AAPLBUSDT", NC.load())

    def test_a_core_coin_is_never_out(self):
        core = config.load_watchlist()[0]
        NC.remember({core}, set())
        self.assertNotIn(core, NC.load())

    def test_a_broken_file_leaves_the_list_of_the_repository(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_text("{", encoding="utf-8")
        self.assertIn("AAPLBUSDT", NC.load())

    def test_tags_of_the_exchange(self):
        info = [{"symbol": b + q, "baseAsset": b, "quoteAsset": q, "status": s} for b, q, s in
                [("BTC", "USDT", "TRADING"), ("AAPLB", "USDT", "BREAK"), ("USDC", "USDT", "TRADING"), ("EUR", "USDT", "TRADING"), ("AAPLB", "USDC", "TRADING"), ("NEW", "USDT", "TRADING")]]
        self.assertEqual(U.tagged(info, {"AAPLBUSDT": ["bStocks"], "USDCUSDT": ["stablecoin"], "BTCUSDT": None, "AAPLBUSDC": ["bStocks"]}), ["AAPLBUSDT", "USDCUSDT", "EURUSDT"])

    def test_the_daily_refresh_writes_it(self):
        with mock.patch.object(U, "FILE", self.file.with_name("coins.json")), mock.patch.object(U, "fetch", return_value=(["BTCUSDT"], [], ["ZZZBUSDT"])):
            U.refresh(1_000_000_000_000)
        self.assertIn("ZZZBUSDT", NC.load())


class Ranking(Base):
    def test_no_place_is_taken_by_a_share(self):
        w, eod = IL.winners_by_day(top_n=20, store=self.day(), min_universe=1)
        got = {s for _, s in w}
        self.assertEqual(len(got), 20)
        self.assertEqual(got & set(SHARES + STABLE), set())
        self.assertLessEqual(set(REAL), got)
        self.assertNotIn((DAY, "AAPLBUSDT"), eod)                  # a rank counted from eod is a rank among coins too

    def test_leaders_of_the_list_come_back(self):
        kw = dict(top_n=20, store=self.day(), min_universe=1, watchlist={"C05USDT", "C15USDT"}, rank_before_filter=True)
        self.assertEqual(IL.winners_by_day(**kw)[0], {(DAY, "C05USDT")})
        with NC.all_pairs():
            self.assertEqual(IL.winners_by_day(**kw)[0], set())    # the defect
        self.assertEqual(IL.winners_by_day(**kw)[0], {(DAY, "C05USDT")})

    def test_rollback_by_the_flag(self):
        with mock.patch.object(config, "LABELS_COINS_ONLY_ENABLED", False):
            self.assertIn((DAY, "AAPLBUSDT"), IL.winners_by_day(top_n=20, store=self.day(), min_universe=1)[0])

    def test_training_labels_and_single_labels(self):
        keep, lab, _ = IL.tier_labels([DAY] * 3, ["C05USDT", "AAPLBUSDT", "C15USDT"], tiers=(20,), floor=5., store=self.day(), min_universe=1)
        self.assertEqual((keep, lab["top20"]), ([0, 2], [1., 0.]))
        self.assertIsNone(IL.label_for("AAPLBUSDT", DAY, store=self.day()))


class Versions(Base):
    def test_history_windows_are_disjoint_and_use_their_own_days(self):
        d0 = datetime(2027, 1, 3, tzinfo=timezone.utc)
        days = [(d0 - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 71)]
        win = {(d, "X") for d in days}
        entry = {(days[20], "X"): (d0 - timedelta(days=20), 1.)}
        h = E.history(win, {k: 10. for k in win}, entry, {}, set(days) - {days[30]}, today="2027-01-03", days=14)
        self.assertEqual([x["n"] for x in h], [14, 14, 13, 14])
        self.assertEqual((h[-1]["date"], h[-1]["from"], h[-1]["to"]), ("2026-12-20", "2026-12-06", "2026-12-19"))
        self.assertTrue(all(a["to"] < b["from"] for a, b in zip(h, h[1:])))
        self.assertEqual([round(x["decomp_coverage"], 3) for x in h], [0., 0., 0., round(1 / 14, 3)])

    def test_uptime_of_the_window_from_a_longer_reading(self):
        cut, h = datetime(2026, 12, 20, 7, 0, 2, tzinfo=timezone.utc), set(range(24))
        full, part = E.window_uptime({"2026-12-19": h, "2026-12-20": h, "2026-12-21": h, "2026-12-22": {1, 2}}, cut)
        self.assertEqual((full, part), ({"2026-12-21"}, {"2026-12-20": 17, "2026-12-22": 2}))

    def test_the_analyzer_takes_recounted_windows_and_no_old_rows(self):
        past = [{"date": "2026-12-20", "from": "2026-12-06", "to": "2026-12-19", "n": 40, "days_full": 14, "early_capture": .2,
                 "decomp_coverage": .7, "decomp_capture_mean": .3, "decomp_time_lead_mean": .5}]
        rows = [ns_row("2026-12-20", .9, 30, metric="NS_EarlyCapture_top20_v2"), ns_row("2027-01-03", .1, 36, metric=A.NS_METRIC, history=past)]
        pts, excluded = A.ns_points(rows)
        self.assertEqual([(p["date"], p["value"], p["n"]) for p in pts], [("2026-12-20", .2, 40), ("2027-01-03", .1, 36)])
        self.assertEqual(sum(excluded.values()), 1)
        self.assertEqual(len(A.non_overlapping_chain(pts)), 2)

    def test_a_whole_run_on_a_made_up_journal(self):
        """main(): new value, old value and history from one journal of 70 days; the coin is bought at 06:00 every day."""
        d = Path(tempfile.mkdtemp())
        (d / "files").mkdir()
        (d / "files" / "top_gainer_dataset.jsonl").write_text("", encoding="utf-8")
        now = datetime(2027, 1, 3, 0, 10, tzinfo=timezone.utc)
        days = [(now - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 71)]
        rows, ev = [], []
        for day in days:
            rows += [rec(s, day, 60. - i) for i, s in enumerate(SHARES + STABLE)] + [rec("C05USDT", day, 20.)] + [rec(f"D{i:02d}USDT", day, (40. if i < 10 else 10.) - i) for i in range(25)]
            ev += [{"event": "poll", "ts": f"{day}T{h:02d}:30:00+00:00"} for h in range(24)]
            ev += [{"event": "entry", "sym": "C05USDT", "price": 100., "ts": f"{day}T06:00:00+00:00"}, {"event": "exit", "sym": "C05USDT", "price": 110., "ts": f"{day}T12:00:00+00:00"}]
        (d / "files" / "bot_events.jsonl").write_text("\n".join(json.dumps(e) for e in ev), encoding="utf-8")
        out = io.StringIO()
        with mock.patch.object(E, "ROOT", d), mock.patch.object(E, "NOW", now), mock.patch.object(E, "load_watchlist", return_value={"C05USDT"}), \
                mock.patch.object(IL, "LabelStore", lambda: _Store(rows)), mock.patch("label_store.intraday_deadlines", return_value={}), \
                mock.patch.object(sys, "argv", ["x"]), contextlib.redirect_stdout(out):
            E.main()
        m = json.loads(out.getvalue().split("METRIC_JSON:")[1])
        self.assertEqual((m["metric"], m["n"], m["move_lead_metric"]), (A.NS_METRIC, 14, "NS_EarlyCapture_top20_v6"))
        self.assertAlmostEqual(m["early_capture"], .5 * .75)               # half of the move, bought at 06:00
        self.assertEqual((m["all_pairs_metric"], m["all_pairs_n"]), ("NS_EarlyCapture_top20_v2", 0))
        self.assertEqual([(h["n"], round(h["early_capture"], 3)) for h in m["history"]], [(14, .375)] * 4)
        pts, _ = A.ns_points([{"ts": "2027-01-03T07:00:00+00:00", "_compute_early_capture.py": m}])
        self.assertEqual(len(A.non_overlapping_chain(pts)), 5)

    def test_names(self):
        src = (HERE / "_compute_early_capture.py").read_text(encoding="utf-8")
        for name in ('"NS_EarlyCapture_top20_v5"', '"NS_EarlyCapture_top20_v6"', '"all_pairs_early_capture"'):
            self.assertIn(name, src)
        self.assertEqual(A.NS_METRIC, "NS_EarlyCapture_top20_v5")

    def test_the_report_says_among_what(self):
        self.assertIn("среди монет: токены акций", "\n".join(H._main_lines(facts(coins_only=True), "x")))
        self.assertNotIn("токены акций", "\n".join(H._main_lines(facts(), "x")))

    def test_the_entry_filter_check_prints_both_definitions(self):
        def alt(r, ctx, rows, alt_, out):
            d = -6. if NC.enabled() else -4.
            return {"goal": {"winner_days": 9, "delta_pp": d, "lo95": d - 1, "hi95": d + 1}, "per_trade": {"combined_minus_current_pp": .2, "lo95": -.1, "hi95": .5}}
        row = {"old_pass": True, "live_pass": True, "gate_source": "goal", "goal_score": .1, "trained_at": None, "ts": None, "dec": datetime(2026, 12, 30, tzinfo=timezone.utc)}
        with mock.patch.object(RO, "scan_events", return_value=[]), mock.patch.object(RO, "gate_rows", return_value=[row]), mock.patch.object(RO, "_goal_vs_alt", side_effect=alt):
            o = RO.readout_ml_goal_gate({"window_from": "2026-12-04"}, {"days": [DAY]})
        self.assertEqual((o["goal"]["delta_pp"], o["goal_all_pairs"]["delta_pp"]), (6., 4.))
        self.assertIn("coins only", o["label_note"])
        reg = json.loads((HERE / "readout_registry.json").read_text(encoding="utf-8"))
        self.assertIn("coins only", next(x for x in reg["readouts"] if x["id"] == "ML-GOAL-GATE")["label_change"])


class CatchUp(unittest.TestCase):
    """A report started after a missed time waits for the labels that the nightly learning is still writing."""

    def wait(self, answers, max_min=90):
        t, n = [0.], []

        def counts():
            n.append(1)
            a = answers[min(len(n), len(answers)) - 1]
            if isinstance(a, Exception):
                raise a
            d = datetime.now(timezone.utc)
            return {(d - timedelta(days=i)).strftime("%Y-%m-%d"): v for i, v in zip((1, 2), a)}
        with contextlib.redirect_stdout(io.StringIO()):
            r = PR.wait_for_labels(max_min, counts, lambda s: t.__setitem__(0, t[0] + s), lambda: t[0])
        return r["ok"], len(n)

    def test_an_ordinary_morning_does_not_wait(self):
        self.assertEqual(self.wait([(539, 539)]), (True, 1))

    def test_it_waits_until_the_day_is_complete(self):
        self.assertEqual(self.wait([(0, 539), ValueError("half a line"), (300, 539), (538, 539)]), (True, 4))

    def test_it_gives_up_and_the_report_still_goes(self):
        self.assertEqual(self.wait([(0, 539)], max_min=3), (False, 4))
        self.assertEqual(self.wait([(0, 539)], max_min=0), (False, 1))


if __name__ == "__main__":
    unittest.main()
