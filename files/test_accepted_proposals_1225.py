"""Accepted proposals reach the operator (accepted-proposals-1225-spec.md, TH-07, TH-12)."""
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_lib as PL
import pipeline_notify as N
import pipeline_hypothesis as H
import pipeline_validator as V
import bot_health_report as B

REASON = {"all_trades_diff_pp": {"n": 4856, "mean": 0.001, "lo95": -0.015, "hi95": 0.02},
          "rocket_day_diff_pp": {"n": 426, "mean": 0.2, "lo95": 0.063, "hi95": 0.38}, "month_agreement": 1.0}


class Base(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        r = Path(td.name)
        self.hyp = r / "hyp"
        self.hyp.mkdir()
        for k, v in dict(HYPOTHESES=self.hyp, DECISIONS_LOG=r / "d.jsonl", ALREADY_TRIED=r / "t.jsonl",
                         DO_NOT_TOUCH=r / "n.json", PIPELINE=r).items():
            p = mock.patch.object(PL, k, v)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(PL, "live_config_value", lambda k: {"FLOOR": 0.08, "BARS": 4}.get(k))
        p.start()
        self.addCleanup(p.stop)

    def put(self, hid, key="FLOOR", frm=0.08, to=0.12, status="validated", verdict="accept", **kw):
        h = {"hypothesis_id": hid, "rule": kw.pop("rule", "r_" + hid), "config_key": key, "status": status,
             "diff": {"from": frm, "to": to}, "severity": kw.pop("severity", "yellow"), "generated_at": hid[2:12],
             "validation_report": {"generated_at": kw.pop("checked", PL.utc_now_iso()), "result": {"validator": "exit_validator", "verdict": verdict, "reason": "x", **REASON}}}
        PL.write_json(self.hyp / f"{hid}.json", h)
        return h

    def ids(self):
        return [h["hypothesis_id"] for h in PL.awaiting_decision()]


class Awaiting(Base):
    def test_validated_is_listed_newest_per_key_and_direction(self):
        self.put("h-2026-10-11-a")
        self.put("h-2026-11-08-b")
        self.put("h-2026-11-29-c", "BARS", 4, 8)
        self.assertEqual(sorted(self.ids()), ["h-2026-11-08-b", "h-2026-11-29-c"])

    def test_decided_or_outdated_is_not_listed(self):
        self.put("h-2026-10-11-a")
        PL.append_jsonl(PL.DECISIONS_LOG, {"hypothesis_id": "h-2026-10-11-a", "stage": "deferred"})
        self.put("h-2026-10-12-b", "BARS", 5, 8)            # live value is 4: the premise is gone
        self.assertEqual(self.ids(), [])

    def test_a_decision_covers_older_copies_not_later_ones(self):
        self.put("h-2026-10-18-a", "BARS", 4, 8)
        self.put("h-2026-11-29-b", "BARS", 4, 8)
        PL.append_jsonl(PL.DECISIONS_LOG, {"hypothesis_id": "h-2026-11-29-b", "stage": "deferred", "config_key": "BARS",
                                           "diff": {"from": 4, "to": 8}, "ts": "2026-12-25T00:00:00Z"})
        self.assertEqual(self.ids(), [])
        self.put("h-2027-02-07-c", "BARS", 4, 8)
        self.assertEqual(self.ids(), ["h-2027-02-07-c"])

    def test_an_old_check_is_not_offered(self):          # R1: at most 60 days
        self.put("h-2026-06-17-a", checked="2026-06-17T00:00:00Z")
        self.assertEqual(self.ids(), [])

    def test_locked_and_other_statuses_are_not_listed(self):
        PL.write_json(PL.DO_NOT_TOUCH, {"config_keys_locked": ["BARS"]})
        self.put("h-2026-10-12-b", "BARS", 4, 8)
        self.put("h-2026-10-13-c", status="rejected", verdict="reject")
        self.assertEqual(self.ids(), [])


class Report(Base):
    def test_accepted_beats_louder_pending(self):
        self.put("h-2026-11-08-b")
        for i in range(6):
            self.put(f"h-2026-12-0{i+1}-p", "BARS", 4, 8, "pending_validation", "needs_review", severity="red")
        t = N.build_next_step_block()
        self.assertIn("Можно применить", t)
        self.assertIn("--hypothesis h-2026-11-08-b", t)
        self.assertIn("+0.20", t)
        self.assertNotIn("rocket", t)

    def test_needs_review_is_never_offered(self):
        self.put("h-2026-12-01-p", "BARS", 4, 8, "pending_validation", "needs_review")
        self.assertNotIn("Можно применить", N.build_next_step_block())

    def test_health_counts_accepted(self):
        self.put("h-2026-11-08-b")
        self.put("h-2026-12-01-p", "BARS", 4, 8, "pending_validation", "needs_review")
        self.assertEqual(B._action_needed_count(), 1)


class Memory(Base):
    def test_accept_is_remembered(self):
        h = self.put("h-2026-11-08-b")
        V.record_acceptance(h, {"reason": "ok"})
        self.assertEqual([(t["stage"], t["config_key"]) for t in PL.load_already_tried()], [("accepted", "FLOOR")])

    def test_l2_drops_same_key_and_direction(self):
        self.put("h-2026-11-08-b")
        up = {"rule": "new_name", "config_key": "FLOOR", "diff": {"from": 0.08, "to": 0.14}}
        down = {"rule": "new_name", "config_key": "FLOOR", "diff": {"from": 0.08, "to": 0.05}}
        self.assertEqual(H.filter_open_or_decided([up, down]), [down])

    def test_l2_drops_recently_decided_only(self):
        up = {"rule": "n", "config_key": "BARS", "diff": {"from": 4, "to": 8}}
        rec = {"config_key": "BARS", "diff": {"from": 4, "to": 6}, "stage": "deferred", "hypothesis_id": "x"}
        PL.append_jsonl(PL.DECISIONS_LOG, {**rec, "ts": "2026-05-01T00:00:00Z"})
        self.assertEqual(H.filter_open_or_decided([up]), [up])
        PL.append_jsonl(PL.DECISIONS_LOG, {**rec, "ts": PL.utc_now_iso()})
        self.assertEqual(H.filter_open_or_decided([up]), [])


class Markup(unittest.TestCase):
    def test_bare_less_than_is_escaped_tags_kept(self):
        s = N.escape_stray_lt('<b>x</b> PSI < 0.25, n<5, <=3 <i>y</i> <code>z</code> <br> &lt;')
        self.assertEqual(s, '<b>x</b> PSI &lt; 0.25, n&lt;5, &lt;=3 <i>y</i> <code>z</code> &lt;br> &lt;')

    def test_message_parts_are_escaped(self):
        p = N._message_parts(date(2026, 12, 25), health_text="a < b", review_block="c < d", agent_blocks=["PSI < 1"])
        self.assertEqual(p, ["a &lt; b", "PSI &lt; 1", "c &lt; d"])

    def test_parse_error_falls_back_to_plain_text(self):
        calls = []

        def post(url, payload, timeout=0):
            calls.append(payload)
            return (400, "Bad Request: can't parse entities") if "parse_mode" in payload else (200, "{}")
        r = N.send_to_chat("t", 1, "<b>x</b> &lt; <q", http_post=post)
        self.assertTrue(r["ok"])
        self.assertEqual([len(calls), calls[1]["text"]], [2, "x < <q"])

    def test_other_errors_do_not_resend(self):
        calls = []
        r = N.send_to_chat("t", 1, "x", http_post=lambda u, p, timeout=0: calls.append(p) or (403, "blocked"))
        self.assertEqual((r["ok"], len(calls)), (False, 1))


class Floor(unittest.TestCase):
    def test_readout_registered(self):
        import readouts as R
        r = next(x for x in R.load_registry() if x["id"] == "LEADER-FLOOR12")
        self.assertIn(r["fn"], R.FNS)
        self.assertEqual((r["window_from"], r["due"], r["min_days"], r["min_trades"]), ("2026-12-27", "2027-03-27", 60, 30))

    def test_verdict(self):
        from readouts import leader_floor_verdict as v
        a = lambda m, lo, hi: {"n": 500, "mean": m, "lo95": lo, "hi95": hi}
        self.assertEqual(v(a(0, -.02, .02), a(.2, -.1, .5)), "KEEP")
        self.assertEqual(v(a(-.03, -.05, -.01), a(.2, .1, .5)), "ROLLBACK_SUGGESTED")
        self.assertEqual(v(a(-.03, -.12, .05), a(.2, .1, .5)), "ROLLBACK_SUGGESTED")
        self.assertEqual(v(a(0, -.02, .02), a(-.2, -.4, -.1)), "ROLLBACK_SUGGESTED")
        self.assertEqual(v(a(0, -.02, .02), a(-.1, -.4, .1)), "INCONCLUSIVE")
        self.assertEqual(v(a(0, -.02, .02), {"n": 0}), "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main(verbosity=1)
