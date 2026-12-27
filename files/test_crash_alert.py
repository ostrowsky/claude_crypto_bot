"""Trial message at a market-wide crash. Spec: docs/specs/features/crash-alert-1227-spec.md"""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import botlog  # noqa: E402
import config  # noqa: E402
import crash_alert as CA  # noqa: E402

BAR = CA.BAR_MS
T0 = 1_800_000_000_000 // BAR * BAR


def coins(n=60, crashed=30, bars=24, drop=0.12, at=None):
    """Closed closes {sym: {bar: close}}; `crashed` coins fall by `drop` on bar `at` (default: the last one)."""
    at = bars - 1 if at is None else at
    return {"C%02dUSDT" % k: {T0 + b * BAR: 100.0 * ((1 - drop) if k < crashed and b >= at else 1.0) for b in range(bars)}
            for k in range(n)}


class TestRule(unittest.TestCase):
    def test_half_of_the_coins(self):
        last = T0 + 23 * BAR
        self.assertEqual(CA.share_fallen(coins(), last), (0.5, 60))
        self.assertTrue(CA.is_crash(coins(), last))
        self.assertFalse(CA.is_crash(coins(crashed=29), last))
        self.assertFalse(CA.is_crash(coins(drop=0.09), last))        # ln(0.91) = -0.094

    def test_too_few_coins(self):
        self.assertFalse(CA.is_crash(coins(n=49, crashed=49), T0 + 23 * BAR))

    def test_old_fall_does_not_count(self):
        self.assertFalse(CA.is_crash(coins(at=5), T0 + 23 * BAR))    # fell more than 4 h ago


class TestRunOnce(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = [mock.patch.object(CA, "STATE_FILE", Path(self.tmp.name) / "ca.json"),
                  mock.patch.object(botlog, "LOG_FILE", Path(self.tmp.name) / "ev.jsonl"),
                  mock.patch.object(config, "CRASH_ALERT_ENABLED", True, create=True)]
        for p in self.p:
            p.start()
        CA._MEM.clear()
        self.sent, self.exit_price, self.asked = [], 110.0, []

    def tearDown(self):
        for p in self.p:
            p.stop()
        CA._MEM.clear()
        self.tmp.cleanup()

    async def _send(self, text):
        self.sent.append(text)

    def run_at(self, data, bar, send=None):
        """Run a minute after the close of bar number `bar`."""
        now_ms = T0 + (bar + 1) * BAR + 60_000

        async def closes(session, sym, now, sem):
            return {t: c for t, c in data[sym].items() if t + BAR <= now} or None

        async def open_at(session, sym, ms, sem):
            self.asked.append(ms)
            return self.exit_price
        with mock.patch.object(CA, "_fetch_closes", closes), mock.patch.object(CA, "_fetch_open", open_at):
            asyncio.run(CA.run_once(None, send or self._send, sorted(data), now_ms=now_ms))

    def events(self):
        f = botlog.LOG_FILE
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []

    def test_one_message_then_one_result(self):
        data = coins(bars=140, at=23)
        for b in range(22, 30):
            self.run_at(data, b)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("ПРОБНЫЙ", self.sent[0])
        for b in range(118, 125):
            CA._MEM.clear()                                         # as after a restart
            self.run_at(data, b)
        self.assertEqual(len(self.sent), 2)
        e = self.events()
        self.assertEqual([x["event"] for x in e], ["crash_alert", "crash_alert_result"])
        self.assertEqual(e[0]["bar_ts"], T0 + 23 * BAR)
        self.assertEqual(set(self.asked), {T0 + 25 * BAR + 96 * BAR})        # 24 h after the first bar that opens after the message
        # 30 coins 88 -> 110, 30 coins 100 -> 110, minus 0.30%
        self.assertAlmostEqual(e[1]["mean_pct"], 100 * ((110 / 88 + 110 / 100) / 2 * 0.997 - 1), places=2)
        self.assertEqual(e[1]["n"], 60)

    def test_no_second_event_inside_the_pause(self):
        data = coins(bars=240, at=23)
        for s in data:                                              # a second crash 10 hours later, a third 30 hours later
            for t in data[s]:
                b = (t - T0) // BAR
                data[s][t] *= (0.85 if b >= 63 else 1) * (0.85 if b >= 143 else 1)
        for b in range(22, 160):
            self.run_at(data, b)
        self.assertEqual([x["bar_ts"] for x in self.events() if x["event"] == "crash_alert"], [T0 + 23 * BAR, T0 + 143 * BAR])

    def test_missed_bar_is_judged_within_an_hour(self):
        data = coins(bars=60, at=23)
        for s in data:                                              # back up again right after the bar
            for t in data[s]:
                if (t - T0) // BAR > 23:
                    data[s][t] = 100.0
        self.run_at(data, 26)
        self.assertEqual(len(self.sent), 1)
        self.sent.clear()
        CA.STATE_FILE.unlink()
        CA._MEM.clear()
        self.run_at(data, 27)
        self.assertEqual(self.sent, [])

    def test_failed_send_is_tried_again(self):
        async def broken(text):
            raise RuntimeError("telegram")
        data = coins(bars=30, at=23)
        self.run_at(data, 23, send=broken)
        self.assertEqual(self.events(), [])
        self.run_at(data, 24)
        self.assertEqual(len(self.sent), 1)

    def test_broken_state_and_unwritable_state_do_not_repeat(self):
        CA.STATE_FILE.write_text("", encoding="utf-8")
        data = coins(bars=30, at=23)
        with mock.patch.object(CA.os, "replace", side_effect=OSError("disk")):
            self.run_at(data, 23)
            self.run_at(data, 24)
        self.assertEqual(len(self.sent), 1)

    def test_flag(self):
        with mock.patch.object(config, "CRASH_ALERT_ENABLED", False):
            self.run_at(coins(), 23)
        self.assertEqual(self.sent, [])

    def test_messages(self):
        data = coins(bars=140, at=23)
        self.run_at(data, 23)
        self.run_at(data, 121)
        self.assertEqual(len(self.sent), 2)
        for m in self.sent:
            self.assertEqual(m.count("*") % 2, 0)
            self.assertNotIn("_", m)
        for s in ("+4.2%", "45", "−21.7%", "не начало тренда"):
            self.assertIn(s, self.sent[0])


class TestWiring(unittest.TestCase):
    def test_info_only(self):
        src = (HERE / "crash_alert.py").read_text(encoding="utf-8")
        for forbidden in ("state.positions", "open_position", "log_entry", "Position(", "import trader"):
            self.assertNotIn(forbidden, src)

    def test_monitor_runs_it_in_background_per_bar(self):
        src = (HERE / "monitor.py").read_text(encoding="utf-8")
        self.assertIn("import crash_alert", src)
        self.assertIn("asyncio.create_task(_run_crash_alert())", src)

    def test_readout(self):
        import readouts as R
        reg = {r["id"]: r for r in R.load_registry(R.REGISTRY)}["CRASH-ALERT"]
        self.assertIn(reg["fn"], R.FNS)
        for vals, want in (([4, 6, 3, 5, 7, 4, 2, 6], "KEEP"), ([-4, -6, -3, -5, -7, -4, -2, -6], "ROLLBACK_SUGGESTED"), ([9, -9, 8, -8, 7, -7, 1, -1], "INCONCLUSIVE")):
            ev = [{"ts": "2027-01-%02dT00:00:00Z" % (k + 1), "mean_pct": v} for k, v in enumerate(vals)]
            with mock.patch.object(R, "scan_events", return_value=ev):
                out = R.FNS[reg["fn"]](reg, {"days": []})
            self.assertEqual((out["_verdict"], out["_n_trades"]), (want, 8))


if __name__ == "__main__":
    unittest.main()
