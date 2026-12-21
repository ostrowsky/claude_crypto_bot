"""Tests of the P6 forward journal (p6-new-data-1218-spec.md section 5)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_core as P                                                     # noqa: E402
import p6_journal as J                                                  # noqa: E402
from test_p6_core import walk                                           # noqa: E402

B = P.BAR_MS
COINS = ("AAAUSDT", "BBBUSDT", "CCCUSDT")


class Market:
    """Three coins of random bars; the running bar is served with its open and a moving last price."""

    def __init__(self, n=2600):
        self.x = {c: walk(n, 10 + k, .015) for k, c in enumerate(COINS)}
        self.fail, self.calls = set(), 0

    def fetch(self, now):
        def f(sym, start, limit):
            self.calls += 1
            if sym in self.fail:
                raise OSError("network")
            b, cur = self.x[sym], now // B
            out = []
            for i in range(max(0, start // B), min(len(b["t"]), cur + 1)):
                r = [int(b["t"][i])] + [float(b[k][i]) for k in "ohlcq"] + [float(b["q"][i]) / 2, 10]
                if i == cur:
                    r[2:5] = [r[1] * 1.3, r[1] * .7, r[1] * 1.1]         # garbage of an unfinished bar
                out.append(r)
            return out[:limit]
        return f


def step(d, m, i, minute=2, **k):
    now = i * B + minute * 60_000
    return J.run_step(now, d, fetch=m.fetch(now), universe=lambda: list(COINS), extras=k.pop("extras", lambda s, t: {"x": 1}),
                      enabled=True, **k)


class Journal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.m = Market()

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, kind):
        return [r for r in J.ledger(self.d).rows() if r["kind"] == kind]

    def expected(self, i0, i1):
        out = []
        for c in COINS:
            b = {k: v[i0 - 1000:i1 + 1].copy() for k, v in self.m.x[c].items()}
            for k in "hlc":
                b[k][-1] = b["o"][-1]
            out += [(int(b["t"][i]), c) for i in P.entries(P.prepare(b))["signal"] if b["t"][i] > i0 * B]
        return sorted(out)

    def test_live_signals_equal_an_independent_replay(self):
        for i in range(1200, 1320):
            step(self.d, self.m, i)
        got = sorted((r["t"], r["sym"]) for r in self.rows("signal"))
        self.assertGreaterEqual(len(got), 3)
        self.assertEqual(got, self.expected(1200, 1319))
        self.assertTrue(all(r["lag_sec"] == 120 for r in self.rows("signal")))
        x = self.m.x[got[0][1]]
        self.assertEqual(self.rows("signal")[0]["open"], float(x["o"][self.rows("signal")[0]["t"] // B]))

    def test_second_run_on_the_same_bar_fetches_and_writes_nothing(self):
        step(self.d, self.m, 1200)
        n, size = self.m.calls, (self.d / "ledger.jsonl").stat().st_size
        step(self.d, self.m, 1200, minute=40)
        self.assertEqual((self.m.calls, (self.d / "ledger.jsonl").stat().st_size), (n, size))

    def test_network_failure_is_retried_and_the_late_signal_keeps_its_lag(self):
        step(self.d, self.m, 1200)
        t, c = next(x for x in self.expected(1200, 1500) if x[0] > 1201 * B)
        i = t // B
        for j in range(1201, i):
            step(self.d, self.m, j)
        self.m.fail = {c}
        r = step(self.d, self.m, i)
        self.assertEqual(r["failed"], 1)
        self.assertFalse([x for x in self.rows("signal") if (x["t"], x["sym"]) == (t, c)])
        self.m.fail = set()
        step(self.d, self.m, i, minute=32)
        s = [x for x in self.rows("signal") if (x["t"], x["sym"]) == (t, c)]
        self.assertEqual([x["lag_sec"] for x in s], [32 * 60])

    def test_status_and_ledger_never_show_a_return_before_the_look(self):
        for i in range(1200, 1400, 12):
            r = step(self.d, self.m, i)
        self.assertEqual(r["status"], "COLLECTING")
        text = (self.d / "READOUT_P6.json").read_text() + (self.d / "ledger.jsonl").read_text()
        for w in ('"net"', '"early"', '"mean"', '"win"', '"px_out"'):
            self.assertNotIn(w, text)
        self.assertTrue(self.rows("exit"))
        self.assertEqual(set(self.rows("exit")[0]) & {"why", "t_exit"}, {"why", "t_exit"})

    def test_exit_b_is_logged_once_per_signal_without_a_return(self):
        import p6_depth as D
        for i in range(1200, 1400):
            step(self.d, self.m, i)
        got = {(r["sym"], r["t"]): r["t_exit"] for r in self.rows("exit_b")}
        self.assertTrue(got)
        self.assertEqual(len(got), len(self.rows("exit_b")))
        self.assertNotIn("net", self.rows("exit_b")[0])
        want = {}
        for c in COINS:
            b = {k: v[200:1400].copy() for k, v in self.m.x[c].items()}
            for k in "hlc":
                b[k][-1] = b["o"][-1]
            s = P.prepare(b)
            for e in P.entries(s)["signal"]:
                r = D.exit_b(s, e)
                if b["t"][e] > 1200 * B and r["x"] > 0:
                    want[c, int(b["t"][e])] = int(b["t"][r["x"]])
        self.assertEqual(got, want)

    def test_broken_chain_stops_recording(self):
        for i in range(1200, 1260):
            step(self.d, self.m, i)
        f = self.d / "ledger.jsonl"
        L = f.read_text().splitlines()
        L[0] = L[0].replace('"start"', '"stort"')
        f.write_text("\n".join(L) + "\n")
        r = step(self.d, self.m, 1261)
        self.assertEqual(r["status"], "ANOMALY")
        self.assertEqual(len(f.read_text().splitlines()), len(L))

    def test_a_revised_stored_bar_is_an_anomaly_and_the_store_keeps_the_first_version(self):
        step(self.d, self.m, 1200)
        old = float(self.m.x["AAAUSDT"]["c"][1199])
        self.m.x["AAAUSDT"]["c"][1199] = old * 1.01
        r = step(self.d, self.m, 1201)
        self.assertTrue(any("revised" in a for a in r["anomalies"]))
        self.assertEqual(J.load_bars(self.d, "AAAUSDT")["c"][-2], old)

    def test_extras_failure_does_not_lose_the_signal(self):
        def bad(sym, t):
            raise OSError("down")
        for i in range(1200, 1400, 20):
            step(self.d, self.m, i, extras=bad)
        s = self.rows("signal")
        self.assertTrue(s and all(x["inputs"] is None for x in s))

    def test_disabled_does_nothing(self):
        self.assertEqual(J.run_step(0, self.d, enabled=False), {"enabled": False})
        self.assertFalse((self.d / "ledger.jsonl").exists())

    def test_one_look_frozen(self):
        self.assertIsNone(J.take_look({"resolved": J.MIN_N - 1, "weeks": 99}, lambda: 1 / 0, self.d))
        self.assertIsNone(J.take_look({"resolved": J.MIN_N, "weeks": J.MIN_WEEKS - 1}, lambda: 1 / 0, self.d))
        a = J.take_look({"resolved": J.MIN_N, "weeks": J.MIN_WEEKS}, lambda: {"verdict": "X"}, self.d)
        b = J.take_look({"resolved": J.MIN_N + 5, "weeks": 99}, lambda: {"verdict": "Y"}, self.d)
        self.assertEqual((a["verdict"], b["verdict"]), ("X", "X"))
        self.assertEqual(json.loads((self.d / "LOOK_P6.json").read_text())["verdict"], "X")


class Look(unittest.TestCase):
    def test_confirmed_needs_both_controls(self):
        good, zero, bad = {"lo": .02, "hi": .12}, {"lo": -1., "hi": 5.}, {"lo": -2., "hi": 2.}
        self.assertEqual(J.verdict(good, {"lo": .5, "hi": 6.}), "CONFIRMED")
        self.assertEqual(J.verdict(good, zero), "INCONCLUSIVE")
        self.assertEqual(J.verdict(good, bad), "NOT_CONFIRMED")
        self.assertEqual(J.verdict({"lo": -.02, "hi": .05}, {"lo": .5, "hi": 6.}), "NOT_CONFIRMED")
        self.assertEqual(J.verdict(good, {"lo": None, "hi": None}), "INCONCLUSIVE")

    def test_look_on_random_walks_reports_the_position_control(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "bars").mkdir()
            led, n = J.ledger(d), 0
            for k in range(30):
                b = walk(2200, 100 + k, .015)
                J._save_bars(d, "C%02dUSDT" % k, {**b, "tb": b["q"], "n": b["q"]})
                for e in P.entries(P.prepare(b))["signal"]:
                    if 1000 <= e < 2100:
                        led.append({"kind": "signal", "sym": "C%02dUSDT" % k, "t": int(b["t"][e])})
                        n += 1
            r = J.compute_look(d, 2200 * B)
            self.assertNotEqual(r["verdict"], "CONFIRMED")
            p = r["same_position_control"]
            self.assertGreater(p["matched"], .5 * n)
            self.assertLessEqual(p["matched"], n)
            self.assertLess(abs(p["early"]["mean"]), 12)


if __name__ == "__main__":
    unittest.main()
