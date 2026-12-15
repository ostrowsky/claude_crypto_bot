"""SIG-01 -- double Impulse Speed, forward shadow (sig01-double-impulse-shadow-1215-spec.md §8). Written BEFORE sig01.py.
Synthetic, offline.

Interface the tests fix:
  match(state, rows, speed_only) -> (state, confirmations)   rows sorted (ts, sym, bot, mode, tf)
  select(panel, sym, ts) -> {"ok", "reason" | "controls", "dist"}
  outcome(panel, sym, controls, ts) -> {"status": ok | pending | no_price | no_control_price, ...}
  Ledger(path).append(row) / .rows() / .verify()
  readout(rows, looks, now, log_age_h) -> (report, looks)
  run_step(now, logs, out_dir, fetch, enabled, ...)
panel = {"syms", "t0" (5m bar number of row 0), "o", "h", "l", "v"}
"""
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import sig01 as S

SP = "impulse_speed"
T = 1_780_000_200                       # a 5m boundary
assert T % 300 == 0


def batch(rows, speed_only=False):
    return S.match({}, sorted(set(rows)), speed_only)[1]


def mk(ns=12, n=420, seed=1):
    r = np.random.default_rng(seed)
    o = 100 * np.exp(np.cumsum(r.normal(0, .002, (n, ns)), 0))
    return {"syms": ["S%02dUSDT" % i for i in range(ns)], "t0": T // 300 - 300, "o": o, "h": o * 1.001, "l": o * .999,
            "v": np.full((n, ns), 20_000.) * (1 + np.arange(ns) / 10)}


class Match(unittest.TestCase):
    def test_pair_window_and_consumption(self):
        a = (T, "AUSDT", "G", SP, "15m")
        self.assertEqual(len(batch([a, (T + 3600, "AUSDT", "C", SP, "1h")])), 1)
        self.assertEqual(len(batch([a, (T + 3601, "AUSDT", "C", SP, "1h")])), 0)
        self.assertEqual(len(batch([a, (T + 60, "AUSDT", "G", SP, "15m")])), 0)       # the same bot never confirms itself
        self.assertEqual(len(batch([a, (T + 60, "BUSDT", "C", SP, "15m")])), 0)
        c = batch([a, (T + 60, "AUSDT", "C", SP, "1h"), (T + 120, "AUSDT", "G", SP, "15m")])
        self.assertEqual([x["ts"] for x in c], [T + 60])                                # both entries consumed
        self.assertEqual((c[0]["bots"], c[0]["modes"], c[0]["ts_first"]), ("GC", SP + "+" + SP, T))

    def test_pause_counts_any_mode(self):
        rows = [(T, "A", "G", "trend", ""), (T + 10, "A", "C", "trend", ""),
                (T + 7200, "A", "G", SP, ""), (T + 7210, "A", "C", SP, ""),
                (T + 14410, "A", "G", SP, ""), (T + 14411, "A", "C", SP, "")]
        self.assertEqual([x["ts"] for x in batch(rows)], [T + 10, T + 14411])
        self.assertEqual([x["ts"] for x in batch(rows, True)], [T + 7210])              # 14411 is inside its pause

    def test_interposed_mode_differs(self):
        rows = [(T, "A", "G", SP, ""), (T + 5, "A", "G", "trend", ""), (T + 9, "A", "C", SP, "")]
        self.assertEqual(batch(rows)[0]["modes"], "trend+" + SP)
        self.assertEqual(batch(rows, True)[0]["modes"], SP + "+" + SP)

    def test_incremental_equals_batch(self):
        r = random.Random(3)
        rows = sorted({(T + r.randrange(90_000), r.choice("ABC"), r.choice("GC"), r.choice([SP, SP, "trend"]), "")
                       for _ in range(400)})
        for only in (False, True):
            st, got, i = {}, [], 0
            while i < len(rows):
                k = r.randint(1, 9)
                st, c = S.match(json.loads(json.dumps(st)), rows[i:i + k], only)
                got += c
                i += k
            self.assertEqual(got, batch(rows, only))
            self.assertGreater(len(got), 5)


class Select(unittest.TestCase):
    def test_future_does_not_matter(self):
        p, ts = mk(), T + 130
        a = S.select(p, "S05USDT", ts)
        self.assertTrue(a["ok"])
        self.assertEqual(len(set(a["controls"])), 5)
        self.assertNotIn("S05USDT", a["controls"])
        c1 = ts // 300 - p["t0"]                                                  # open of this bar is known, its volume not
        q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
        q["o"][c1 + 1:] = np.nan
        for k in ("h", "l", "v"):
            q[k][c1:] = np.nan
        self.assertEqual(S.select(q, "S05USDT", ts), a)

    def test_liquidity(self):
        p, ts = mk(), T + 130
        c = ts // 300 - 1 - p["t0"]
        p["v"][c - 11, 5] = 999
        self.assertEqual(S.select(p, "S05USDT", ts)["reason"], "illiquid")
        p = mk()
        p["v"][c - 12, 5] = 0                                                     # outside the 12 bars
        self.assertTrue(S.select(p, "S05USDT", ts)["ok"])
        p["v"][c - 11:c + 1, 5] = 4999
        self.assertEqual(S.select(p, "S05USDT", ts)["reason"], "illiquid")
        p = mk()
        p["v"][c, :8] = 0
        self.assertEqual(S.select(p, "S09USDT", ts)["reason"], "few_controls")
        self.assertEqual(S.select(p, "ZZZUSDT", ts)["reason"], "illiquid")

    def test_gap_disqualifies(self):
        p, ts = mk(), T + 130
        a = S.select(p, "S05USDT", ts)["controls"][0]
        p["o"][100, p["syms"].index(a)] = np.nan
        self.assertNotIn(a, S.select(p, "S05USDT", ts)["controls"])


class Outcome(unittest.TestCase):
    def setUp(self):
        self.p, self.ts = mk(), T + 130
        self.p["o"][:] = 100.
        self.p["h"][:] = 103.
        self.p["l"][:] = 98.
        self.i = self.ts // 300 + 2 - self.p["t0"]
        self.c = ["S00USDT", "S01USDT", "S02USDT", "S03USDT", "S04USDT"]

    def out(self):
        return S.outcome(self.p, "S05USDT", self.c, self.ts)

    def marks(self, bp, j=5):
        for k, b in zip((12, 24, 36, 48), bp):
            self.p["o"][self.i + k, j] = 100 * (1 + b / 1e4)

    def test_hit(self):
        for bp, hit in (((30, 30, 0, 30), 1), ((30, 30, 30, 21), 0), ((0, 0, 30, 30), 0), ((0, 30, 30, 30), 1),
                        ((22, 22, 30, 30), 0)):
            self.marks(bp)
            self.assertEqual(self.out()["hit"], hit, bp)
        self.marks((30,) * 4, 0)
        o = self.out()
        self.assertAlmostEqual(o["control_hit"], .2)
        self.assertAlmostEqual(o["ret_bp"], 30, places=6)
        self.assertAlmostEqual(o["control_bp"], 6, places=6)
        self.assertAlmostEqual(o["mfe_bp"], 300, places=6)
        self.assertAlmostEqual(o["mae_bp"], -200, places=6)

    def test_no_volume_and_pending(self):
        self.p["v"][self.i + 24, 5] = 0
        self.assertEqual(self.out()["status"], "no_price")
        self.p = mk()
        self.p["v"][self.i + 24, 0] = 0
        self.p["v"][self.i, 1] = 0
        self.assertEqual(self.out()["n_controls"], 3)
        self.p["v"][self.i, 2] = 0
        self.assertEqual(self.out()["status"], "no_control_price")
        for k in ("o", "h", "l", "v"):
            self.p[k] = self.p[k][:self.i + 48]
        self.assertEqual(self.out()["status"], "pending")


class Chain(unittest.TestCase):
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ledger.jsonl"
            for i in range(4):
                S.Ledger(f).append({"kind": "x", "i": i})
            self.assertTrue(S.Ledger(f).verify())
            good = f.read_bytes()
            f.write_bytes(good.replace(b'"i": 1', b'"i": 7'))
            self.assertFalse(S.Ledger(f).verify())
            L = good.splitlines(True)
            f.write_bytes(b"".join(L[:1] + L[2:]))
            self.assertFalse(S.Ledger(f).verify())


def ledger_rows(n, hit, ctl, pending=(), day=5, start=T):
    r = [{"kind": "start", "ts": start}]
    for i in range(n):
        ts = start + i * 86400 // day
        r.append({"kind": "signal", "stream": "main", "id": "m%d" % i, "ts": ts, "versions": {"v": 1}})
        if i not in pending:
            h = hit(i)
            r.append({"kind": "outcome", "stream": "main", "id": "m%d" % i, "ts": ts, "hit": h, "control_hit": ctl,
                      "d": h - ctl, "ret_bp": 10., "control_bp": 0.})
    return r


class Readout(unittest.TestCase):
    AGE = {"G": 1., "C": 1.}

    def ro(self, rows, looks=None, now=T + 300 * 86400, age=None):
        return S.readout(rows, looks or [], now, age or self.AGE)

    def test_blind_before_200(self):
        rep, looks = self.ro(ledger_rows(199, lambda i: i % 2, .2))
        self.assertEqual(rep["status"], "COLLECTING")
        self.assertEqual(looks, [])
        txt = json.dumps(rep)
        for w in ("hit", "ret_bp", "control_bp", "mean", '"z"', '"d"'):
            self.assertNotIn(w, txt)

    def test_confirmed_and_frozen(self):
        rows = ledger_rows(200, lambda i: i % 2, .2)
        rep, looks = self.ro(rows)
        self.assertEqual((rep["status"], looks[0]["n"], looks[0]["bound"]), ("CONFIRMED", 200, 3.96))
        rep2, looks2 = self.ro(ledger_rows(230, lambda i: 0, .2), looks)
        self.assertEqual(looks2, looks)
        self.assertEqual(rep2["status"], "CONFIRMED")

    def test_waits_for_earlier_pending(self):
        rep, looks = self.ro(ledger_rows(260, lambda i: i % 2, .2, pending=(7,)))
        self.assertEqual((rep["status"], looks), ("COLLECTING", []))

    def test_first_n_by_signal_time(self):
        a, b = ledger_rows(260, lambda i: i % 2, .2), ledger_rows(260, lambda i: i % 2 if i < 200 else 0, .2)
        random.Random(1).shuffle(b)
        self.assertEqual(self.ro(a)[1][0]["mean"], self.ro(b)[1][0]["mean"])

    def test_futility_only_at_400(self):
        bad = lambda i: int(i % 10 == 0)
        self.assertEqual(self.ro(ledger_rows(399, bad, .3))[0]["status"], "COLLECTING")
        self.assertEqual(self.ro(ledger_rows(400, bad, .3))[0]["status"], "STOP_FUTILE")
        self.assertEqual(self.ro(ledger_rows(800, lambda i: int(i % 10 < 3), .29))[0]["status"], "NOT_CONFIRMED")

    def test_too_slow(self):
        end = S.REVIEW_TS
        r = ledger_rows(50, lambda i: 1, .2)
        self.assertEqual(self.ro(r, now=end - 1)[0]["status"], "COLLECTING")
        self.assertEqual(self.ro(r, now=end)[0]["status"], "TOO_SLOW")

    def test_anomalies(self):
        r = ledger_rows(40, lambda i: 1, .2, pending=range(6))
        r += [{"kind": "excluded", "stream": "main", "id": "m%d" % i, "ts": 0, "reason": "no_price"} for i in range(6)]
        self.assertTrue(any("no_price" in a for a in self.ro(r)[0]["anomalies"]))
        self.assertTrue(any("G" in a for a in self.ro(ledger_rows(3, lambda i: 1, 0), age={"G": 13., "C": 0.})[0]["anomalies"]))
        self.assertEqual(self.ro(ledger_rows(3, lambda i: 1, 0))[0]["anomalies"], [])

    def test_cluster_se(self):
        d, g = np.array([1., 1., 0., 0.]), np.array([1, 1, 2, 2])
        self.assertAlmostEqual(S.cluster_se(d, g), np.sqrt(2) / 4)

    def test_type_one_error(self):
        n = np.array([x[0] for x in S.LOOKS])
        b = np.array([x[1] for x in S.LOOKS])
        z = np.random.default_rng(5).normal(size=(2_000_000, 3)) * np.sqrt(np.diff(np.r_[0, n]))
        self.assertLessEqual(((np.cumsum(z, 1) / np.sqrt(n)) >= b).any(1).mean(), .0255)


class Step(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.logs = {b: self.d / (b + ".jsonl") for b in "GC"}
        self.p = mk(n=800)
        self.calls = 0
        for b in "GC":
            self.logs[b].write_bytes(b"")
            for i, s in enumerate(self.p["syms"]):                              # universe comes from the journals
                self.ev(b, T - 40_000 - i, s, "trend")

    def tearDown(self):
        self.tmp.cleanup()

    def ev(self, bot, ts, sym, mode=SP, end="\n"):
        import datetime as D
        iso = D.datetime.fromtimestamp(ts, D.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.logs[bot].open("ab") as f:
            f.write((json.dumps({"event": "entry", "sym": sym, "tf": "15m", "mode": mode, "ts": iso}) + end).encode())

    def fetch(self, sym, start_bar, end_bar):
        self.calls += 1
        p, j = self.p, self.p["syms"].index(sym)
        return [(t, *(p[k][t - p["t0"], j] for k in "ohlv")) for t in range(max(start_bar, p["t0"]), end_bar + 1)]

    def step(self, now, **kw):
        kw.setdefault("enabled", True)
        return S.run_step(now=now, logs=self.logs, out_dir=self.d / "out", fetch=self.fetch, spread=lambda s: 5.,
                          versions=lambda: {"v": 1}, **kw)

    def rows(self):
        return S.Ledger(self.d / "out" / "ledger.jsonl").rows()

    def test_disabled(self):
        self.step(T, enabled=False)
        self.assertFalse((self.d / "out").exists())

    def test_full_cycle(self):
        self.ev("G", T - 500, "S03USDT")
        self.ev("C", T - 400, "S03USDT")                                          # confirmed before the start: not recorded
        self.ev("G", T - 100, "S05USDT")                                          # warm-up leg
        self.step(T)
        self.assertEqual([r["kind"] for r in self.rows()], ["start"])
        self.assertEqual(self.calls, 0)
        self.ev("C", T + 130, "S05USDT")
        self.step(T + 170)                                                        # inside the 60 s settle time
        self.assertEqual(len(self.rows()), 1)
        self.step(T + 300)
        sig = [r for r in self.rows() if r["kind"] == "signal"]
        self.assertEqual({r["stream"] for r in sig}, {"main", "speed_only"})
        self.assertEqual((sig[0]["sym"], sig[0]["ts"], sig[0]["lag_sec"], sig[0]["observed_lag_sec"]),
                         ("S05USDT", T + 130, 230, 170))
        self.assertEqual(len(sig[0]["controls"]), 5)
        self.assertTrue(list((self.d / "out" / "panels").glob("*.npz")))
        n, c = len(self.rows()), self.calls
        self.step(T + 600)
        self.assertEqual((len(self.rows()), self.calls), (n, c))                  # nothing new, no request
        self.step(T + 130 + 51 * 300 + 400)
        out = [r for r in self.rows() if r["kind"] == "outcome"]
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0]["d"], out[0]["hit"] - out[0]["control_hit"])
        n = len(self.rows())
        self.step(T + 130 + 60 * 300 + 400)
        self.assertEqual(len(self.rows()), n)
        self.assertTrue(S.Ledger(self.d / "out" / "ledger.jsonl").verify())
        rep = json.loads((self.d / "out" / "READOUT_SIG01.json").read_text(encoding="utf-8"))
        self.assertEqual((rep["status"], rep["resolved"]), ("COLLECTING", 1))

    def test_partial_line_and_truncation(self):
        self.step(T)
        self.ev("G", T + 100, "S05USDT")
        self.ev("C", T + 130, "S05USDT", end="")                                   # half-written line
        self.step(T + 300)
        self.assertEqual(len(self.rows()), 1)
        with self.logs["C"].open("ab") as f:
            f.write(b"\n")
        self.step(T + 600)
        self.assertEqual(sum(r["kind"] == "signal" for r in self.rows()), 2)
        self.logs["G"].write_bytes(b"")
        self.step(T + 900)
        self.assertEqual([r["what"] for r in self.rows() if r["kind"] == "incident"],
                         ["late_event", "log_truncated"])                         # the half-written line came late (spec §5)
        self.step(T + 1200)
        self.assertEqual(sum(r["kind"] == "incident" for r in self.rows()), 2)

    def test_network_failure_retries(self):
        self.step(T)
        self.ev("G", T + 100, "S05USDT")
        self.ev("C", T + 130, "S05USDT")
        good, self.fetch = self.fetch, lambda *a: (_ for _ in ()).throw(OSError("net"))
        self.step(T + 300)
        self.assertEqual(len(self.rows()), 1)
        self.fetch = good
        self.step(T + 900)
        s = [r for r in self.rows() if r["kind"] == "signal"]
        self.assertEqual((len(s), s[0]["observed_lag_sec"]), (2, 770))

    def test_broken_chain_stops(self):
        self.step(T)
        f = self.d / "out" / "ledger.jsonl"
        f.write_bytes(f.read_bytes().replace(b"start", b"stort"))
        S.Ledger(f)
        rep = self.step(T + 300)
        self.assertEqual(rep["status"], "ANOMALY")


if __name__ == "__main__":
    unittest.main()
