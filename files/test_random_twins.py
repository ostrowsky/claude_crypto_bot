"""Tests of files/random_twins.py (start-random-twins-1230-spec.md), written before the code."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import random_twins as W          # noqa: E402
import readouts as R              # noqa: E402

BAR, N, E = W.C.BAR_MS, 1000, 900
T0 = 1_700_006_400_000 // BAR * BAR


def coin(seed, n=N, turnover=6e6, after=0.):
    g = np.random.default_rng(seed)
    r = g.normal(0, .012, n)
    r[E:] = g.normal(after, .004, n - E) if after else r[E:]
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100., c[:-1]]
    return {"t": T0 + np.arange(N - n, N, dtype=np.int64) * BAR, "o": o, "h": np.maximum(o, c) * 1.003, "l": np.minimum(o, c) / 1.003, "c": c, "q": np.full(n, turnover / 6)}


class Twins(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)
        self.core = [f"C{i}USDT" for i in range(30)]
        for i, s in enumerate(self.core):
            self.put(s, coin(i))
        self.put("UPUSDT", coin(50, after=.01))
        self.put("DOWNUSDT", coin(51, after=-.01))
        self.core += ["UPUSDT", "DOWNUSDT"]
        for i in range(12):
            self.put(f"X{i}USDT", coin(100 + i))
        self.put("THINUSDT", coin(200, turnover=1e4))
        self.put("YOUNGUSDT", coin(201, n=300))
        self.ms = T0 + E * BAR

    def put(self, s, b):
        np.savez(self.d / f"{s}.npz", **b)

    def run_(self, buys, **k):
        return W.compare(buys, self.core, self.d, **k)

    def test_rise_and_fall(self):
        a, b = self.run_([("UPUSDT", self.ms, False)]), self.run_([("DOWNUSDT", self.ms, False)])
        self.assertGreaterEqual(a["above"], .8)                     # exit B sells it after 10 bars, so a few luckier coins are above
        self.assertLessEqual(b["above"], .1)
        self.assertGreater(a["own"], a["mean"])
        self.assertEqual((a["n"], a["held"], b["held"]), (1, 0, 0))

    def test_held_is_counted_at_the_last_close(self):
        ms = T0 + (N - 2) * BAR
        x, z = self.run_([("UPUSDT", ms, False)]), W.Table(self.core, self.d, ms)
        self.assertEqual((x["n"], x["held"]), (1, 1))
        ret = lambda s: z.s[s]["c"][-1] / z.s[s]["o"][-2] * W.C.KEEP - 1       # noqa: E731
        self.assertAlmostEqual(x["own"], 100 * (ret("UPUSDT") - np.mean([ret(s) for s in self.core])), 2)

    def test_random_pick_is_inside(self):
        rng, v = np.random.default_rng(5), []
        for _ in range(12):
            v.append(self.run_([(self.core[int(rng.integers(30))], T0 + int(rng.integers(700, 880)) * BAR, False) for _ in range(6)])["above"])
        self.assertGreater(np.mean(v), .2)
        self.assertLess(np.mean(v), .8)

    def test_edge_by_hand(self):
        ms = [self.ms, self.ms + 60 * BAR]
        x, z = self.run_([("UPUSDT", ms[0], False), ("X3USDT", ms[0], True), ("C4USDT", ms[1], False)]), W.Table(self.core, self.d, self.ms)
        d = [z.result(c, m)[0] - np.mean([z.result(k, m)[0] for k in z.pool(m, o)]) for c, m, o in (("UPUSDT", ms[0], False), ("X3USDT", ms[0], True), ("C4USDT", ms[1], False))]
        self.assertAlmostEqual(x["edge"], np.mean(d), 2)
        self.assertEqual((x["n"], x["not_counted"]), (3, 0))
        self.assertLessEqual(x["edge80"][0], x["edge80"][1])

    def test_level_and_what_it_sees(self):
        g, hit = np.random.default_rng(3), {0.: 0, 1.: 0}
        for _ in range(400):
            v = g.normal(0, 1, 60)
            see = W.weekly(v, np.arange(60))["sees"]
            for k in hit:
                hit[k] += W.weekly(v + k * see, np.arange(60))["p"] >= .8
        self.assertAlmostEqual(hit[0.] / 400, .2, delta=.06)
        self.assertAlmostEqual(hit[1.] / 400, .8, delta=.06)

    def test_waves_widen_the_interval(self):
        g = np.random.default_rng(4)
        v = np.repeat(g.normal(0, 1, 30), 10)
        a, b = W.weekly(v, np.arange(300)), W.weekly(v, np.repeat(np.arange(30), 10))
        self.assertGreater(b["sees"], 2 * a["sees"])

    def test_same_sale_as_the_live_rule(self):
        import trend_signals as TS
        z = W.Table(self.core, self.d, self.ms)
        for s in self.core[:12] + ["X1USDT", "DOWNUSDT"]:
            with np.load(self.d / f"{s}.npz") as q:
                b = {k: q[k] for k in q.files}
            g = z.s[s]
            e = z._at(s, self.ms)
            r, live = W.C.exit_b(g, e), TS.sale(b, None, self.ms, float(g["o"][e]))
            self.assertEqual(int(g["t"][r["x"]]) if r["x"] >= 0 else None, live["ms"] if live else None)

    def test_a_lost_purchase_is_counted(self):
        b = coin(3)
        k = np.r_[np.arange(920), np.arange(960, N)]                # a gap of 40 bars after the purchase
        self.put("C3USDT", {q: v[k] for q, v in b.items()})
        x = self.run_([("C3USDT", self.ms, False), ("UPUSDT", self.ms, False)])
        self.assertEqual((x["n"], x["not_counted"]), (1, 1))

    def test_groups(self):
        z = W.Table(self.core, self.d, self.ms)
        self.assertEqual(set(z.pool(self.ms, False)), set(self.core))
        self.assertEqual(set(z.pool(self.ms, True)), {f"X{i}USDT" for i in range(12)})

    def test_later_candles_do_not_choose(self):
        a = W.Table(self.core, self.d, self.ms).pool(self.ms, True)
        b = coin(200, turnover=1e4)
        b["q"][E:] = 1e9
        self.put("THINUSDT", b)
        self.assertEqual(W.Table(self.core, self.d, self.ms).pool(self.ms, True), a)

    def test_same_seed_and_nothing_to_compare(self):
        k = [("UPUSDT", self.ms, False), ("X1USDT", self.ms, True)]
        self.assertEqual(self.run_(k), self.run_(k))
        self.assertIsNone(self.run_([]))
        self.assertIsNone(self.run_([("UPUSDT", T0 + N * BAR, False)]))        # its first bar is not closed yet


def twins(**k):
    return {"n": 50, "not_counted": 0, "held": 3, "own": 1., "edge": .6, "edge80": [.1, 1.1], "p": .85, "sees": .8, "mean": .4, "above": .85, **k}


class Readout(unittest.TestCase):
    r = {"id": "Z", "title": "z", "kind": "computed", "fn": "readout_trend_signals", "window_from": "2026-12-27", "criteria": {"net_floor": -1.5},
         "due": "2027-06-27", "looks": ["2027-06-27", "2029-06-27"], "min_days": 0, "min_trades": 1}

    def res(self, tw, net=2., market=.5, r=None, compare=None):
        ev = [{"sym": "AUSDT", "ms": 1, "net": net + i % 3, "market": market, "buy_ms": i * 7 * 86_400_000} for i in range(50)]
        ev += [{**ev[0], "sym": "BUSDT", "outside": True}]
        k = compare or ({"side_effect": tw} if isinstance(tw, Exception) else {"return_value": tw})
        with mock.patch.object(R, "scan_events", return_value=ev), mock.patch.object(W, "compare", **k) as c:
            out = R.readout_trend_signals(r or self.r, {"days": []})
        self.buys = c.call_args[0][0]
        return out

    def test_edge_decides(self):
        x = self.res(twins())
        self.assertEqual((x["_verdict"], x["random"], x["sold"]), ("KEEP", twins(), 50))
        self.assertEqual({b[0] for b in self.buys}, {"AUSDT"})
        self.assertEqual(self.res(twins(), market=9.)["_verdict"], "KEEP")                      # behind the core basket, ahead of its own group
        self.assertEqual(self.res(twins(p=.79))["_verdict"], "INCONCLUSIVE")
        self.assertEqual(self.res(twins(), net=-1.2)["_verdict"], "INCONCLUSIVE")               # mean net -0.2
        self.assertEqual(self.res(twins(edge80=[-1., -.1], p=.02))["_verdict"], "ROLLBACK_SUGGESTED")
        self.assertEqual(self.res(twins(), net=-4.)["_verdict"], "ROLLBACK_SUGGESTED")
        with self.assertRaises(RuntimeError):
            self.res(None)
        with self.assertRaises(PermissionError):
            self.res(PermissionError("busy"))

    def runs(self, answers, days):
        """Runs of consecutive days in one folder; an answer is a verdict or an exception."""
        import json
        out, it = [], iter(answers)

        def fn(*_):
            a = next(it)
            if isinstance(a, Exception):
                raise a
            return {"days": 9, "_n_trades": 50, "net": .3, "_verdict": a}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(R, "load_registry", return_value=[self.r]), mock.patch.object(R, "comparable_days", return_value=[]), \
                mock.patch("_compute_early_capture.load_uptime", return_value=(None, None, None)), mock.patch.dict(R.FNS, {"readout_trend_signals": fn}):
            for day in days:
                x = R.run(day, Path(d) / "r.json", Path(d) / "out", use_llm=False)[0]
                out.append((json.loads(json.dumps(x)), R.render_block([x], day) or ""))
        return out

    def test_an_undecided_look_goes_on(self):
        I = "INCONCLUSIVE"
        x = self.runs([I] * 4, ["2027-06-26", "2027-06-28", "2027-06-29", "2029-06-27"])
        self.assertEqual([(a["status"], a["due"], a["final"]) for a, _ in x],
                         [("COLLECTING", "2027-06-27", False), ("COLLECTING", "2029-06-27", False), ("COLLECTING", "2029-06-27", False), (I, "2029-06-27", True)])
        k = x[2][0]["looked"]
        self.assertEqual((len(k), k[0]["date"], k[0]["verdict"], k[0]["result"]["net"]), (1, "2027-06-28", I, .3))
        self.assertNotIn("взгляд", x[0][1])
        self.assertIn("взгляд 2027-06-28: не доказано", x[1][1])
        self.assertIn("взгляд 2027-06-28: не доказано", x[2][1])

    def test_an_error_uses_up_no_look(self):
        x = self.runs([PermissionError("busy"), "KEEP"], ["2027-06-27", "2027-06-28"])
        self.assertEqual([a["status"] for a, _ in x], ["ERROR", "KEEP"])

    def test_second_look_a_year_later(self):
        x = self.runs(["INCONCLUSIVE", "KEEP", "KEEP"], ["2029-01-10", "2029-06-28", "2030-01-10"])
        self.assertEqual([(a["status"], a["due"]) for a, _ in x], [("COLLECTING", "2030-01-10"), ("COLLECTING", "2030-01-10"), ("KEEP", "2030-01-10")])

    def test_report_names_the_next_look(self):
        import bot_health_report as H
        with mock.patch.object(R, "load_registry", return_value=[self.r]), mock.patch.object(R, "load_latest", return_value=[{"id": "Z", "due": "2029-06-27", "looked": [{}]}]):
            self.assertEqual(H._registered_checks()["Z"]["due"], "2029-06-27")

    def test_registry(self):
        reg = {r["id"]: r for r in R.load_registry()}
        for i in ("TREND-SIGNALS", "TREND-SIGNALS-ALL"):
            self.assertEqual((len(reg[i]["looks"]), reg[i]["looks"][0]), (2, reg[i]["due"]))
            self.assertIn("80%", reg[i]["criteria"]["keep"])


if __name__ == "__main__":
    unittest.main()
