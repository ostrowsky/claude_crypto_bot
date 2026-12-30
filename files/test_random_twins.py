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


class Readout(unittest.TestCase):
    r = {"window_from": "2026-12-27", "criteria": {"net_floor": -1.5}}

    def verdict(self, twins, net=2.):
        ev = [{"sym": "AUSDT", "ms": 1, "net": net + i % 3, "market": .5, "buy_ms": i * 7 * 86_400_000} for i in range(50)]
        k = {"side_effect": twins} if isinstance(twins, Exception) else {"return_value": twins}
        with mock.patch.object(R, "scan_events", return_value=ev), mock.patch.object(W, "compare", **k):
            return R.readout_trend_signals(self.r, {"days": []})

    def test_keep_needs_the_draws(self):
        t = {"n": 50, "held": 3, "own": 1., "mean": .4, "above": .85}
        x = self.verdict(t)
        self.assertEqual((x["_verdict"], x["random"]), ("KEEP", t))
        self.assertGreater(x["sees"], 0)
        self.assertEqual(self.verdict({**t, "above": .79})["_verdict"], "INCONCLUSIVE")
        self.assertEqual(self.verdict(None)["_verdict"], "INCONCLUSIVE")
        y = self.verdict(ValueError("no candles"))
        self.assertEqual(y["_verdict"], "INCONCLUSIVE")
        self.assertIn("no candles", y["random_error"])
        self.assertEqual(self.verdict(None, net=-4.)["_verdict"], "ROLLBACK_SUGGESTED")

    def test_an_undecided_look_goes_on(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "reg.json"
            r = {**self.r, "id": "Z", "title": "z", "kind": "computed", "fn": "readout_trend_signals", "due": "2027-06-27", "looks": ["2027-06-27", "2029-06-27"], "min_days": 0, "min_trades": 1}
            q.write_text(json.dumps({"readouts": [r]}), encoding="utf-8")
            res = {"days": 9, "_n_trades": 50, "_verdict": "INCONCLUSIVE"}
            with mock.patch.object(R, "load_registry", return_value=[r]), mock.patch.object(R, "comparable_days", return_value=[]), \
                    mock.patch("_compute_early_capture.load_uptime", return_value=(None, None, None)), mock.patch.dict(R.FNS, {"readout_trend_signals": lambda *_: dict(res)}):
                go = lambda day: R.run(day, q, Path(d) / "out", use_llm=False)[0]       # noqa: E731
                self.assertEqual((go("2027-06-26")["status"], go("2027-06-26")["due"]), ("COLLECTING", "2027-06-27"))
                x = go("2027-06-28")
                self.assertEqual((x["status"], x["due"], x["final"]), ("COLLECTING", "2029-06-27", False))
                self.assertEqual(go("2027-06-29")["due"], "2029-06-27")
                x = go("2029-06-27")
                self.assertEqual((x["status"], x["final"]), ("INCONCLUSIVE", True))


if __name__ == "__main__":
    unittest.main()
