"""LH: positions rebuilt from fills and the single look (leader-positions-history-lh-1219-spec.md §5). Written before the code."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import leader_history as G

H, DAY = 3_600_000, 86_400_000
M0 = G.month_ms("2025-07")


def acc(fills, now=None, end=None):
    """fills: coin -> [(t, startPosition, px)]"""
    ts = [f[0] for v in fills.values() for f in v]
    return {"first": min(ts) if ts else None, "complete": True, "fills": fills, "now": now or {}}


class TestRebuild(unittest.TestCase):
    def test_position_rule(self):
        a = acc({"BTC": [(100, 0.0, 1), (200, 2.0, 1), (300, -1.0, 1)]}, {"BTC": 5.0, "ETH": -3.0})
        self.assertEqual(G.position_at(a, 150), {"BTC": 2.0, "ETH": -3.0})
        self.assertEqual(G.position_at(a, 200), {"BTC": -1.0, "ETH": -3.0})          # the fill at 200 has happened
        self.assertEqual(G.position_at(a, 300), {"BTC": 5.0, "ETH": -3.0})
        self.assertEqual(G.position_at(a, 50), {"ETH": -3.0})

    def test_covered(self):
        a = acc({"BTC": [(M0 - 5, 0.0, 1)]})
        self.assertTrue(G.covered(a, M0))
        self.assertFalse(G.covered(a, M0 - 10))
        self.assertFalse(G.covered({**a, "complete": False}, M0))
        self.assertFalse(G.covered(None, M0))

    def test_cohort_is_causal(self):
        P = {f"a{i}": [[M0 - 40 * DAY, 0.0], [M0 - DAY, 1e6 * (i - 5)], [M0 + DAY, -1e9 * (i - 5)]] for i in range(11)}
        w, l = G.ranked(P, M0)
        self.assertEqual(w[:2], ["a10", "a9"])
        self.assertEqual(l[:2], ["a0", "a1"])
        self.assertNotIn("a5", w + l)
        P["a3"][2][1] = 7e12
        self.assertEqual(G.ranked(P, M0), (w, l))
        P["a10"] = [[M0 - 60 * DAY, 9e9]]                                              # a stale history is not used
        self.assertNotIn("a10", G.ranked(P, M0)[0])

    def test_mapping(self):
        px = lambda s, t: {"AUSDT": 10.0, "PEPEUSDT": 0.001, "XUSDT": 3.0}.get(s)
        A = [acc({"A": [(1, 0, 10.1)], "kPEPE": [(1, 0, 1.01)], "X": [(1, 0, 9.0)], "Z": [(1, 0, 1.0)], "xyz:A": [(1, 0, 10.0)]})]
        self.assertEqual(G.mapping(A, px), {"A": "AUSDT", "kPEPE": "PEPEUSDT"})

    def test_download_pages_and_truncation(self):
        fills = [{"coin": "BTC", "time": 1000 + i, "startPosition": str(i), "px": "1"} for i in range(25)]
        fills.append({"coin": "@107", "time": 2000, "startPosition": "9", "px": "1"})

        def api(b):
            if b["type"] == "clearinghouseState":
                return {"assetPositions": [{"position": {"coin": "BTC", "szi": "7"}}]}
            return [f for f in fills if f["time"] >= b["startTime"]][:10]
        a = G.download("u", api, now=3000)
        self.assertTrue(a["complete"])
        self.assertEqual((a["first"], len(a["fills"]["BTC"]), a["now"], list(a["fills"])), (1000, 25, {"BTC": 7.0}, ["BTC"]))
        self.assertFalse(G.download("u", api, now=3000, max_pages=2)["complete"])

    def test_fast_account_costs_one_page(self):
        n, t = [], G.month_ms(G.MONTHS[-1]) + 1
        def api(b):
            n.append(b["type"])
            return {"assetPositions": []} if b["type"] == "clearinghouseState" else [{"coin": "BTC", "time": t, "startPosition": "0", "px": "1"}]
        self.assertFalse(G.download("u", api, now=t + 9)["complete"])
        self.assertEqual(n, ["userFillsByTime", "clearinghouseState"])

    def test_store_is_resumable(self):
        with tempfile.TemporaryDirectory() as t:
            f, n = Path(t) / "x.jsonl", []
            G.fill_store(f, ["a", "b"], lambda u: n.append(u) or {"u": 1}, threads=1)
            with f.open("a") as h:
                h.write('{"k": "c", "v"')                                              # a cut line
            G.fill_store(f, ["a", "b", "c"], lambda u: n.append(u) or {"u": 1}, threads=1)
            self.assertEqual(n, ["a", "b", "c"])
            self.assertEqual(sorted(G.read_store(f)), ["a", "b", "c"])


class TestLook(unittest.TestCase):
    def build(self, edge, seed=1, coins=30, months=("2025-07", "2025-08")):
        r = np.random.default_rng(seed)
        days = [M0 + d * DAY for d in range(62)]
        sgn = r.choice([-1, 1], (62, coins))
        ret = 0.02 * r.normal(size=(62, coins)) + edge * sgn
        lvl = 100 * np.cumprod(1 + ret, 0)

        def price(s, t):
            d = (t - H - M0) // DAY                                                    # 01:00 of day d: returns of days < d are in
            return 100.0 if d <= 0 else float(lvl[min(d, 62) - 1][int(s[1:-4])])
        A = {}
        for i in range(60):
            z = 1 if i < 35 else -1
            f = {f"C{c}": [(M0 - 3 * DAY, 0.0, 100.0)] + [(days[d] + 2 * H, float(z * sgn[d][c]), price(f"C{c}USDT", days[d] + 2 * H))
                                                       for d in range(62)] for c in range(coins) if (c + i) % 3}
            A[f"u{i}"] = acc(f)
        co = {m: {"winners": [f"u{i}" for i in range(35)], "losers": [f"u{i}" for i in range(35, 60)]} for m in months}
        return G.evaluate(A, co, price, {f"C{c}": f"C{c}USDT" for c in range(coins)}, need=50)

    def test_planted_effect(self):
        r = self.build(0.02)
        self.assertEqual(r["verdict"], "PROMISING")
        self.assertEqual(r["days"], 62)
        self.assertGreater(r["ic_resid"]["lo"], 0)

    def test_noise(self):
        self.assertIn(self.build(0.0)["verdict"], ("NOT_CONFIRMED", "INCONCLUSIVE"))

    def test_thin_month_is_dropped(self):
        A = {f"u{i}": acc({"BTC": [(M0 - 9, 0.0, 1)]}) for i in range(300)}
        P = {f"u{i}": [[M0 - DAY, 1e6 * (150 - i) + 1]] for i in range(300)}
        c = G.cohorts(P, A, ["2025-07"])
        self.assertEqual((len(c["2025-07"]["winners"]), len(c["2025-07"]["losers"])), (151, 120))
        self.assertEqual(G.cohorts(P, dict(list(A.items())[:20]), ["2025-07"]), {})

    def test_one_look(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "r.json"
            f.write_text('{"verdict": "X"}')
            with self.assertRaises(RuntimeError):
                G.save_once(f, {"verdict": "Y"})

    def test_runs_as_script(self):
        r = subprocess.run([sys.executable, "-B", G.__file__], capture_output=True, cwd=str(Path(G.__file__).parents[1]))
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
