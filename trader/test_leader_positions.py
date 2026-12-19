"""LP recorder and its single look (leader-positions-lp-1218-spec.md §5). Written before leader_positions.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

H = 3_600_000
T0 = 1_797_638_400_000 // (24 * H) * (24 * H)                     # a UTC midnight
COH = {"frozen": "x", "winners": [f"w{i}" for i in range(10)], "losers": [f"l{i}" for i in range(10)]}


def state(pos):
    return {"marginSummary": {"accountValue": "1000.5"}, "assetPositions": [
        {"position": {"coin": c, "szi": str(s), "positionValue": str(abs(s) * 2), "entryPx": "1.5",
                      "leverage": {"type": "cross", "value": 3}}} for c, s in pos.items()]}


class Api:
    def __init__(self, fail=(), no_prices=False):
        self.fail, self.no_prices, self.calls = set(fail), no_prices, 0

    def __call__(self, body):
        self.calls += 1
        if body["type"] == "metaAndAssetCtxs":
            if self.no_prices:
                raise OSError("down")
            return [{"universe": [{"name": "BTC"}, {"name": "ETH"}]},
                    [{"markPx": "100", "funding": "0.00001", "openInterest": "5"}, {"markPx": None}]]
        if body["user"] in self.fail:
            raise OSError("timeout")
        return state({"BTC": -2.5})


def snap(hour, pos, px):
    """pos: account -> {coin: size}"""
    return {"hour": hour, "at": hour + 60_000, "acc": {a: [1.0, [[c, s, 1.0, 1.0, 1] for c, s in p.items()]] for a, p in pos.items()},
            "px": {c: [v, 0.0, 0.0] for c, v in px.items()}}


def world(days, edge, seed=3, n=30):
    """Every day the winners hold a random sign per coin, the losers the opposite; returns follow it with strength edge."""
    r = np.random.default_rng(seed)
    coins, px, out = [f"C{i}" for i in range(n)], np.full(n, 100.0), []
    for d in range(days + 1):
        s = r.choice([-1, 1], n)
        k = r.integers(1, 9, n)
        pos = {w: {c: int(s[j]) for j, c in enumerate(coins) if i <= k[j]} for i, w in enumerate(COH["winners"])}
        pos.update({w: {c: -int(s[j]) for j, c in enumerate(coins) if i <= k[j]} for i, w in enumerate(COH["losers"])})
        t = T0 + d * 24 * H
        for h in (0, 1):
            out.append(snap(t + h * H, pos, dict(zip(coins, px))))
        px = px * (1 + 0.02 * r.normal(size=n) + edge * s)
    return out


class TestRecorder(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.d = Path(self.t.name)

    def tearDown(self):
        self.t.cleanup()

    def test_one_snapshot_per_hour(self):
        import leader_positions as L
        a = Api()
        self.assertEqual(L.step(self.d, COH, a, now=T0 + 5 * 60_000)["status"], "RECORDED")
        n = a.calls
        self.assertEqual(L.step(self.d, COH, a, now=T0 + 20 * 60_000)["status"], "ALREADY")
        self.assertEqual(a.calls, n)
        s = L.load(self.d)
        self.assertEqual(len(s), 1)
        self.assertEqual(s[0]["hour"], T0)
        self.assertEqual(s[0]["acc"]["w0"], [1000.5, [["BTC", -2.5, 5.0, 1.5, 3]]])
        self.assertEqual(s[0]["px"], {"BTC": [100.0, 0.00001, 5.0]})                  # ETH has no price: absent, not 0
        L.step(self.d, COH, a, now=T0 + 65 * 60_000)
        self.assertEqual([x["hour"] for x in L.load(self.d)], [T0, T0 + H])

    def test_failures(self):
        import leader_positions as L
        self.assertEqual(L.step(self.d, COH, Api(fail=["w1", "w2", "l3"]), now=T0)["status"], "INCOMPLETE")
        self.assertEqual(L.step(self.d, COH, Api(no_prices=True), now=T0)["status"], "INCOMPLETE")
        self.assertEqual(L.load(self.d), [])
        self.assertEqual(L.step(self.d, COH, Api(fail=["w1"]), now=T0 + 60_000)["status"], "RECORDED")
        self.assertIsNone(L.load(self.d)[0]["acc"]["w1"])

    def test_changed_cohort_stops(self):
        import leader_positions as L
        L.step(self.d, COH, Api(), now=T0)
        with self.assertRaises(L.CohortChanged):
            L.step(self.d, {**COH, "losers": ["z"]}, Api(), now=T0 + H)

    def test_a_cut_last_write_does_not_hide_the_rest(self):
        import leader_positions as L
        L.step(self.d, COH, Api(), now=T0)
        f = next(self.d.glob("*.jsonl.gz"))
        good = f.read_bytes()
        f.write_bytes(good + good[:40])
        self.assertEqual(len(L.load(self.d)), 1)
        self.assertEqual(L.step(self.d, COH, Api(), now=T0 + H)["status"], "RECORDED")
        self.assertEqual(len(L.load(self.d)), 2)

    def test_frozen_cohort_and_script(self):
        import leader_positions as L
        c = L.cohort()
        self.assertEqual((len(set(c["winners"])), len(set(c["losers"]))), (100, 60))
        self.assertFalse(set(c["winners"]) & set(c["losers"]))
        r = subprocess.run([sys.executable, "-B", L.__file__], capture_output=True, cwd=str(Path(L.__file__).parents[1]))
        self.assertEqual(r.returncode, 0, r.stderr)


class TestSwitch(unittest.TestCase):
    def test_off_means_no_request_and_it_is_off(self):
        import leader_positions as L
        self.assertFalse(L.TC.LEADER_POSITIONS_ENABLED)                           # operator, 2026-12-19
        old, L.step = L.step, lambda *a, **k: self.fail("the recorder ran while switched off")
        try:
            self.assertEqual(L.main(["step"]), 0)
        finally:
            L.step = old


class TestLook(unittest.TestCase):
    def test_score(self):
        import leader_positions as L
        pos = {"w0": {"A": 1, "B": -1}, "w1": {"A": 5}, "w2": {"A": 2}, "w3": {}, "l0": {"A": -1}, "l1": {"A": 1, "B": 1}}
        s = snap(T0, pos, {})
        s["acc"]["w4"] = None
        r = L.scores(s, COH)
        self.assertEqual(set(L.scores(s, COH, 2)), {"A", "B"})
        self.assertEqual(set(r), {"A"})                                           # B is held by 2 accounts only
        self.assertAlmostEqual(r["A"][0], 1.0)                                    # 3 of 3 winners with positions
        self.assertAlmostEqual(r["A"][1], 0.0)

    def test_spearman_ties(self):
        import leader_positions as L
        self.assertAlmostEqual(L.spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(L.spearman([1, 1, 2], [1, 2, 3]), 0.8660254, places=6)
        self.assertIsNone(L.spearman([1, 1, 1], [1, 2, 3]))

    def test_delay_and_missing_hour(self):
        import leader_positions as L
        w = world(3, 0.0)
        base = L.days(w, COH)
        self.assertEqual(len(base), 3)
        for x in w:
            if x["hour"] % (24 * H) == 0:
                x["px"] = {c: [v[0] * 7, 0, 0] for c, v in x["px"].items()}        # the price at the signal is not used
        self.assertEqual([d["ic"] for d in L.days(w, COH)], [d["ic"] for d in base])
        self.assertEqual(len(L.days([x for x in w if x["hour"] != T0 + 25 * H], COH)), 1)   # d0 exit and d1 entry

    def test_blind_then_one_look(self):
        import leader_positions as L
        with tempfile.TemporaryDirectory() as t:
            r = L.readout(world(150, 0.02), COH, Path(t))
            self.assertEqual(r["status"], "COLLECTING")
            self.assertEqual(set(r), {"status", "days", "need", "snapshots", "last"})
            r = L.readout(world(205, 0.02), COH, Path(t))
            self.assertEqual(r["verdict"], "PROMISING")
            again = L.readout(world(260, -0.02), COH, Path(t))
            self.assertEqual(again["verdict"], "PROMISING")                       # the saved look, not a second one
            self.assertEqual(json.loads((Path(t) / "READOUT_LP.json").read_text())["days"], r["days"])

    def test_noise_is_not_confirmed(self):
        import leader_positions as L
        with tempfile.TemporaryDirectory() as t:
            self.assertIn(L.readout(world(205, 0.0), COH, Path(t))["verdict"], ("NOT_CONFIRMED", "INCONCLUSIVE"))


if __name__ == "__main__":
    unittest.main()
