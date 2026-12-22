"""Tests of holders.py from holders-pilot-1222-spec.md (written before the code)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import holders as H

A = ["0x" + f"{i:040x}" for i in range(1, 400)]


def log(token, block, i, a, b, v):
    pad = "0x" + "0" * 24
    return {"address": token, "blockNumber": hex(block), "logIndex": hex(i), "topics": [H.TOPIC, pad + a[2:], pad + b[2:]], "data": hex(v)}


class TestFetch(unittest.TestCase):
    def test_parse(self):
        r = H.parse([log(A[5], 10, 2, A[0], A[1], 7), log(A[4], 10, 1, A[1], A[2], 9)], {A[4]: 0, A[5]: 1})
        self.assertEqual(r["tok"].tolist(), [0, 1])                       # sorted by block and log index
        self.assertEqual(r["amt"].tolist(), [9., 7.])
        self.assertEqual(bytes(r["src"][1]).hex(), A[0][2:])
        e = H.parse([], {})
        self.assertEqual((len(e["block"]), e["src"].shape), (0, (0, 20)))

    def test_a_refused_range_is_split_and_nothing_is_lost(self):
        calls = []

        def rpc(lo, hi):
            calls.append((lo, hi))
            if hi - lo + 1 > 300:
                raise H.TooMany()
            return [log(A[5], b, 0, A[0], A[1], 1) for b in range(lo, hi + 1) if b % 100 == 0]
        r = H.logs(0, 999, rpc)
        self.assertEqual(sorted(int(x["blockNumber"], 16) for x in r), list(range(0, 1000, 100)))

    def test_the_slow_node_is_only_a_spare(self):
        self.assertEqual([H.node_of(0, k) for k in range(6)], [0, 1, 0, 1, 2, 2])
        self.assertEqual({H.node_of(p, 0) for p in range(9)}, {0, 1})

    def test_one_hanging_request_moves_to_the_next_node(self):
        asked = []

        def ask(url, q):
            asked.append(url)
            if len(asked) == 1:
                raise TimeoutError("hangs")
            return ["row"]
        self.assertEqual(H.node_rpc([], 0, ask, pause=0)(0, 999), ["row"])
        self.assertEqual(asked, [H.NODES[0][0], H.NODES[1][0]])

    def test_a_failed_part_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            def rpc(lo, hi):
                raise OSError("network")
            self.assertFalse(H.fetch_part(Path(d), 0, 999, rpc, {A[5]: 0}, tries=1))
            self.assertEqual(list(Path(d).iterdir()), [])


def table(rows):
    """rows: (week, from, to, amount) for one token, addresses as small integers, 0 = the zero address"""
    r = np.array(rows, float)
    return {"week": r[:, 0].astype(int), "src": r[:, 1].astype(int), "dst": r[:, 2].astype(int), "amt": r[:, 3]}


class TestShares(unittest.TestCase):
    def test_balances_and_missing_mint(self):
        z = table([(0, 0, 1, 100), (1, 1, 2, 30), (1, 9, 3, 5)])           # 9 sends what was never seen arriving
        b, missing = H.balances(z, 10, 3)
        self.assertEqual(b[1].tolist()[:4], [0, 70, 30, 5])
        self.assertEqual(b[0][9], 5)                                      # the unseen initial balance is restored
        self.assertEqual(missing, 5)
        self.assertTrue((b[:, 1:] >= 0).all())

    def test_hub_uses_only_the_weeks_up_to_the_snapshot(self):
        rows = [(3, 1, 10 + i, 1) for i in range(60)] + [(3, 2, 10 + i, 1) for i in range(20)]
        z = table(rows)
        self.assertEqual(H.hubs(z, 100, 2).sum(), 0)
        self.assertEqual(np.flatnonzero(H.hubs(z, 100, 3)).tolist(), [1])
        self.assertEqual(np.flatnonzero(H.hubs(z, 100, 6)).tolist(), [1])
        self.assertEqual(H.hubs(z, 100, 8).sum(), 0)                      # 4-week memory

    def test_share_by_class(self):
        a, b = np.zeros(300), np.zeros(300)
        a[1:5] = [100, 50, 30, 20]
        b[1:5] = [60, 50, 60, 30]                                        # changes -40, 0, +30, +10
        hub, con = np.zeros(300, bool), np.zeros(300, bool)
        hub[1] = con[1] = con[4] = True
        s = H.shares(a, b, hub, con)
        self.assertAlmostEqual(s["hub"], 40 / 80)
        self.assertAlmostEqual(s["contract"], 10 / 80)                    # hub first, a hub contract is counted once
        self.assertAlmostEqual(s["other"], 30 / 80)
        self.assertEqual(s["others_moving"], 1)

    def test_burn_addresses_are_not_holders(self):
        a, b = np.zeros(300), np.zeros(300)
        a[:3] = [500, 10, 10]
        b[:3] = [900, 20, 10]
        self.assertAlmostEqual(H.shares(a, b, np.zeros(300, bool), np.zeros(300, bool))["other"], 1.)

    def test_verdict(self):
        self.assertEqual(H.verdict([.7, .6, .4]), "STOP")
        self.assertEqual(H.verdict([.3, .6, .4]), "GO_ON")


if __name__ == "__main__":
    unittest.main()
