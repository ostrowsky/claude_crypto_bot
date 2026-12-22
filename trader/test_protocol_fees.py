"""Tests of protocol_fees.py from protocol-fees-feasibility-1222-spec.md (written before the code)."""
import math
import unittest

import numpy as np

import protocol_fees as F

D = 86_400


class TestGrowth(unittest.TestCase):
    def test_uses_full_days_before_the_day_only(self):
        h = {k: 1. for k in range(100)}
        h.update({k: 3. for k in range(93, 100)})
        self.assertAlmostEqual(F.growth(h, 100), math.log(3 / ((7 * 3 + 23) / 30)))
        h[100] = 1e9                                                   # the running day is not read
        self.assertAlmostEqual(F.growth(h, 100), math.log(3 / ((7 * 3 + 23) / 30)))

    def test_missing_days_or_no_fees_give_no_value(self):
        self.assertTrue(math.isnan(F.growth({k: 1. for k in range(80, 100)}, 100)))       # 20 days only
        self.assertTrue(math.isnan(F.growth({k: 0. for k in range(100)}, 100)))
        self.assertTrue(math.isnan(F.growth({k: 1. for k in range(90)}, 100)))            # stopped 10 days ago


class TestCoins(unittest.TestCase):
    def test_parent_chain_and_standalone_get_their_token(self):
        fees = [{"defillamaId": "1", "name": "GMX V1", "slug": "gmx-v1", "parentProtocol": "parent#gmx", "protocolType": "protocol"},
                {"defillamaId": "2", "name": "Lido", "slug": "lido", "protocolType": "protocol"},
                {"defillamaId": "chain#tron", "name": "Tron", "slug": "tron", "protocolType": "chain"},
                {"defillamaId": "9", "name": "No token", "slug": "x", "protocolType": "protocol"}]
        t = F.tokens(fees, [{"id": "parent#gmx", "gecko_id": "gmx", "symbol": "GMX"}],
                     [{"id": "2", "gecko_id": "lido-dao", "symbol": "LDO"}, {"id": "9", "gecko_id": None, "symbol": "-"}],
                     [{"name": "Tron", "gecko_id": "tron", "tokenSymbol": "TRX"}])
        self.assertEqual({k: (v["symbol"], v["ids"]) for k, v in t.items()},
                         {"gmx": ("GMX", ["1"]), "lido-dao": ("LDO", ["2"]), "tron": ("TRX", ["chain#tron"])})

    def test_multiplier_prefix(self):
        self.assertEqual([F.base(s) for s in ("1000SATSUSDT", "1MBABYDOGEUSDT", "1INCHUSDT", "BTCUSDT")],
                         [("SATS", 1e3), ("BABYDOGE", 1e6), ("1INCH", 1), ("BTC", 1)])


class TestRevision(unittest.TestCase):
    def world(self, noise, lost):
        g = np.random.default_rng(1)
        hist = {c: {k: float(v) for k, v in enumerate(np.exp(np.cumsum(g.normal(0, .1, 400))))} for c in range(90)}
        snaps = []
        for day in range(60, 400, 20):
            s = {}
            for c, h in hist.items():
                if g.random() < lost:
                    continue
                f = np.exp(g.normal(0, noise, 2))
                s[c] = (sum(h[k] for k in range(day - 7, day)) * f[0], sum(h[k] for k in range(day - 30, day)) * f[1])
            snaps.append((day, s))
        return hist, snaps

    def test_untouched_history_agrees_and_shift_is_zero(self):
        r = F.revision(*self.world(0., 0.))
        self.assertEqual(r["shift"], 0)
        self.assertAlmostEqual(r["top_third_kept"], 1.)
        self.assertAlmostEqual(r["rank_correlation"], 1.)
        self.assertAlmostEqual(r["present_then"], 1.)

    def test_rewritten_and_backfilled_history_is_caught(self):
        r = F.revision(*self.world(1.5, .5))
        self.assertLess(r["top_third_kept"], .7)
        self.assertLess(r["rank_correlation"], .6)
        self.assertAlmostEqual(r["present_then"], .5, delta=.05)


class TestSource(unittest.TestCase):
    def test_chains_are_matched_by_name_because_their_numbers_changed_and_collide_with_protocols(self):
        old = {"defillamaId": "1", "name": "Bitcoin", "protocolType": "chain"}
        mid = {"defillamaId": "chain#1", "name": "Bitcoin", "protocolType": "chain"}
        new = {"defillamaId": "chain#bitcoin", "name": "Bitcoin", "protocolType": "chain"}
        uni = {"defillamaId": "1", "name": "Uniswap V2", "protocolType": "protocol"}
        self.assertEqual(F.source(old), F.source(new))
        self.assertEqual(F.source(mid), F.source(new))
        self.assertNotEqual(F.source(old), F.source(uni))
        self.assertEqual(F.source(uni), F.source({**uni, "name": "renamed"}))


class TestUnpack(unittest.TestCase):
    def test_archive_answers_come_packed_or_plain(self):
        import gzip
        self.assertEqual(F.unpack(gzip.compress(b'{"a": 1}')), b'{"a": 1}')
        self.assertEqual(F.unpack(b'{"a": 1}'), b'{"a": 1}')


class TestVerdict(unittest.TestCase):
    def test_every_limit_is_needed(self):
        c = {"coins": 60, "per_week": 40.}
        r = {"top_third_kept": .8, "rank_correlation": .85, "present_then": .7}
        p = {"selected_pp": 1., "selected_minus_rest_pp": 1.}
        self.assertEqual(F.verdict(c, r, p)["verdict"], "GO")
        for d, k, v in ((c, "coins", 59), (c, "per_week", 39.9), (r, "top_third_kept", .79), (r, "rank_correlation", .84),
                        (r, "present_then", .69), (p, "selected_pp", 1.01), (p, "selected_minus_rest_pp", 1.01)):
            a = [dict(x) for x in (c, r, p)]
            a[[c, r, p].index(d)][k] = v
            self.assertEqual(F.verdict(*a)["verdict"], "STOP", k)


if __name__ == "__main__":
    unittest.main()
