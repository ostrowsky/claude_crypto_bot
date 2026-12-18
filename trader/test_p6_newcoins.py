"""Tests of the new-coin replication (p6-new-data-1218-spec.md section 6)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_core as P                                                     # noqa: E402
import p6_newcoins as W                                                 # noqa: E402
from test_p6_core import walk                                           # noqa: E402


class Universe(unittest.TestCase):
    okx = [{"instId": i + "-USDT", "state": s, "instCategory": c} for i, s, c in
           (("OKB", "live", "1"), ("XAAPL", "live", "3"), ("BTC", "live", "1"), ("OLD", "suspend", "1"), ("USDG", "live", "1"),
            ("KGB", "live", "1"), ("BTC3L", "live", "1"))]
    bybit = [{"baseCoin": b, "quoteCoin": "USDT", "status": "Trading", "symbolType": t} for b, t in
             (("OKB", ""), ("MNT", ""), ("TSLAX", "xstocks"), ("ETH", ""), ("1000CAT", ""), ("STETH", ""), ("NEIROCTO", ""))]

    def test_only_ordinary_coins_never_on_binance_one_venue_each(self):
        turn = {("okx", "OKB"): 5., ("bybit", "OKB"): 9., ("bybit", "MNT"): 1., ("okx", "KGB"): 2.}
        binance = {"BTCUSDT", "ETHBTC", "CATTRY", "KGBBNB"}
        self.assertEqual(W.choose(self.okx, self.bybit, binance, turn), {"MNT": "bybit", "OKB": "bybit"})


class Candles(unittest.TestCase):
    def test_parsers_give_quote_turnover_and_drop_the_running_bar(self):
        o = W.parse_okx([["14400000", "1", "3", ".5", "2", "10", "20", "21", "1"], ["28800000", "2", "2", "2", "2", "1", "2", "2", "0"]])
        self.assertEqual(o, [(14400000, 1., 3., .5, 2., 21.)])
        b = W.parse_bybit([["28800000", "2", "2", "2", "2", "1", "2"], ["14400000", "1", "3", ".5", "2", "10", "21"]], now=30_000_000)
        self.assertEqual(b, [(14400000, 1., 3., .5, 2., 21.)])

    def test_pages_go_back_to_the_first_bar_without_duplicates(self):
        every = [(i * P.BAR_MS, 1., 1., 1., 1., 1.) for i in range(700)]

        def page(before):
            return [x for x in every if x[0] < before][-300:]
        got = W.history(page, end=700 * P.BAR_MS)
        self.assertEqual([x[0] for x in got], [x[0] for x in every])


class Liquidity(unittest.TestCase):
    def test_signals_and_controls_below_the_turnover_are_out(self):
        b = walk(4000, 5)
        end = int(b["t"][-1])
        b["q"] = np.where(np.arange(4000) < 2000, 1e5, 1e6)              # 0.6 M a day, later 6 M
        rows = P.table("A", b, end, min_turn=1e6)
        full = {r["t"]: r for r in P.table("A", b, end)}
        self.assertTrue(rows and all(r["turnover"] >= 1e6 for r in rows))
        self.assertLess(len(rows), len(full))
        s = P.prepare(b)
        i = next(i for i in P.entries(s)["signal"] if i > 2300)
        self.assertEqual([r for r in rows if r["t"] == b["t"][i]][0]["c_net"], full[int(b["t"][i])]["c_net"])
        self.assertTrue(all(x[1] > b["t"][2000] for x in P.pool_rows("A", b, end, min_turn=1e6)))


class Verdict(unittest.TestCase):
    def test_four_outcomes(self):
        def r(e, n):
            return {"early_diff": dict(zip(("lo", "hi"), e)), "net_diff": dict(zip(("lo", "hi"), n))}
        self.assertEqual(W.verdict(r((.01, .1), (.001, .02))), "CONFIRMED")
        self.assertEqual(W.verdict(r((.01, .1), (-.001, .02))), "PARTIAL")
        self.assertEqual(W.verdict(r((-.05, .03), (.001, .02))), "NOT_CONFIRMED")
        self.assertEqual(W.verdict(r((-.05, .09), (-.01, .02))), "TOO_FEW")

    def test_the_look_is_taken_once(self):
        with tempfile.TemporaryDirectory() as d:
            W.open_once(Path(d))
            with self.assertRaises(SystemExit):
                W.open_once(Path(d))


if __name__ == "__main__":
    unittest.main()
