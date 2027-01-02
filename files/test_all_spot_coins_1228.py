"""Tests of docs/specs/features/all-spot-coins-1228-spec.md sections 5 and 6."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import config
import readouts as RO
import trend_core as C
import trend_signals as T
import universe as U
from test_trend_signals import T0, bars


def pair(s, **k):
    return {"symbol": s, "baseAsset": s[:-4], "status": "TRADING", "quoteAsset": "USDT", "isSpotTradingAllowed": True, **k}


class List(unittest.TestCase):
    def test_only_real_coins_that_trade_now(self):
        info = [pair("BTCUSDT"), pair("AAPLBUSDT"), pair("USDCUSDT"), pair("EURUSDT"), pair("OLDUSDT", status="BREAK"), pair("NEWUSDT"),
                pair("MARGINUSDT", isSpotTradingAllowed=False), {**pair("ETHBTC"), "quoteAsset": "BTC"}, pair("GOLDUSDT")]
        tags = {"BTCUSDT": [], "AAPLBUSDT": ["bStocks"], "USDCUSDT": ["stablecoin"], "EURUSDT": [], "OLDUSDT": [], "MARGINUSDT": [], "ETHBTC": [], "GOLDUSDT": ["tCommodities"]}
        self.assertEqual(U.select(info, tags), (["BTCUSDT", "GOLDUSDT"], ["NEWUSDT"]))

    def refresh(self, d, coins, at, error=None):
        with mock.patch.object(U, "FILE", Path(d) / "coins.json"), mock.patch.object(U, "fetch", side_effect=error, return_value=(coins, [], [])), mock.patch("not_coins.FILE", Path(d) / "not_coins.json"):
            U.refresh(at)
            return U.load()

    def test_bad_refresh_keeps_the_old_list(self):
        ten, day = [f"C{i}USDT" for i in range(10)], 86_400_000
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.refresh(d, ten, 100 * day), ten)
            self.assertEqual(self.refresh(d, ["X"], 100 * day + 1), ten)                     # not due yet
            self.assertEqual(self.refresh(d, ten[:7], 102 * day), ten)                       # lost more than a fifth
            self.assertEqual(self.refresh(d, ten, 102 * day, OSError("net")), ten)
            self.assertEqual(self.refresh(d, ten[:9] + ["NEWUSDT"], 104 * day), ten[:9] + ["NEWUSDT"])
            x = json.loads((Path(d) / "coins.json").read_text(encoding="utf-8"))
            self.assertEqual((x["log"][-1]["added"], x["log"][-1]["left"]), (["NEWUSDT"], ["C9USDT"]))

    def test_core_first_no_repeats(self):
        with mock.patch.object(config, "load_watchlist", return_value=["BUSDT", "AUSDT"]), mock.patch.object(U, "load", return_value=["AUSDT", "ZUSDT"]):
            self.assertEqual(U.all_coins(), ["BUSDT", "AUSDT", "ZUSDT"])

    def test_text_fits_a_message(self):
        core = [f"CORE{i}USDT" for i in range(93)]
        t = U.text(core + [f"LONGNAME{i}USDT" for i in range(500)], core)
        self.assertLess(len(t), 4096)
        self.assertIn("593", t)

    def test_watchlist_path_does_not_depend_on_the_folder(self):
        r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, r'{HERE}'); import config; print(config.WATCHLIST_FILE.is_absolute() and config.WATCHLIST_FILE.exists())"],
                           capture_output=True, text=True, cwd=str(HERE.parent), env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.assertEqual(r.stdout.split()[-1], "True", r.stderr)


class Step(unittest.TestCase):
    N = 6000

    def run_step(self, other, held=(), on=True, vol=1e6, n_other=None, seen=None):
        core = ["BTCUSDT"] + [f"C{i}USDT" for i in range(9)]
        end = T0 + self.N * C.BAR_MS
        data = {}
        for i, s in enumerate(core + list(other) + list(held)):
            b = bars(i, self.N)
            b["q"] = np.full(self.N, vol / 6 if s not in core else 1e7)
            if n_other and s in other:
                b = {k: v[-n_other:] for k, v in b.items()}
            data[s] = (b, (end, float(b["c"][-1])))
        asked = []

        def refresh_all(coins, now):
            asked.extend(coins)
            return {s: data[s] for s in coins}

        def score(m, X):
            out = np.where(np.isfinite(X[:, :, 0]), .1, np.nan)
            if seen is not None:
                seen.append(X[-1])
            if X.shape[1] != len(core):
                out[-1] = np.where(np.isfinite(out[-1]), .9, np.nan)
            return out
        meta = {"files": {"START": "s"}, "arm": "START", "last_year": {"START": None}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "FOLDER", Path(d)), mock.patch.object(T, "refresh_all", side_effect=refresh_all), \
                mock.patch.object(config, "load_watchlist", return_value=core), mock.patch.object(U, "load", return_value=core[1:] + list(other)), mock.patch.object(U, "refresh"), \
                mock.patch.object(T, "read_model"), mock.patch.object(T, "score", side_effect=score), mock.patch.object(config, "TREND_ALL_COINS_ENABLED", on, create=True):
            T.save_json(Path(d) / "model.json", meta)
            T.save_json(Path(d) / "state.json", {"open": {s: {"ms": end - 5 * C.BAR_MS, "price": float(data[s][0]["o"][-5]), "model": "s"} for s in held}, "last_bar": end - 9 * C.BAR_MS,
                                                 "used": {}})
            with mock.patch.object(C, "floors", side_effect=lambda S: np.array([.5])):
                new = T.step(end + 1)
        return new, asked

    def test_outside_coin_is_bought_and_marked(self):
        new, _ = self.run_step(["XUSDT"])
        self.assertEqual([(e["kind"], e["coin"], e["outside"]) for e in new], [("buy", "XUSDT", True)])

    def test_not_below_the_turnover_and_not_a_young_coin(self):
        self.assertEqual(self.run_step(["XUSDT"], vol=9e5)[0], [])
        self.assertEqual(self.run_step(["XUSDT"], n_other=300)[0], [])

    def test_flag_off(self):
        new, asked = self.run_step(["XUSDT"], on=False)
        self.assertEqual((new, "XUSDT" in asked), ([], False))

    def test_held_coin_that_left_the_list_is_followed(self):
        for on in (True, False):
            self.assertIn("GONEUSDT", self.run_step([], held=["GONEUSDT"], on=on)[1])

    def test_scores_of_the_core_do_not_depend_on_the_others(self):
        a, b = [], []
        self.run_step([], seen=a)
        self.run_step(["XUSDT", "YUSDT"], seen=b)
        np.testing.assert_array_equal(a[0], b[0])
        k = len(C.OWN)                                             # breadth, median and BTC features are those of the core
        both = [i for i, q in enumerate(C.MARKET) if not q.startswith("rel")]
        np.testing.assert_array_equal(b[1][0, k:][both], b[0][0, k:][both])
        r1, m1 = C.OWN.index("r1"), k + C.MARKET.index("med1")
        self.assertAlmostEqual(float(b[1][0, k + C.MARKET.index("rel1")]), float(b[1][0, r1] - b[1][0, m1]), 4)

    def test_benchmark_is_the_core(self):
        core, end = ["BTCUSDT", "AUSDT"], T0 + 900 * C.BAR_MS
        b = {s: (bars(i + 1, 900), (end, 1.)) for i, s in enumerate(core + ["XUSDT"])}
        with mock.patch.object(T, "sale", return_value={"ms": end, "price": 1., "why": "trail"}), mock.patch.object(T, "basket", return_value=0.) as k:
            T.advance({"open": {"XUSDT": {"ms": end - C.BAR_MS, "price": 1.}}}, b, core + ["XUSDT"], np.full((1, 3), np.nan), end - C.BAR_MS, .5, "m", core=core)
        self.assertEqual(k.call_args[0][1], core)

    def test_request_with_a_name_in_chinese(self):
        with mock.patch("urllib.request.urlopen", side_effect=lambda u, timeout: (u.encode("ascii"), mock.MagicMock(__enter__=lambda s: mock.Mock(read=lambda: b"[]")))[1]):
            self.assertEqual(T._get("币安人生USDT", 0), [])


class Readouts(unittest.TestCase):
    def test_each_readout_has_its_own_coins(self):
        ev = [{"sym": "A", "ms": 0, "net": n, "market": 0., "buy_ms": 0, "outside": o} for n, o in ((1., False), (5., True), (5., True))]
        reg = {r["id"]: r for r in RO.load_registry()}
        with mock.patch.object(RO, "scan_events", return_value=ev), mock.patch("random_twins.compare", return_value={"p": .5, "edge80": (-1., 1.)}):
            self.assertEqual(RO.readout_trend_signals(reg["TREND-SIGNALS"], {"days": []})["sold"], 1)
            self.assertEqual(RO.readout_trend_signals(reg["TREND-SIGNALS-ALL"], {"days": []})["sold"], 2)

    def test_impulse_readout_keeps_the_core(self):
        src = (HERE / "readouts.py").read_text(encoding="utf-8")
        i = src.index("def readout_impulse_15m")
        self.assertIn("load_watchlist()", src[i:i + 2500])


if __name__ == "__main__":
    unittest.main()
