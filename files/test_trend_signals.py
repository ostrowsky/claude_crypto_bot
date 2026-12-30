"""Trial signals of multi-day trends. Spec: docs/specs/features/trend-signals-1227-spec.md"""
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trend_core as C            # noqa: E402
import trend_signals as T         # noqa: E402

T0 = 1_700_006_400_000 // C.BAR_MS * C.BAR_MS
T0 = T0 // T.DAY * T.DAY


def bars(seed=1, n=900, drift=0.):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(drift, .012, n)))
    o = np.r_[100., c[:-1]]
    w = np.exp(np.abs(g.normal(0, .004, (2, n))))
    return {"t": T0 + np.arange(n, dtype=np.int64) * C.BAR_MS, "o": o, "h": np.maximum(o, c) * w[0], "l": np.minimum(o, c) / w[1], "c": c, "q": g.lognormal(10, .5, n)}


def row(t, o, now_close=0):
    return [t, str(o), str(o), str(o), str(o), "1", t + C.BAR_MS - 1, "7"]


class T_(unittest.TestCase):
    def test_same_rule_as_the_research(self):
        """Numbers of trader/trend_picker.py on the same made-up candles, computed when the copy was made."""
        s = C.prepare(bars())
        x = C.features(s)[-1]
        r = [C.exit_b(s, e) for e in (450, 600, 700)]
        got = [round(float(v), 4) for v in x] + [v["x"] for v in r]
        self.assertEqual(len(got), 21)
        np.testing.assert_allclose(got, GOLD, atol=2e-3)

    def test_only_closed_bars_and_the_open_of_the_live_one(self):
        rows = [row(T0 + k * C.BAR_MS, 10 + k) for k in range(3)]
        b, live = T.merge(None, rows, T0 + 2 * C.BAR_MS + 5)
        self.assertEqual(len(b["t"]), 2)
        self.assertEqual(live, (T0 + 2 * C.BAR_MS, 12.))
        b2, _ = T.merge(b, rows, T0 + 9 * C.BAR_MS)
        self.assertEqual(b2["t"].tolist(), [T0 + k * C.BAR_MS for k in range(3)])
        self.assertEqual(b2["q"][0], 7.)

    def test_choice(self):
        x = np.array([.3, .9, np.nan, .8, .7])
        self.assertEqual(T.choose(x, .5, set()), [1, 3, 4])          # every coin above the floor, no limit
        self.assertEqual(T.choose(x, .5, {1}), [3, 4])
        self.assertEqual(T.choose(x, .95, set()), [])
        self.assertEqual(T.choose(x, float("nan"), set()), [])

    def test_sale_is_the_research_exit(self):
        b = bars()
        r = C.exit_b(C.prepare(b), 600)
        x = r["x"]
        self.assertGreater(x, 0)
        cut = {k: v[:x] for k, v in b.items()}                     # the bar that breaks the stop has just closed
        got = T.sale(cut, (int(b["t"][x]), float(b["o"][x])), int(b["t"][600]), float(b["o"][600]))
        self.assertEqual((got["ms"], got["why"]), (int(b["t"][x]), r["why"]))
        cut = {k: v[:x - 1] for k, v in b.items()}
        self.assertIsNone(T.sale(cut, (int(b["t"][x - 1]), float(b["o"][x - 1])), int(b["t"][600]), float(b["o"][600])))

    def world(self, n=900):
        coins = ["BTCUSDT", "AUSDT", "BUSDT"]
        b = {s: bars(i + 1, n) for i, s in enumerate(coins)}
        nxt = T0 + n * C.BAR_MS
        return coins, {s: (v, (nxt, float(v["c"][-1]))) for s, v in b.items()}

    def test_buy_once_then_sell(self):
        coins, b = self.world()
        S = np.array([[.1, .9, .2]])
        t0 = int(b["AUSDT"][0]["t"][-1])
        st = {}
        new = T.advance(st, b, coins, S, t0, .5, "m1")
        self.assertEqual([(e["kind"], e["coin"]) for e in new], [("buy", "AUSDT")])
        self.assertEqual(T.advance(st, b, coins, S, t0, .5, "m1"), [])      # the same bar again
        x, live = b["AUSDT"]
        fall = {k: np.r_[v, (live[0] if k == "t" else 1. if k == "q" else live[1] * (.5 if k in "lc" else 1.))] for k, v in x.items()}
        fall["t"] = fall["t"].astype(np.int64)
        b["AUSDT"] = (fall, (live[0] + C.BAR_MS, live[1] * .5))
        new = T.advance(st, b, coins, np.array([[.1, .2, .2]]), live[0], .5, "m1")
        self.assertEqual([(e["kind"], e["why"]) for e in new], [("sell", "trail")])
        self.assertLess(new[0]["net"], -49)
        self.assertEqual(st["open"], {})
        self.assertEqual(len(st["pending"]), 2)

    def test_nothing_is_bought_at_an_old_price(self):
        coins, b = self.world()
        st, t0 = {}, int(b["AUSDT"][0]["t"][-1])
        self.assertEqual(T.advance(st, b, coins, np.array([[.1, .9, .2]]), t0, .5, "m", late=True), [])
        self.assertEqual(st["last_bar"], t0)

    def test_readouts(self):
        import readouts as R
        ctx, W = {"days": ["d"] * 200}, 7 * T.DAY
        r = {"window_from": "2026-12-27", "criteria": {"net_floor": -1.5}}
        ev = [{"sym": "AUSDT", "ms": 1, "net": 2. + (i % 3), "market": .5, "buy_ms": i * W} for i in range(50)]
        with mock.patch.object(R, "scan_events", return_value=ev), mock.patch("random_twins.compare", return_value={"p": .9, "edge80": [.1, 1.]}):
            self.assertEqual(R.readout_trend_signals(r, ctx)["_verdict"], "KEEP")
        ev = [{"sym": "AUSDT", "ms": 1, "net": -4. + (i % 3), "market": .5, "buy_ms": i * W} for i in range(50)]
        with mock.patch.object(R, "scan_events", return_value=ev), mock.patch("random_twins.compare", return_value={"p": .9, "edge80": [.1, 1.]}):
            self.assertEqual(R.readout_trend_signals(r, ctx)["_verdict"], "ROLLBACK_SUGGESTED")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "FOLDER", Path(d)):
            (Path(d) / "bars").mkdir()
            for i in range(25):
                q = bars(i, 300)
                if i == 0:
                    q["o"] = 100 * .99 ** np.arange(300)
                else:
                    q["o"] = np.full(300, 100.)
                np.savez(Path(d) / "bars" / f"C{i}USDT.npz", **q)
            ev = [{"sym": "C0USDT", "bar_ts": T0 + i * T.DAY} for i in range(40)]
            with mock.patch.object(R, "scan_events", return_value=ev), mock.patch.object(T.config, "load_watchlist", return_value=[f"C{i}USDT" for i in range(25)]):
                got = R.readout_impulse_15m(r, ctx)
        self.assertEqual((got["_verdict"], got["_n_trades"]), ("KEEP", 40))

    def test_note_under_ordinary_messages(self):
        with mock.patch.object(T.config, "TREND_SIGNALS_ENABLED", True):
            self.assertIn("Наблюдение", T.ordinary_note())
        with mock.patch.object(T.config, "TREND_SIGNALS_ENABLED", False):
            self.assertEqual(T.ordinary_note(), "")

    def test_impulse_15m_is_checked_before_the_portfolio(self):
        m = (HERE / "monitor.py").read_text(encoding="utf-8")
        i, p = m.index("botlog.log_impulse_15m_shadow("), m.index("port_ok, port_reason = _check_portfolio_limits(")
        self.assertLess(i, p)
        self.assertLess(p - i, 400)

    def test_a_coin_that_is_behind_is_not_bought(self):
        coins, b = self.world()
        t0 = int(b["AUSDT"][0]["t"][-1])
        b["AUSDT"] = ({k: v[:-1] for k, v in b["AUSDT"][0].items()}, b["AUSDT"][1])
        self.assertEqual(T.advance({}, b, coins, np.array([[.1, .9, .2]]), t0, .5, "m"), [])

    def test_table_does_not_see_the_future(self):
        coins, b = self.world()
        t0, X, _ = T.table(b, coins, 20)
        cut = {s: ({k: v[:-30] for k, v in x.items()}, None) for s, (x, _) in b.items()}
        t1, Y, _ = T.table(cut, coins, 20)
        k = (t0 - t1) // C.BAR_MS
        np.testing.assert_allclose(Y[k:], X[:len(Y) - k], rtol=1e-4, atol=1e-4)

    def test_worse_model_does_not_replace(self):
        g = np.random.default_rng(1)
        old, week = g.normal(0, 1, 720), np.arange(720) // 42
        self.assertTrue(T.judge(old, old - .5, week)["worse"])
        self.assertFalse(T.judge(old, old + g.normal(0, .1, 720), week)["worse"])
        S, V = np.tile(np.arange(30.), (4, 1)), np.tile(np.arange(30.), (4, 1))
        np.testing.assert_allclose(T.quality(S, V), 27 - 14.5)

    def test_choice_between_the_models(self):
        t = {"MONEY": {"n": 50, "gap": .4}, "START": {"n": 60, "gap": .9}}
        self.assertEqual(T.best_arm(t, "MONEY"), "START")
        t["START"]["n"] = 2
        self.assertEqual(T.best_arm(t, "START"), "START")          # too few trades: nothing changes
        self.assertEqual(T.best_arm(t), "MONEY")

    def test_the_sending_model_is_fixed(self):
        t = {"MONEY": {"n": 50, "gap": 2.0}, "START": {"n": 60, "gap": -1.0}}
        with mock.patch.object(T.config, "TREND_SIGNALS_ARM", "START", create=True):
            self.assertEqual(T.sending_arm("MONEY"), "START")           # an older file that names MONEY does not matter either
            self.assertEqual(T.best_arm(t, "START"), "MONEY")           # still counted, for observation
        with mock.patch.object(T.config, "TREND_SIGNALS_ARM", "", create=True):
            self.assertEqual(T.sending_arm("MONEY"), "MONEY")           # rollback: the choice by the last year
        with mock.patch.object(T.config, "TREND_SIGNALS_ARM", "STRAT", create=True), self.assertRaises(SystemExit):
            T.sending_arm("MONEY")
        self.assertEqual(T.config.TREND_SIGNALS_ARM, "START")

    def test_step_sends_by_the_fixed_model(self):
        coins = ["BTCUSDT"] + [f"C{i}USDT" for i in range(24)]
        now = T0 + 6000 * C.BAR_MS + 1
        b = {s: (bars(i, 6000), (T0 + 6000 * C.BAR_MS, 1.)) for i, s in enumerate(coins)}
        year = {"n": 9, "gap": .1, "net": .1, "early": .1}
        meta = {"arm": "MONEY", "files": {"MONEY": "m", "START": "s"}, "last_year": {"MONEY": {**year, "n": 8}, "START": year}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "FOLDER", Path(d)), mock.patch.object(T, "refresh_all", return_value=b), \
                mock.patch.object(T.config, "load_watchlist", return_value=coins), mock.patch.object(T, "read_model") as rm, mock.patch.object(T.U, "refresh"), \
                mock.patch.object(T.config, "TREND_ALL_COINS_ENABLED", False), \
                mock.patch.object(T, "score", side_effect=lambda m, X: np.full(X.shape[:2], .1)):
            T.save_json(Path(d) / "model.json", meta)
            T.step(now)
            rm.assert_called_once_with("START", "s")
            self.assertEqual(T.load_json(Path(d) / "state.json", {})["year"]["n"], 9)

    def test_picks_of_a_past_year(self):
        S = np.full((12, 3), .1)
        S[0, 0], S[1, 0], S[2, 1], S[3, 2], S[7, 0] = .9, .9, .8, .8, .7
        stop = np.full((12, 3), 7)
        self.assertEqual(T.pick(S, np.array([.5, .5]), stop), [(0, 0), (2, 1), (3, 2), (7, 0)])      # held; no limit; sold
        self.assertEqual(T.pick(S, np.array([.5, .5]), np.full((12, 3), -1)), [(0, 0), (2, 1), (3, 2)])

    def test_the_whole_learning_on_made_up_coins(self):
        coins = ["BTCUSDT"] + [f"C{i}USDT" for i in range(24)]
        now = T0 + 6000 * C.BAR_MS + 1
        b = {s: (bars(i, 6000), (T0 + 6000 * C.BAR_MS, 1.)) for i, s in enumerate(coins)}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "FOLDER", Path(d)), mock.patch.object(T, "refresh_all", return_value=b), \
                mock.patch.object(T.config, "load_watchlist", return_value=coins):
            a = T.learn(now)
            z = T.learn(now + 60_000)
            self.assertEqual(a["arm"], "START")
            self.assertIn(a["best"], T.ARMS)
            self.assertTrue(all((Path(d) / x).exists() for x in z["files"].values()))
            self.assertFalse(any(v["money"]["worse"] for v in z["against"].values()))        # the same data: not worse
            self.assertGreater(a["last_year"]["MONEY"]["n"], 5)
            self.assertFalse(T.learn_due(now + 3 * T.DAY))
            self.assertTrue(T.learn_due(now + 8 * T.DAY))
            T.step(now)
            self.assertEqual(T.load_json(Path(d) / "state.json", {})["last_bar"], T0 + 5999 * C.BAR_MS)

    def test_messages_are_sent_once_and_wait_for_the_network(self):
        buy = {"kind": "buy", "id": "b1", "coin": "AUSDT", "ms": T0, "price": .0123}
        sell = {"kind": "sell", "id": "s1", "coin": "AUSDT", "ms": T0, "price": 2., "why": "zone", "net": 5.2, "days": 3.1, "market": -1.}
        got, fail = [], [True]

        async def send(x):
            if fail[0]:
                raise RuntimeError("network")
            got.append(x)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "FOLDER", Path(d)), mock.patch("botlog.log_trend_signal", create=True):
            T.save_json(Path(d) / "state.json", {"pending": [buy, sell]})
            self.assertEqual(asyncio.run(T.deliver(send)), 0)
            fail[0] = False
            self.assertEqual(asyncio.run(T.deliver(send)), 2)
            self.assertEqual(asyncio.run(T.deliver(send)), 0)
        self.assertIn("ПРОБНЫЙ", got[0])
        self.assertIn("+5.2%", got[1])

    def test_purchases_of_one_bar_are_one_message(self):
        e = [{"kind": "buy", "id": f"b{i}", "coin": f"C{i}USDT", "ms": T0, "price": 1. + i} for i in range(150)] + [{"kind": "buy", "id": "n", "coin": "NUSDT", "ms": T0 + C.BAR_MS, "price": 2.}]
        got = []

        async def send(x):
            got.append(x)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "FOLDER", Path(d)), mock.patch("botlog.log_trend_signal", create=True) as log:
            T.save_json(Path(d) / "state.json", {"pending": e})
            self.assertEqual(asyncio.run(T.deliver(send)), 151)
            self.assertEqual(asyncio.run(T.deliver(send)), 0)
            self.assertEqual(log.call_count, 151)
        self.assertLessEqual(max(map(len, got)), 4000)
        self.assertTrue(all(sum(f"{x['coin']}*" in m for m in got) == 1 for x in e))
        self.assertEqual(len(got), 5)                              # 40 coins in a message, the next bar apart

    def test_broken_state_stops_the_step(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "state.json").write_text("{")
            with self.assertRaises(ValueError):
                T.load_json(Path(d) / "state.json", {})


GOLD = [5.4803, 4.0943, 0.9049, 13.2996, -0.0602, 1.4037, 3.7538, 4.1938, -1.7094, 0.0333, 0.4731, -0.1597, -0.1333, 0.8587, 2.1795, -5.0485, 0.3742, 0.5, 491, 633, 704]


if __name__ == "__main__":
    unittest.main()
