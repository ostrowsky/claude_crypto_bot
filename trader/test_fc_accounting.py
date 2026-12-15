"""FC accounting fix -- tests written from fc-accounting-fix-1215-spec.md BEFORE the code. Offline."""
import json
import random
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np

from test_fc_demo import Log, Venue, at, cfg
from test_fc_next import BASE, BASE_MS, DAY, DAY_MS, HOUR_MS, S_DAY, data_two_pairs, fetch_of
from test_xsmom import ds


def _run(data, a=S_DAY, b=43, **kw):
    import carry as C
    import experiment_fc as FC
    import fc_shadow as S
    return C.simulate(S.market_from(data), FC.passive_config(), C.fees(1), ds(a), ds(b), start_equity=10_000.0, **kw)


def with_marks(data, f):
    """Attach exchange mark prices f(sym, t_ms) to the funding events."""
    for sym, d in data.items():
        d["funding"] = dict(d["funding"], mark=np.array([f(sym, int(t)) for t in d["funding"]["t"]], dtype=float))
    return data


class TestInterval(unittest.TestCase):
    def test_one_off_costs_are_counted_exactly_once_in_every_draw(self):            # D1, D2
        import daily_revenue as DR
        series = [(ds(i), 0.005) for i in range(60)]
        series[0] = (ds(0), 0.005 - 0.15)
        a = DR.aggregate_net(series, entry_pct=0.15, exit_pct=0.09)
        want = 0.005 - (0.15 + 0.09) / 60
        self.assertAlmostEqual(a["mean_pct"], want, places=4)
        self.assertAlmostEqual(a["lo95"], want, places=4)                           # constant gross: no spread at all
        self.assertAlmostEqual(a["hi95"], want, places=4)
        old = DR.aggregate(series)
        self.assertGreater(old["hi95"], old["mean_pct"] + 0.001)                    # the defect being fixed

    def test_interval_is_centred_and_covers(self):
        import daily_revenue as DR
        rng = random.Random(3)
        series = [(ds(i), 0.004 + rng.gauss(0, 0.01)) for i in range(90)]
        a = DR.aggregate_net(series, entry_pct=0.0, exit_pct=0.0)
        self.assertAlmostEqual((a["lo95"] + a["hi95"]) / 2, a["mean_pct"], delta=0.0005)
        self.assertEqual(a["n_days"], 90)
        self.assertIsNone(DR.aggregate_net(series[:9], 0.1, 0.1)["lo95"])


class TestShadowEngine(unittest.TestCase):
    def test_funding_uses_the_exchange_mark_of_the_event(self):                     # D3
        base = _run(with_marks(data_two_pairs(), lambda s, t: float("nan")))
        dbl = _run(with_marks(data_two_pairs(), lambda s, t: 200.0 if s == "BTCUSDT" else 100.0))
        q = {"BTCUSDT": 200.0, "ETHUSDT": 100.0}
        self.assertNotAlmostEqual(base["funding_income"], dbl["funding_income"], places=3)
        n = 7 * 3                                                                   # 08, 16, 00 of every held day
        got = dbl["funding_income"]
        pos = 2500.0 * 0.999 / 1.0008                                               # q x first spot close of S
        first = {"BTCUSDT": 100.0 * (1 + 0.002 * S_DAY), "ETHUSDT": 50.0 * (1 + 0.002 * S_DAY)}
        self.assertAlmostEqual(got, sum(pos / first[s] * q[s] * 0.0001 * n for s in q), places=6)

    def test_event_milliseconds_after_midnight_belongs_to_the_day_that_ended(self):  # D4
        a, b = data_two_pairs(), data_two_pairs()
        for d in b.values():
            d["funding"] = dict(d["funding"], t=d["funding"]["t"] + 7)
        ra, rb = _run(a), _run(b)
        self.assertEqual(ra["series"], rb["series"])
        self.assertAlmostEqual(ra["funding_income"], rb["funding_income"], places=12)

    def test_fee_is_reserved_and_default_is_unchanged(self):                        # D5, rule 4
        old, new = _run(data_two_pairs()), _run(data_two_pairs(), reserve_fees=True)
        self.assertLess(old["min_cash"], 0)
        self.assertGreaterEqual(new["min_cash"], -1e-9)
        self.assertLess(new["funding_income"], old["funding_income"])

    def test_costs_reported_and_reconcile(self):                                    # D2
        r = _run(data_two_pairs(), reserve_fees=True)
        last = 10_000.0
        for _, v in r["series"]:
            last *= 1 + v / 100
        self.assertAlmostEqual(last - r["exit_cost"], r["final_equity"], places=6)
        self.assertAlmostEqual(r["entry_cost"], 5000.0 * (0.0018 + 0.0013), delta=0.05)

    def test_step_new_engine_recomputes_and_keeps_legacy(self):
        import fc_shadow as S
        data = data_two_pairs()
        with tempfile.TemporaryDirectory() as d:
            st, led = Path(d) / "s.json", Path(d) / "l.jsonl"
            now = BASE + 42 * DAY + 1 * timedelta(hours=1)
            S.step(BASE + 35 * DAY + timedelta(hours=10), fetch_of(data), state_path=st, ledger_path=led, enabled=True)
            S.step(now, fetch_of(data), state_path=st, ledger_path=led, enabled=True)
            s = json.loads(st.read_text(encoding="utf-8"))
            self.assertEqual(s["engine"], S.ENGINE)
            self.assertEqual(len(s["legacy_series"]), len(s["series"]))
            self.assertGreater(s["entry_cost"], 0)
            self.assertGreater(s["exit_cost"], 0)
            old = {k: v for k, v in s.items() if k not in ("engine", "entry_cost", "exit_cost", "legacy_series")}
            st.write_text(json.dumps(old), encoding="utf-8")                        # a state of the old engine
            S.step(now, fetch_of(data), state_path=st, ledger_path=led, enabled=True)
            s2 = json.loads(st.read_text(encoding="utf-8"))
        self.assertEqual(s2["engine"], S.ENGINE)
        self.assertEqual(s2["start_day"], s["start_day"])
        self.assertEqual(s2["series"], s["series"])

    def test_day_is_complete_only_with_the_midnight_payment(self):                  # D8
        import fc_shadow as S
        data = data_two_pairs()
        self.assertTrue(S._complete(data, ds(42)))
        f = data["ETHUSDT"]["funding"]
        keep = f["t"] < BASE_MS + 42 * DAY_MS
        data["ETHUSDT"]["funding"] = {k: v[keep] for k, v in f.items()}
        self.assertFalse(S._complete(data, ds(42)))


class TestReadout(unittest.TestCase):
    def _state(self, vals, entry=15.0, exit_=9.0):
        return {"start_day": ds(0), "start_equity": 10_000.0, "series": [[ds(i), v] for i, v in enumerate(vals)],
                "legacy_series": [[ds(i), v] for i, v in enumerate(vals)], "liquidations": 0, "anomalies": [],
                "entry_cost": entry, "exit_cost": exit_}

    def test_costs_decide(self):
        import fc_shadow as S
        rng = random.Random(4)
        vals = [0.002 + rng.gauss(0, 0.002) for _ in range(95)]
        vals[0] -= 0.15                                                             # the entry, as the engine books it
        r = S.readout(self._state(vals))
        self.assertNotEqual(r["status"], "KEEP")                                    # net mean is about -0.0005
        self.assertIn("agg_legacy", r)
        self.assertEqual(set(r["sensitivity"]), {"20", "30"})
        good = [0.01 + rng.gauss(0, 0.002) for _ in range(95)]
        good[0] -= 0.15
        self.assertEqual(S.readout(self._state(good))["status"], "KEEP")

    def test_no_costs_never_keeps(self):
        import fc_shadow as S
        st = self._state([0.01] * 95)
        del st["exit_cost"]
        self.assertEqual(S.readout(st)["status"], "NO_COSTS")


class FundVenue(Venue):
    """Payments of 0.5 USDT at given times; reads can fail; prices move on every request."""

    def __init__(self):
        super().__init__()
        self.rows, self.fail, self.n = [], False, 0
        self.drift = 0.0

    def funding_rows(self, sym, since_ms):
        if self.fail:
            raise OSError("demo host 502")
        return [r for r in self.rows if r[3] == sym and r[0] > since_ms]

    def spot_price(self, sym):
        self.n += 1
        return self.px[sym] * (1 + self.drift * self.n)


def ms(dt):
    return int(dt.timestamp() * 1000)


class TestDemo(unittest.TestCase):
    def _open(self):
        import fc_demo as F
        v, lg = FundVenue(), Log()
        e = F.FcDemo(cfg(FC_DEMO_KILL_USDT=1e9), v, lg)
        e.step(at(0, 20, day=28), None)
        return e, v, lg

    def test_failed_read_keeps_the_cursor(self):                                    # D6
        e, v, lg = self._open()
        v.rows = [(ms(at(8, day=28)), 0.5, "1", "BTCUSDT")]
        v.fail = True
        e.step(at(0, 20, day=29), None)
        self.assertEqual(e.state["funding"], 0.0)
        self.assertTrue(any(r.get("code") == "funding_unread" for r in lg.kind("fc_alert")))
        v.fail = False
        v.rows.append((ms(at(8, day=29)), 0.7, "2", "BTCUSDT"))
        e.step(at(0, 20, day=30), None)
        self.assertAlmostEqual(e.state["funding"], 1.2)
        e.step(at(0, 20, day=31), None)
        self.assertAlmostEqual(e.state["funding"], 1.2)                             # never twice

    def test_late_visible_payment_is_not_lost(self):
        e, v, _ = self._open()
        e.step(at(0, 20, day=29), None)
        v.rows = [(ms(at(0, day=29)), 0.5, "9", "BTCUSDT")]                          # paid 00:00, visible after the mark
        e.step(at(0, 20, day=30), None)
        self.assertAlmostEqual(e.state["funding"], 0.5)

    def test_payment_before_a_close_is_still_read(self):                            # D6
        e, v, _ = self._open()
        v.rows = [(ms(at(8, day=28)), 0.5, "1", "BTCUSDT")]
        e.close("BTCUSDT", at(9, day=28), "flatten")
        e.state["stopped_day"]["BTCUSDT"] = "2026-10-29"
        e.step(at(0, 20, day=29), None)
        self.assertAlmostEqual(e.state["funding"], 0.5)
        self.assertNotIn("BTCUSDT", e.state["fund_cursor"])

    def test_old_state_starts_from_the_last_mark(self):
        e, v, _ = self._open()
        e.state.pop("fund_cursor")
        e.state["last_mark_ms"] = ms(at(0, 17, day=29))
        e.state["last_mark_day"] = "2026-10-29"
        v.rows = [(ms(at(0, day=29)), 0.5, "1", "BTCUSDT"), (ms(at(8, day=29)), 0.7, "2", "BTCUSDT")]
        e.step(at(0, 20, day=30), None)
        self.assertAlmostEqual(e.state["funding"], 0.7)                             # the first one is already booked

    def test_one_snapshot_components_add_up(self):                                  # D7
        e, v, lg = self._open()
        v.drift = 0.001
        e.step(at(0, 20, day=29), None)
        m = lg.kind("fc_mark")[-1]
        total = m["realized"] + m["funding_total"] + m["spot_value"] - m["spot_cost"] + m["perp_pnl"] - m["fees_in"]
        self.assertAlmostEqual(total, m["equity_change"], places=9)
        self.assertEqual(m["funding_unread"], [])

    def test_pagination_and_dedup(self):
        import fc_demo as F

        class Cl:
            calls = []

            def fut_income(self, kind, limit=10, symbol=None, start_ms=None):
                self.calls.append((symbol, start_ms, limit))
                allr = [{"symbol": "BTCUSDT", "income": "0.1", "time": 1000 + i, "tranId": i} for i in range(1500)]
                return [r for r in allr if r["time"] >= start_ms][:limit]
        v = F.DemoVenue.__new__(F.DemoVenue)
        v.fut_c = Cl()
        rows = v.funding_rows("BTCUSDT", 999)
        self.assertEqual(len(rows), 1500)
        self.assertEqual(len({r[2] for r in rows}), 1500)
        self.assertEqual(Cl.calls[0], ("BTCUSDT", 1000, 1000))

    def test_reconcile_compares_book_and_exchange(self):
        import fc_demo as F
        e, v, _ = self._open()
        v.rows = [(ms(at(8, day=28)), 0.5, "1", "BTCUSDT"), (ms(at(8, day=28)), 0.2, "2", "ETHUSDT")]
        e.state["funding"] = 0.5
        e.state["last_mark_ms"] = ms(at(0, 17, day=29))
        r = F.reconcile(e.state, v)
        self.assertAlmostEqual(r["exchange_funding"], 0.7)
        self.assertAlmostEqual(r["difference"], 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
