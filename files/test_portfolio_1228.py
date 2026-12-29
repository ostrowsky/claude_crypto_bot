"""portfolio-trend-only-1228-spec.md"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

import trend_core as C
import trend_signals as T
from test_trend_signals import T0, bars

NOW = T0 + 10 * T.DAY
HELD = {"AAAUSDT": {"ms": NOW - 3 * T.DAY, "price": 2., "last": 2.2, "level": 1.9, "asof": NOW}}


class T_(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        for p in (mock.patch.object(T, "FOLDER", self.dir), mock.patch.object(T, "_SEEN", {})):
            p.start()
            self.addCleanup(p.stop)

    def put(self, held, bar=NOW - C.BAR_MS):
        (self.dir / "state.json").write_text(json.dumps({"open": held, "last_bar": bar}), encoding="utf-8")

    def test_screen_of_a_held_coin(self):
        self.put(HELD)
        t = T.portfolio_text(NOW + 60_000)
        for x in ("AAAUSDT", "2", "+9.7%", "1.9", "3.0 дн"):
            self.assertIn(x, t)
        self.assertEqual(T.open_count(), 1)

    def test_empty_stale_unreadable(self):
        self.put({})
        self.assertIn("Открытых сигналов нет", T.portfolio_text(NOW + 60_000))
        self.assertNotIn("⚠️", T.portfolio_text(NOW + 60_000))
        self.assertIn("⚠️", T.portfolio_text(NOW + 10 * 3_600_000))
        (self.dir / "state.json").write_text("{", encoding="utf-8")
        T._SEEN.clear()
        t = T.portfolio_text(NOW)
        self.assertIn("⚠️", t)
        self.assertNotIn("Открытых сигналов нет", t)
        self.assertEqual(T.open_count(), 0)

    def test_old_record_without_level_and_many_coins(self):
        self.put({f"COIN{i}USDT": {"ms": NOW - T.DAY, "price": 1.} for i in range(200)})
        t = T.portfolio_text(NOW)
        self.assertLess(len(t), 4096)
        self.assertIn("200", t)
        self.assertIn("ещё", t)

    def log(self, *rows):
        (self.dir / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def row(self, bar=NOW - C.BAR_MS, **kw):
        return {"event": "step", "bar": bar, "floor": .4, "best": [["AAAUSDT", .3], ["BBBUSDT", .2]] + [[f"C{i}USDT", .1 - i / 100] for i in range(8)], **kw}

    def test_nearest_coins(self):
        self.put(HELD)
        self.log(self.row(best=[["OLDUSDT", .39]]), self.row(), {"event": "learn"})
        t = T.portfolio_text(NOW)
        for x in ("0.400", "BBBUSDT", "0.200", "50%", "C3USDT"):
            self.assertIn(x, t)
        self.assertEqual(t.count("AAAUSDT"), 1)                    # held: not among the nearest
        self.assertNotIn("OLDUSDT", t)
        self.assertNotIn("C4USDT", t)                              # five coins
        self.put({})
        self.assertIn("AAAUSDT", T.portfolio_text(NOW))

    def test_nearest_left_out(self):
        self.put({})
        for rows in ([], [self.row(bar=NOW - 2 * C.BAR_MS)], [self.row(floor=float("nan"))], [{"event": "step", "bar": NOW - C.BAR_MS, "best": [["BBBUSDT", .2]]}]):
            self.log(*rows)
            self.assertNotIn("Порог", T.portfolio_text(NOW))
        (self.dir / "journal.jsonl").write_text("{broken\n", encoding="utf-8")
        self.assertIn("Открытых сигналов нет", T.portfolio_text(NOW))

    def test_above_the_floor_is_explained(self):
        self.put({})
        self.log(self.row(best=[["BBBUSDT", .41]]))
        self.assertIn("не куплена", T.portfolio_text(NOW))

    def test_length_with_everything(self):
        self.put({f"COIN{i}USDT": {"ms": NOW - T.DAY, "price": 1.} for i in range(200)}, NOW - C.BAR_MS)
        self.log(self.row(best=[[f"LONGNAME{i}USDT", .41] for i in range(10)]))
        self.assertLess(len(T.portfolio_text(NOW + 10 * 3_600_000)), 4096)

    def test_level_is_the_trail(self):
        b = bars(3)
        g = {k: v[:700] for k, v in b.items()}
        for e in (600, 640, 698):
            ms, px = int(g["t"][e]), float(g["o"][e])
            if T.sale(g, None, ms, px):
                continue
            lv = T.level(g, None, ms, px)
            self.assertLess(lv, float(g["c"][-2]))
            low = {k: v.copy() for k, v in g.items()}
            low["c"][-1] = low["l"][-1] = lv * .97
            nxt = (int(g["t"][-1]) + C.BAR_MS, lv * .97)
            self.assertEqual(T.sale(low, nxt, ms, px)["why"], "trail")

    def test_step_stores_the_fields(self):
        b = bars(3)
        g = {k: v[:700] for k, v in b.items()}
        live, t0 = (int(g["t"][-1]) + C.BAR_MS, float(g["c"][-1])), int(g["t"][-1])
        st = {}
        T.advance(st, {"AAAUSDT": (g, live)}, ["AAAUSDT"], np.array([[.9]]), t0, .5, "m")
        p = st["open"]["AAAUSDT"]
        self.assertEqual((p["last"], p["asof"]), (live[1], live[0]))
        self.assertAlmostEqual(p["level"], live[1] - 4 * float(C.prepare(g)["atr"][-1]), 6)

    def test_bot_screen(self):
        import bot
        self.put(HELD)
        with mock.patch.object(bot.state, "positions", {"ZZZUSDT": NS()}), mock.patch.object(bot.config, "ORDINARY_TRADE_MESSAGES_ENABLED", False):
            t = bot._positions_message_html()
            self.assertIn("AAAUSDT", t)
            self.assertNotIn("ZZZUSDT", t)
            self.assertEqual(bot._open_count(), 1)
            with mock.patch.object(bot.config, "ORDINARY_TRADE_MESSAGES_ENABLED", True):
                self.assertEqual(bot._open_count(), 1)
        with mock.patch.object(bot.state, "positions", {}), mock.patch.object(bot.config, "ORDINARY_TRADE_MESSAGES_ENABLED", True):
            self.assertIn("Активных позиций нет", bot._positions_message_html())

    def test_no_screen_counts_ordinary_positions(self):
        s = (Path(__file__).parent / "bot.py").read_text(encoding="utf-8")
        self.assertNotIn("pos_count=len(state.positions)", s)
        self.assertNotIn("сигналов: *{len(state.positions)}", s)
        self.assertNotIn("сигналов: {len(state.positions)}", s)


if __name__ == "__main__":
    unittest.main()
