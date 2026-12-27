"""ordinary-messages-off-1227-spec.md"""
import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import config
import trade_messages as M


def run(positions, texts, on=False, during=None):
    out = []

    async def send(t):
        out.append(t)

    async def go():
        f = M.for_coin(send, positions, "AUSDT")
        if during:
            during()
        for t in texts:
            await f(t)
    with mock.patch.object(config, "ORDINARY_TRADE_MESSAGES_ENABLED", on, create=True):
        asyncio.run(go())
    return out


class T_(unittest.TestCase):
    def test_default_is_off(self):
        self.assertFalse(config.ORDINARY_TRADE_MESSAGES_ENABLED)

    def test_purchase_is_silent_and_so_is_its_sale(self):
        p, pos = {}, NS(buy_notified=False, announced=True)
        self.assertEqual(run(p, ["buy"], during=lambda: p.update(AUSDT=pos)), [])
        self.assertFalse(pos.announced)
        pos.buy_notified = True
        self.assertEqual(run(p, ["sell"]), [])
        self.assertEqual(run(p, ["sell"], on=True), [])                       # no sale without its purchase

    def test_sale_of_an_announced_position_is_sent(self):
        p = {"AUSDT": NS(buy_notified=True, announced=True)}
        self.assertEqual(run(p, ["sell"]), ["sell"])
        self.assertEqual(run(p, ["sell"], during=p.clear), ["sell"])          # already removed
        self.assertEqual(run({"AUSDT": NS(buy_notified=True)}, ["sell"]), ["sell"])

    def test_nothing_without_a_position(self):
        self.assertEqual(run({}, ["continues"]), [])

    def test_switched_on_sends_everything(self):
        pos = NS(buy_notified=False, announced=True)
        self.assertEqual(run({"AUSDT": pos}, ["buy"], on=True), ["buy"])
        self.assertTrue(pos.announced)
        self.assertEqual(run({}, ["continues"], on=True), ["continues"])

    def test_purchase_after_a_failure_is_announced_when_on(self):
        pos = NS(buy_notified=False, announced=False)                         # muted purchase, stopped before the mark was saved
        self.assertEqual(run({"AUSDT": pos}, ["repeat"], on=True), ["repeat"])
        self.assertTrue(pos.announced)

    def test_mark_is_stored(self):
        import monitor
        base = dict(symbol="AUSDT", tf="1h", entry_price=1., entry_bar=1, entry_ts=1, entry_ema20=1., entry_slope=1., entry_adx=1., entry_rsi=1., entry_vol_x=1.)
        old = monitor._pos_from_dict(base)
        self.assertTrue(old.announced)
        old.announced = False
        self.assertFalse(monitor._pos_from_dict(monitor._pos_to_dict(old)).announced)

    def test_wiring(self):
        s = (Path(__file__).parent / "monitor.py").read_text(encoding="utf-8")
        self.assertIn("_poll_coin(session, r, state, trade_messages.for_coin(send, state.positions, r.symbol))", s)
        for x in ("leader_alert.run_once(session, send,", "crash_alert.run_once(session, send,", "trend_signals.run_once(send)"):
            self.assertIn(x, s)


if __name__ == "__main__":
    unittest.main()
