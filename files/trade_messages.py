"""Which messages about ordinary trades reach the chat (ordinary-messages-off-1227-spec.md).

With ORDINARY_TRADE_MESSAGES_ENABLED = False the rules trade and are logged as before, silently. A position whose
purchase was sent still gets its sale message; a position whose purchase was not sent never does.
"""
from __future__ import annotations

import config


def for_coin(send, positions: dict, sym: str):
    """The sender for one poll of one coin."""
    before = positions.get(sym)

    async def out(text: str) -> None:
        on = bool(getattr(config, "ORDINARY_TRADE_MESSAGES_ENABLED", True))
        now = positions.get(sym)
        if now is not None and not getattr(now, "buy_notified", True):         # this is the purchase itself
            now.announced = on
            if on:
                await send(text)
            return
        pos = now if now is not None else before                               # a sale may come after the removal
        if getattr(pos, "announced", True) if pos is not None else on:
            await send(text)
    return out
