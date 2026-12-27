"""Trial message at a market-wide crash: at least half of the watchlist lost 10% in 4 hours.

Evidence and limits: docs/specs/features/crash-alert-1227-spec.md. In 2021-2025 an equal purchase of all coins 15 minutes
after such a bar earned +4.2% in 24 h on average (45 events, 69% in plus, worst -21.7%). It is a rebound of a day, not the
start of a trend. Information for the operator: nothing is opened, no other rule reads it.

The first message comes at the event, the second 24 h later with the result. Fails closed: any error means no message.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import config

log = logging.getLogger(__name__)

STATE_FILE = Path(__file__).resolve().parent.parent / ".runtime" / "crash_alert.json"
BAR_MS = 15 * 60 * 1000
BACK, HOLD, CATCH_UP = 16, 96, 4          # bars: 4 h of the fall, 24 h of the rebound, how late a bar may still be judged
COST = 0.997                              # both sides, as in the test
_MEM: Dict[str, object] = {}              # the last state, in case the file cannot be written


def enabled() -> bool:
    return bool(getattr(config, "CRASH_ALERT_ENABLED", False))


# ------------------------------------------------------------------ the rule
def share_fallen(closes: Dict[str, Dict[int, float]], bar: int) -> Tuple[float, int]:
    """(share of coins whose log return over 4 h at `bar` is at most -CRASH_ALERT_DROP_LOG, coins with both prices)."""
    drop = float(getattr(config, "CRASH_ALERT_DROP_LOG", 0.10))
    r = [math.log(c[bar] / c[bar - BACK * BAR_MS]) for c in closes.values()
         if c.get(bar, 0) > 0 and c.get(bar - BACK * BAR_MS, 0) > 0]
    return (sum(x <= -drop for x in r) / len(r) if r else 0.0), len(r)


def is_crash(closes: Dict[str, Dict[int, float]], bar: int) -> bool:
    share, n = share_fallen(closes, bar)
    return n >= int(getattr(config, "CRASH_ALERT_MIN_COINS", 50)) and share >= float(getattr(config, "CRASH_ALERT_SHARE", 0.5))


# ------------------------------------------------------------------ state
def _load() -> dict:
    if _MEM:
        return dict(_MEM)
    try:
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return st if isinstance(st, dict) else {}
    except Exception:
        return {}


def _save(st: dict) -> None:
    _MEM.clear()
    _MEM.update(st)
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st), encoding="utf-8")
        os.replace(tmp, STATE_FILE)
    except Exception as e:
        log.warning("crash_alert: state save failed: %s", e)


# ------------------------------------------------------------------ prices
async def _klines(session, sem, **params):
    import aiohttp
    async with sem:
        try:
            async with session.get(f"{config.BINANCE_REST}/api/v3/klines", params={"interval": "15m", **params},
                                   timeout=aiohttp.ClientTimeout(total=20)) as r:
                r.raise_for_status()
                js = await r.json()
        except Exception:
            return None
    return js if isinstance(js, list) and js else None


async def _fetch_closes(session, sym: str, now_ms: int, sem) -> Optional[Dict[int, float]]:
    js = await _klines(session, sem, symbol=sym, limit=BACK + CATCH_UP + 2)
    return {int(k[0]): float(k[4]) for k in js if int(k[6]) < now_ms} if js else None


async def _fetch_open(session, sym: str, ms: int, sem) -> Optional[float]:
    """Open of the 15m bar that starts at `ms`."""
    js = await _klines(session, sem, symbol=sym, startTime=ms, limit=1)
    return float(js[0][1]) if js and int(js[0][0]) == ms else None


# ------------------------------------------------------------------ messages
def _hhmm(ms: int) -> str:
    return time.strftime("%d.%m %H:%M", time.gmtime(ms / 1000))


def format_event(share: float, n: int, exit_ms: int) -> str:
    return ("🧪 *ПРОБНЫЙ сигнал: обвал всего рынка*\n"
            f"За 4 часа упали примерно на 10% и больше *{100 * share:.0f}%* монет списка ({round(share * n)} из {n}).\n"
            "После таких обвалов цена чаще отскакивает в ближайшие сутки. Это отскок, *не начало тренда*.\n"
            "История 2021–2025, 45 обвалов, равные доли во всех монетах, 24 часа, после комиссий: "
            "в среднем +4.2%, обычно +3.5%, в плюсе 69%, худший случай −21.7%. "
            "По пути монеты проседали в среднем ещё на 8–9%.\n"
            "Через 2 часа после обвала преимущество заметно меньше.\n"
            f"Итог пришлю после {_hhmm(exit_ms)} UTC.")


def format_result(mean: float, won: float, n: int) -> str:
    return ("🧪 *ПРОБНЫЙ сигнал: сутки после обвала прошли*\n"
            f"Равные доли в {n} монетах дали *{mean:+.1f}%* после комиссий, в плюсе {won:.0f}% монет.\n"
            "Проверенный срок удержания закончился: дальше держать преимущества не показало.")


# ------------------------------------------------------------------ one pass
async def _finish(session, send, st: dict, sem, now_ms: int) -> None:
    for ev in list(st.get("open", [])):
        if now_ms < ev["exit_ms"] + 30_000:
            continue
        syms = sorted(ev["price"])
        got = await asyncio.gather(*(_fetch_open(session, s, ev["exit_ms"], sem) for s in syms))
        r = [100 * (p / ev["price"][s] * COST - 1) for s, p in zip(syms, got) if p]
        if len(r) < 20 and now_ms < ev["exit_ms"] + 24 * 3_600_000:
            continue                                               # no prices now, try again at the next bar
        if r:
            mean, won = sum(r) / len(r), 100 * sum(x > 0 for x in r) / len(r)
            await send(format_result(mean, won, len(r)))
            _log("log_crash_alert_result", ev["bar_ts"], ev["exit_ms"], mean, won, len(r))
        st["open"].remove(ev)
        _save(st)


def _log(name: str, *a) -> None:
    try:
        import botlog
        getattr(botlog, name)(*a)
    except Exception as e:
        log.warning("crash_alert: botlog failed: %s", e)


async def run_once(session, send, watchlist: List[str], now_ms: Optional[int] = None) -> None:
    """Call once after every closed 15m bar."""
    if not enabled():
        return
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    sem = asyncio.Semaphore(int(getattr(config, "LEADER_ALERT_FETCH_CONCURRENCY", 8)))
    st = _load()
    try:
        await _finish(session, send, st, sem, now_ms)
    except Exception as e:
        log.warning("crash_alert: result failed, next bar again: %s", e)
    got = await asyncio.gather(*(_fetch_closes(session, s, now_ms, sem) for s in watchlist))
    closes = {s: c for s, c in zip(watchlist, got) if c}
    last = now_ms // BAR_MS * BAR_MS - BAR_MS
    for bar in range(last - (CATCH_UP - 1) * BAR_MS, last + 1, BAR_MS):
        if bar < st.get("next_bar", 0) or not is_crash(closes, bar):
            continue
        share, n = share_fallen(closes, bar)
        exit_ms = last + (2 + HOLD) * BAR_MS                       # 24 h after the first bar that opens after the message
        price = {s: c[last] for s, c in closes.items() if last in c}
        try:
            await send(format_event(share, n, exit_ms))
        except Exception as e:
            log.warning("crash_alert: send failed: %s", e)
            return
        st["next_bar"] = bar + (1 + HOLD) * BAR_MS
        st.setdefault("open", []).append({"bar_ts": bar, "exit_ms": exit_ms, "price": price})
        _save(st)
        _log("log_crash_alert", bar, last, share, n)
        log.info("CRASH ALERT share %.2f of %d coins", share, n)
        return
