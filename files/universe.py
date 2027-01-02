"""Every coin that can be bought for USDT on Binance spot (all-spot-coins-1228-spec.md). Public requests only.

  pyembed/python.exe -X utf8 files/universe.py        refresh now and print the counts
The 93 coins of files/watchlist.json stay the core: ordinary rules, models and metrics are measured on them.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import config                     # noqa: E402
import not_coins                  # noqa: E402

FILE = HERE.parent / ".runtime" / "universe" / "coins.json"
INFO = "/api/v3/exchangeInfo?permissions=SPOT"
PRODUCTS = "https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products?includeEtf=true"      # the exchange's own tags
NOT_COINS, FIAT = {"bStocks", "stablecoin"}, {"EUR", "AEUR", "GBP", "TRY", "BRL"}
EVERY_MS, KEEP_SHARE = 20 * 3_600_000, .8


def select(info: list, tags: dict) -> tuple:
    """(coins, pairs left out because the exchange has no tag record for them yet)."""
    k = [x for x in info if x["status"] == "TRADING" and x["quoteAsset"] == "USDT" and x.get("isSpotTradingAllowed") and x["baseAsset"] not in FIAT]
    return ([x["symbol"] for x in k if x["symbol"] in tags and not NOT_COINS & set(tags[x["symbol"]] or [])],
            [x["symbol"] for x in k if x["symbol"] not in tags])


def tagged(info: list, tags: dict) -> list:
    """Pairs to USDT that the exchange itself calls a share, a stablecoin or fiat, trading now or not."""
    return [x["symbol"] for x in info if x["quoteAsset"] == "USDT" and (x["baseAsset"] in FIAT or NOT_COINS & set(tags.get(x["symbol"]) or []))]


def _get(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
        return json.loads(r.read())


def fetch() -> tuple:
    info, tags = _get(config.BINANCE_REST + INFO)["symbols"], {x["s"]: x.get("tags") for x in _get(PRODUCTS)["data"]}
    return (*select(info, tags), tagged(info, tags))


def _read() -> dict:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load() -> list:
    return _read().get("coins", [])


def refresh(now=None) -> None:
    """Once a day. Anything wrong leaves the old list."""
    now, old = int(time.time() * 1000) if now is None else now, _read()
    if now - old.get("at", 0) < EVERY_MS:
        return
    try:
        coins, untagged, other = fetch()
        had = old.get("coins", [])
        if not coins or len(set(coins) & set(had)) < KEEP_SHARE * len(had):
            raise ValueError(f"{len(coins)} coins now, {len(had)} before")
    except Exception as e:
        print(f"universe: the old list stays: {type(e).__name__}: {e}", file=sys.stderr)
        return
    added, left = [s for s in coins if s not in had], [s for s in had if s not in coins]
    log = old.get("log", []) + ([{"at": now, "added": added, "left": left}] if added or left else [])
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"at": now, "coins": coins, "untagged": untagged, "log": log}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, FILE)
    try:
        not_coins.remember(other, coins, now)
    except OSError as e:
        print(f"universe: the list of pairs that are not coins stays: {e}", file=sys.stderr)


def all_coins() -> list:
    """The core first, then every other coin."""
    core = list(config.load_watchlist())
    if not getattr(config, "TREND_ALL_COINS_ENABLED", False):
        return core
    return core + [s for s in load() if s not in set(core)]


def text(coins: list, core: list) -> str:
    """The menu entry "Список монет" (HTML)."""
    name = lambda v: " ".join(sorted(s.removesuffix("USDT") for s in v))             # noqa: E731
    rest = [s for s in coins if s not in set(core)]
    m = float(getattr(config, "TREND_OUTSIDE_MIN_TURNOVER", 1e6)) / 1e6
    head = (f"📋 <b>Список монет</b>: {len(coins)} (пары к USDT на Binance spot)\n\n"
            f"<b>Основные, {len(core)}</b>: сигналы трендов, обвал рынка, лидер дня.\n{name(core)}")
    if not rest:
        return head
    more = f"\n\n<b>Остальные, {len(rest)}</b>: сигналы трендов, если оборот монеты от {m:g} млн USDT в сутки.\n"
    body = name(rest)
    room = 4000 - len(head) - len(more)
    return head + more + (body if len(body) <= room else body[:room].rsplit(" ", 1)[0] + " …")


if __name__ == "__main__":
    refresh()
    x = _read()
    print(len(x.get("coins", [])), "coins,", len(all_coins()), "with the core, untagged:", x.get("untagged"))
