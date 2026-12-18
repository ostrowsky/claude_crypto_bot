"""P6 on coins that Binance spot never listed: OKX and Bybit (p6-new-data-1218-spec.md section 6). Public GET only.

  (from trader/) ../pyembed/python.exe -u p6_newcoins.py fetch     4h candles into runtime/p6/newcoins/, resumable
  (from trader/) ../pyembed/python.exe -u p6_newcoins.py look      once: the verdict, nothing tuned
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

DATA = Path("D:/Projects/claude_crypto_bot/trader/runtime")
OUT = DATA / "p6" / "newcoins"
MARKS = DATA / "experiments"
RES = HERE.parent / "docs" / "audit" / "results"
OKX, BYBIT = "https://www.okx.com", "https://api.bybit.com"
HOSTS = {"www.okx.com": .11, "api.bybit.com": .06, "api.binance.com": .5}
QUOTES = ("USDT", "BUSD", "USDC", "FDUSD", "TUSD", "BTC", "ETH", "BNB", "TRY", "EUR", "BRL", "PAX", "USDS", "USD1", "U", "JPY", "MXN",
          "BIDR", "IDRT", "RUB", "UAH", "NGN", "GBP", "AUD", "DAI", "TRX", "XRP", "DOGE", "ZAR", "PLN", "RON", "ARS", "COP", "CZK",
          "BKRW", "BVND", "VAI", "UST", "SOL", "IDR")
MULT = re.compile(r"^(1000000|1000|10000|1M)(?=[A-Z])")
# wrapped / staked, fiat-pegged, and one Binance coin under another ticker (NEIROCTO = NEIRO); found in the list before the look
WRAPPED = frozenset("STETH METH BBSOL OKSOL JITOSOL CMETH AEDZ AUDM BRL1 USAT NEIROCTO".split())
MIN_TURN = 1e6
STAGE0_EFFECT = 0.067
_next: dict = {}


def choose(okx: list, bybit: list, binance: set, turn: dict) -> dict:
    """{coin: venue}: ordinary live coins without any Binance spot pair; the venue with the larger turnover."""
    import archive_bh as A
    import trading_universe as TU
    live = {("okx", x["instId"][:-5]) for x in okx if x["instId"].endswith("-USDT") and x["state"] == "live" and x.get("instCategory") == "1"}
    live |= {("bybit", x["baseCoin"]) for x in bybit if x["quoteCoin"] == "USDT" and x["status"] == "Trading" and x.get("symbolType") != "xstocks"}
    on = {s[:-len(q)] for s in binance for q in QUOTES if s.endswith(q) and len(s) > len(q)}
    on |= {MULT.sub("", b) for b in on}
    out = {}
    for v, b in sorted(live):
        if (b in WRAPPED or b in on or MULT.sub("", b) in on or b in P.NOT_COINS or b in TU.STABLE_BASES or b in A.OLD_PEGGED or "USD" in b
                or re.search(r"\d[LS]$", b)):
            continue
        if b not in out or turn.get((v, b), 0) > turn.get((out[b], b), 0):
            out[b] = v
    return out


def parse_okx(rows: list) -> list:
    return sorted((int(x[0]), *map(float, x[1:5]), float(x[7])) for x in rows if x[8] == "1")


def parse_bybit(rows: list, now: int) -> list:
    return sorted((int(x[0]), *map(float, x[1:5]), float(x[6])) for x in rows if int(x[0]) + P.BAR_MS <= now)


def history(page, end: int) -> list:
    """page(before) -> bars older than `before`, ascending; walks back until an empty page."""
    out, before = [], end
    while True:
        x = [b for b in page(before) if b[0] < before]
        if not x:
            return out
        out, before = x + out, x[0][0]


def _get(url: str, retries: int = 5):
    host = urllib.parse.urlsplit(url).hostname
    if host not in HOSTS:
        raise ValueError("p6_newcoins: host not allowed")
    for k in range(retries):
        t = max(time.time(), _next.get(host, 0))            # a shared pace per host
        _next[host] = t + HOSTS[host]
        time.sleep(max(0, t - time.time()))
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read())
            if str(r.get("code", r.get("retCode", 0))) not in ("0", "200"):
                raise OSError(str(r)[:150])
            return r
        except Exception:                                   # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))


def bars_of(venue: str, coin: str, now: int) -> list:
    if venue == "okx":
        return history(lambda b: parse_okx(_get(f"{OKX}/api/v5/market/history-candles?instId={coin}-USDT&bar=4H&limit=300&after={b}")["data"]), now)
    return history(lambda b: parse_bybit(_get(f"{BYBIT}/v5/market/kline?category=spot&symbol={coin}USDT&interval=240&limit=1000&end={b - 1}")
                                         ["result"]["list"], now), now)


def fetch(log=print) -> None:
    import archive_bh as A
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "universe.json"
    if not f.exists():
        arch = {p.rstrip("/").split("/")[-1] for p in A.list_all("data/spot/monthly/klines/")}
        binance = arch | {s["symbol"] for s in _get("https://api.binance.com/api/v3/exchangeInfo?permissions=SPOT")["symbols"]}
        turn = {("okx", x["instId"][:-5]): float(x["volCcy24h"]) for x in _get(OKX + "/api/v5/market/tickers?instType=SPOT")["data"]}
        turn |= {("bybit", x["symbol"][:-4]): float(x["turnover24h"]) for x in _get(BYBIT + "/v5/market/tickers?category=spot")["result"]["list"]}
        u = choose(_get(OKX + "/api/v5/public/instruments?instType=SPOT")["data"],
                   _get(BYBIT + "/v5/market/instruments-info?category=spot&limit=1000")["result"]["list"], binance, turn)
        now = int(time.time() * 1000) // P.BAR_MS * P.BAR_MS
        f.write_text(json.dumps({"end": now, "binance_symbols": len(binance), "coins": u}, indent=1), encoding="utf-8")
    u = json.loads(f.read_text(encoding="utf-8"))
    log("coins", len(u["coins"]))

    def one(a):
        c, v = a
        g = OUT / f"{c}.npz"
        if not g.exists():
            x = np.array(bars_of(v, c, u["end"]), float).reshape(-1, 6)
            np.savez(g, t=x[:, 0].astype(np.int64), **{k: x[:, i + 1] for i, k in enumerate(P.FIELDS)})
        return c
    with ThreadPoolExecutor(6) as ex:
        for n, c in enumerate(ex.map(one, sorted(u["coins"].items())), 1):
            if n % 25 == 0:
                log(n, c, flush=True)


def verdict(r: dict) -> str:
    e, n = r["early_diff"], r["net_diff"]
    if e["lo"] is not None and e["lo"] > 0:
        return "CONFIRMED" if n["lo"] > 0 else "PARTIAL"
    return "NOT_CONFIRMED" if e["hi"] is not None and e["hi"] < STAGE0_EFFECT else "TOO_FEW"


def open_once(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    f = d / "P6_NEWCOINS_OPENED.json"
    if f.exists():
        sys.exit("the look was already taken: " + f.read_text())
    f.write_text(json.dumps({"opened": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")


def load() -> tuple:
    u = json.loads((OUT / "universe.json").read_text(encoding="utf-8"))
    bars = {}
    for c in sorted(set(u["coins"]) - WRAPPED):
        with np.load(OUT / f"{c}.npz") as z:
            bars[c] = {k: z[k] for k in ("t",) + P.FIELDS}
        assert not len(bars[c]["t"]) or not (bars[c]["t"] % P.BAR_MS).any(), c
    return u, bars


def compute() -> dict:
    u, bars = load()
    end = u["end"] - P.BAR_MS
    rows = [r for c in sorted(bars) if len(bars[c]["t"]) for r in P.table(c, bars[c], end, MIN_TURN)]
    pool = P.make_pool([r for c in sorted(bars) if len(bars[c]["t"]) for r in P.pool_rows(c, bars[c], end, min_turn=MIN_TURN)])
    P.add_month_control(rows, pool)
    d = P.summary(rows)
    year = np.array([int(str(np.datetime64(r["t"], "ms"))[:4]) for r in rows])
    return {"spec": "p6-new-data-1218-spec.md", "stage": 2, "coins": len(bars), "coins_with_signals": len({r["coin"] for r in rows}),
            "signals_by_year": {int(y): int((year == y).sum()) for y in np.unique(year)}, "verdict": verdict(d), "delayed_control": d,
            "month_control": P.summary(rows, control="m")}


def look(log=print) -> None:
    import provenance as PV
    PV.require_clean()
    f = RES / "P6_NEWCOINS.json"
    if sys.argv[2:] != ["--recheck"]:
        open_once(MARKS)
    r = compute()
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        old.pop("provenance")
        log("reproduced" if json.loads(json.dumps(r)) == old else "DIFFERENT FROM THE FIRST RUN")
        return
    f.write_text(json.dumps({**r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    log(json.dumps(r, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "look": look}[sys.argv[1]]()
