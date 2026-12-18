"""Stage-3 inputs of the P6 study (p6-new-data-1218-spec.md section 7): what other sources knew at the fill time.

  venue     S1  premium and turnover share of another spot venue, relative to BTC on the same venue
  futures   S2  open interest, funding, long/short and taker ratios of the USD-M perp
  taker     S3  share of aggressive buying and the number of trades on Binance spot
  fetch     coinbase | upbit | futures | taker   resumable downloads into runtime/p6/, nothing after 2025-12-31
Every function reads bars closed by the fill time only; a missing input is NaN, never zero.

  (from trader/) ../pyembed/python.exe -u p6_features.py <coinbase|upbit|futures|taker>
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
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

B, DAY = P.BAR_MS, 86_400_000
OUT = Path("D:/Projects/claude_crypto_bot/trader/runtime/p6")
END = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
OTHER_COIN = .25                                            # |premium| above this: not the same asset
NAMES = {"S1": ["cb_premium", "cb_premium_1d", "cb_share", "up_premium", "up_premium_1d", "up_share"],
         "S2": ["oi_1d", "oi_3d", "funding_3d", "top_pos_1d", "account_vs_7d", "taker_1d"],
         "S3": ["buy_12h", "buy_1d", "buy_3d", "buy_vs_14d", "buy_divergence", "trades_vs_14d"]}


# ------------------------------------------------------------------ features
def hours_to_4h(rows) -> dict:
    """(open ms, close, quote turnover) hourly, gaps allowed -> 4h bars: last close, summed turnover."""
    a = np.array(sorted(set(rows)), float).reshape(-1, 3)
    g = (a[:, 0] // B).astype(np.int64)
    i = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if len(g) else np.zeros(0, int)
    return {"t": g[i] * B, "c": a[np.r_[i[1:], len(g)] - 1, 1] if len(g) else np.zeros(0),
            "q": np.add.reduceat(a[:, 2], i) if len(g) else np.zeros(0)}


def _at(x: dict, key: str, t) -> np.ndarray:
    """Value of the bar that opened exactly at t, NaN when there is none."""
    t = np.asarray(t, np.int64)
    if not len(x["t"]):
        return np.full(t.shape, np.nan)
    i = np.minimum(np.searchsorted(x["t"], t), len(x["t"]) - 1)
    return np.where(x["t"][i] == t, x[key][i], np.nan)


def venue(bn, btc, v, vbtc, fills) -> np.ndarray:
    t = np.asarray(fills, np.int64)[:, None] - B * np.arange(1, 187)     # 31 days of closed bars, newest first
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.log(_at(v, "c", t) / _at(bn, "c", t)) - np.log(_at(vbtc, "c", t) / _at(btc, "c", t))
        p[np.abs(p) > OTHER_COIN] = np.nan
        r = np.where(np.isfinite(p), _at(v, "q", t), np.nan)
        day = np.lib.stride_tricks.sliding_window_view(r, 6, axis=1)
        base = np.lib.stride_tricks.sliding_window_view(_at(bn, "q", t), 6, axis=1)
        share = np.log(np.nansum(day, 2) / np.nansum(base, 2))
        share[(np.isfinite(day).sum(2) < 4) | ~np.isfinite(share)] = np.nan
        ok = np.isfinite(share).sum(1) >= 120
        mean = np.where(ok, np.nansum(share, 1) / np.maximum(np.isfinite(share).sum(1), 1), np.nan)
    return np.c_[p[:, 0], p[:, 0] - p[:, 6], share[:, 0] - mean]


def futures(m, f, fills) -> np.ndarray:
    out = np.full((len(fills), 6), np.nan)
    H = 3_600_000
    for k, t in enumerate(np.asarray(fills, np.int64)):
        if m is not None and len(m["t"]):
            def last(key, at):                              # a row stamped T is public at T + 5 min
                i = np.searchsorted(m["t"], at - 300_000, "right") - 1
                return m[key][i] if i >= 0 and at - m["t"][i] <= 2 * H and m[key][i] > 0 else np.nan

            def mean(key, days):
                a, b = np.searchsorted(m["t"], [t - days * DAY, t - 300_000], "right")
                x = m[key][a:b]
                x = x[x > 0]
                return np.log(x).mean() if len(x) >= 144 * days else np.nan
            oi = last("oi", t)
            out[k, 0], out[k, 1] = np.log(oi / last("oi", t - DAY)), np.log(oi / last("oi", t - 3 * DAY))
            out[k, 3] = np.log(last("top_pos", t) / last("top_pos", t - DAY))
            out[k, 4] = np.log(last("ls_all", t)) - mean("ls_all", 7)
            out[k, 5] = mean("taker", 1)
        if f is not None and len(f["t"]):
            a, b = np.searchsorted(f["t"], [t - 3 * DAY, t], "left")
            if b - a >= 3 and t - f["t"][b - 1] <= 9 * H:
                out[k, 2] = f["rate"][a:b].mean()
    return out


def taker(b, fills) -> np.ndarray:
    t = np.asarray(fills, np.int64)[:, None] - B * np.arange(1, 85)      # 14 days, newest first
    q, a, n, c = (_at(b, k, t) for k in ("qv", "tq", "n", "c"))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = [a[:, :w].sum(1) / q[:, :w].sum(1) for w in (3, 6, 18, 84)]
        dev = s[1] - s[3]
        ret = c[:, 0] / c[:, 6] - 1
        return np.c_[s[0] - .5, s[1] - .5, s[2] - .5, dev, np.where(np.isfinite(ret), np.where(ret <= 0, dev, 0.), np.nan),
                     np.log(n[:, :6].mean(1) / n.mean(1))]


# ------------------------------------------------------------------ downloads
def _signals() -> dict:
    import experiment_p6_newdata as E
    by = {}
    for r in E.load_rows(OUT / "signals_own.npz"):
        if r["t"] < END:
            by.setdefault(r["coin"], []).append(r["t"])
    return by


def windows(times, back_ms: int, step_ms: int) -> list:
    """Merged [a, b) windows of `back_ms` before every signal, cut into requests of `step_ms`."""
    out = []
    for t in sorted(times):
        if out and t - back_ms <= out[-1][1]:
            out[-1][1] = t
        else:
            out.append([t - back_ms, t])
    return [(a, min(a + step_ms, z)) for x, z in out for a in range(x, z, step_ms)]


_next: dict = {}


def _get(url: str, pace: float, retries: int = 6):
    host = urllib.parse.urlsplit(url).hostname
    if host not in ("api.exchange.coinbase.com", "api.upbit.com"):
        raise ValueError("p6_features: host not allowed")
    for k in range(retries):
        now = time.time()
        t = _next[host] = max(now, _next.get(host, 0) + pace)
        time.sleep(t - now)
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == retries - 1:
                raise
        except (OSError, ValueError):
            if k == retries - 1:
                raise
        time.sleep(1.5 * (k + 1))


def _iso(ms_: int) -> str:
    return datetime.fromtimestamp(ms_ / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cb_page(coin, a, b):
    """Hourly candles that opened in [a, b)."""
    r = _get(f"https://api.exchange.coinbase.com/products/{coin}-USD/candles?granularity=3600&start={_iso(a)}&end={_iso(b - 1)}", .11)
    return [(int(x[0]) * 1000, float(x[4]), float(x[4]) * float(x[5])) for x in r or [] if a <= x[0] * 1000 < b]


def _up_page(coin, a, b):
    r = _get(f"https://api.upbit.com/v1/candles/minutes/240?market=KRW-{coin}&count=200&to={_iso(b)}", .125)
    x = [(int(datetime.fromisoformat(y["candle_date_time_utc"]).replace(tzinfo=timezone.utc).timestamp() * 1000),
          float(y["trade_price"]), float(y["candle_acc_trade_price"])) for y in r or []]
    return [y for y in x if a <= y[0] < b]


def fetch_venue(name: str, log=print) -> None:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    sig = _signals()
    if name == "coinbase":
        listed = {x["base_currency"] for x in _get("https://api.exchange.coinbase.com/products", .2) if x["quote_currency"] == "USD"}
        page, step = _cb_page, 300 * 3_600_000
    else:
        listed = {x["market"][4:] for x in _get("https://api.upbit.com/v1/market/all", .2) if x["market"].startswith("KRW-")}
        page, step = _up_page, 200 * B
    jobs = {s: windows(t, 31 * DAY, step) for s, t in sig.items() if s[:-4] in listed}
    jobs["BTCUSDT"] = windows([t for x in jobs for t in sig[x]], 31 * DAY, step)
    log(name, "coins", len(jobs), "requests", sum(map(len, jobs.values())), flush=True)

    def one(s):
        f = d / f"{s}.npz"
        if not f.exists():
            x = hours_to_4h([r for a, b in jobs[s] for r in page(s[:-4], a, b)])
            np.savez(f, **x)
        return s
    with ThreadPoolExecutor(8) as ex:
        for n, s in enumerate(ex.map(one, sorted(jobs)), 1):
            if n % 20 == 0:
                log(n, s, time.strftime("%H:%M"), flush=True)


def parse_taker(text: str) -> dict:
    import archive_bh as A
    by = {}
    for r in A._rows(text):
        t = int(r[0])
        by[t // 1000 if t > 10 ** 14 else t] = (float(r[4]), float(r[7]), float(r[10]), float(r[8]))
    t = np.array(sorted(by), np.int64)
    v = np.array([by[int(x)] for x in t], float).reshape(-1, 4)
    return {"t": t, "c": v[:, 0], "qv": v[:, 1], "tq": v[:, 2], "n": v[:, 3]}


def fetch_taker(log=print) -> None:
    import n_common as N
    sig = _signals()
    with ThreadPoolExecutor(16) as ex, ThreadPoolExecutor(4) as outer:
        def one(s):
            first, last = (_iso(x)[:7] for x in (min(sig[s]) - 15 * DAY, max(sig[s])))
            return s, N.fetch_months(f"data/spot/monthly/klines/{s}/4h/", OUT / "taker" / f"{s}.npz", parse_taker, ("c", "qv", "tq", "n"),
                                     ex, first, last)
        for n, (s, r) in enumerate(outer.map(one, sorted(sig)), 1):
            if n % 50 == 0 or r["missing"]:
                log(n, s, r, time.strftime("%H:%M"), flush=True)


def perps() -> dict:
    """{spot pair: perp} for every perp of the public metrics archive."""
    import archive_bh as A
    import funding_store as FS
    f = OUT / "perps.json"
    if not f.exists():
        items = [x.rstrip("/").split("/")[-1] for x in A.list_all("data/futures/um/daily/metrics/")]
        sig, out = set(_signals()), {}
        for p in sorted(x for x in items if x.endswith("USDT")):
            m = FS.perp_to_spot(p, sig)
            if m:
                out.setdefault(m[0], p)
        f.write_text(json.dumps(out), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


def fetch_futures(log=print) -> None:
    import archive_bh as A
    import metrics_store as MS
    import n_common as N
    old = MS.STORE if MS.STORE.exists() else Path("D:/Projects/claude_crypto_bot/trader/runtime/metrics_um")
    sig, jobs = _signals(), {}
    lo = int(datetime(2021, 12, 9, tzinfo=timezone.utc).timestamp() * 1000)
    for s, p in perps().items():
        g = old / f"{p}.days.json"
        have = {d for d, v in json.loads(g.read_text()).items()} if g.exists() else set()
        days = {_iso(t - k * DAY)[:10] for t in sig[s] if t >= lo for k in range(8)}
        if days - have:
            jobs[p] = sorted(days - have)
    log("metrics: perps", len(jobs), "days", sum(map(len, jobs.values())), flush=True)
    MS.STORE = OUT / "metrics_um"
    MS.fetch(jobs, log=lambda *a: log(*a, flush=True))
    with ThreadPoolExecutor(16) as ex:
        for s, p in sorted(perps().items()):
            N.fetch_months(f"data/futures/um/monthly/fundingRate/{p}/", OUT / "funding" / f"{p}.npz", A.parse_funding, ("rate", "mark"), ex,
                           "2021-12", "2025-12")
    log("funding done", flush=True)


# ------------------------------------------------------------------ matrix
def _npz(f: Path):
    if not f.exists():
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def _join(a, b, keys):
    if a is None or b is None:
        return a if b is None else b
    t = np.r_[a["t"], b["t"]]
    _, i = np.unique(t, return_index=True)
    return {"t": t[i], **{k: np.r_[a[k], b[k]][i] for k in keys}}


def matrix(source: str, rows: list, bars) -> np.ndarray:
    """Features of every row; `bars(pair)` gives the Binance 4h bars."""
    by, X = {}, np.full((len(rows), 6), np.nan)
    for i, r in enumerate(rows):
        by.setdefault(r["coin"], []).append(i)
    btc = bars("BTCUSDT") if source == "S1" else None
    ref = {v: _npz(OUT / v / "BTCUSDT.npz") for v in ("coinbase", "upbit")} if source == "S1" else {}
    pm = perps() if source == "S2" else {}
    for s, i in by.items():
        t = [rows[k]["t"] for k in i]
        if source == "S1":
            for j, v in enumerate(("coinbase", "upbit")):
                x = _npz(OUT / v / f"{s}.npz")
                if x is not None and len(x["t"]) and s != "BTCUSDT":
                    X[i, 3 * j:3 * j + 3] = venue(bars(s), btc, x, ref[v], t)
        elif source == "S3":
            x = _npz(OUT / "taker" / f"{s}.npz")
            if x is not None:
                X[i] = taker(x, t)
        elif s in pm:
            keys = ("oi", "top_pos", "ls_all", "taker")
            m = _join(_npz(OUT.parent / "metrics_um" / f"{pm[s]}.npz"), _npz(OUT / "metrics_um" / f"{pm[s]}.npz"), keys)
            X[i] = futures(m, _npz(OUT / "funding" / f"{pm[s]}.npz"), t)
    return X


if __name__ == "__main__":
    a = sys.argv[1]
    fetch_venue(a) if a in ("coinbase", "upbit") else {"taker": fetch_taker, "futures": fetch_futures}[a]()
