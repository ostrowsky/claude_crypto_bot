"""A surge of trading on the Korean exchanges as a reason to buy (korea-surge-0101-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 korea.py fetch     hourly won candles of Upbit and Bithumb up to 2023, public; finished markets are kept
                                              korea.py choose    2020-21: what comes first, and the choice
                                              korea.py check     2022-23, once
Writes trader/runtime/korea/ and docs/audit/results/KOREA_SURGE.json. Nothing after 2023 is downloaded or read.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402
import lone_riser as L            # noqa: E402
import start_partner as SP        # noqa: E402

E, T, P, TC, BPD, HOUR = C.E, C.T, C.P, SP.TC, C.BPD, 3_600_000
FROM, TO = "2019-10-01", "2024-01-01"
DAY, MONTH, YOUNG, OTHER = 24, 720, 60 * 24, .25
FIRST, SECOND, EXITS, SHIFTS = (2020, 2021), (2022, 2023), ("B", "X8"), 20
HOSTS = {"upbit": .125, "bithumb": .06}
NH = (T.ms(TO) - T.ms(FROM)) // HOUR


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "korea"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ numbers known when `end` hours have closed
def surge(q, first, end) -> tuple:
    """(ln of the last 24 h against the mean day of the 30 before, market old enough and awake); q = hours x coins, 0 without a trade."""
    s, end = np.vstack([np.zeros((1, q.shape[1])), np.cumsum(np.asarray(q, float), 0)]), np.asarray(end)
    a, b = np.maximum(end - DAY, 0), np.maximum(end - DAY - MONTH, 0)
    day, base = s[end] - s[a], (s[a] - s[b]) / (MONTH / DAY)
    old = (end[:, None] - first >= YOUNG) & (end >= DAY + MONTH)[:, None] & (day > 0) & (base > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(old, np.log(day / base), np.nan), old


def latest(c, end) -> np.ndarray:
    """The last known price of the 24 hours before `end`."""
    f = np.maximum.accumulate(np.where(np.isfinite(c), np.arange(len(c))[:, None], -1), 0)
    end = np.asarray(end)
    i = f[np.maximum(end - 1, 0)]
    return np.where((i >= 0) & (i >= (end - DAY)[:, None]) & (end > 0)[:, None], np.take_along_axis(np.asarray(c, float), np.maximum(i, 0), 0), np.nan)


def premium(kr, kr_btc, usd, usd_btc) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(kr / usd) - np.log(np.asarray(kr_btc) / usd_btc)[:, None]


def covered(ok, old, prem) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return ok & old & (np.abs(prem) <= OTHER)


def rules(k, b, prem, z1, cov) -> dict:
    with np.errstate(invalid="ignore"):
        out = {"SURGE": k >= np.log(5), "LED": (k >= np.log(5)) & (k - b >= np.log(2)), "EARLY": (k >= np.log(3)) & (k - b >= np.log(1.5)) & (z1 <= 1),
               "PAID": (k >= np.log(5)) & (prem >= .01)}
    return {n: L.fresh(m & cov) for n, m in out.items()}


def moved(xs, seed: int) -> tuple:
    """The numbers of every coin moved in a circle by 180 days or more, all of them by the same step."""
    out, rng, gap = tuple(np.array(x) for x in xs), np.random.default_rng(seed), 180 * BPD
    for i in range(xs[0].shape[1]):
        k = np.flatnonzero(np.isfinite(xs[0][:, i]))
        n = len(k)
        if n > 1:
            step = int(rng.integers(gap, n - gap + 1)) if n >= 2 * gap else n // 2
            for o, x in zip(out, xs):
                o[k, i] = np.roll(x[k, i], step)
    return out


# ------------------------------------------------------------------ what comes first
def events(q, first) -> list:
    """(hour, coin): turnover at least ten times the mean hour of the 30 days before, not so in the 72 hours before."""
    s = np.vstack([np.zeros((1, q.shape[1])), np.cumsum(np.asarray(q, float), 0)])
    h = np.arange(len(q))
    base = (s[h] - s[np.maximum(h - MONTH, 0)]) / MONTH
    big = (h >= MONTH)[:, None] & (h[:, None] - first >= YOUNG) & (base > 0) & (q >= 10 * base)
    n = np.vstack([np.zeros((1, q.shape[1]), np.int32), np.cumsum(big, 0, dtype=np.int32)])
    new = big & (n[h] == n[np.maximum(h - 72, 0)])
    return [(int(a), int(b)) for a, b in zip(*np.nonzero(new))]


WINDOWS = {"24h before": (-25, -1), "hour before": (-1, 0), "the hour": (0, 1), "next 1h": (1, 2), "next 4h": (1, 5), "next 24h": (1, 25), "next 72h": (1, 73)}


def path(ev, r, month) -> dict:
    """{window: [mean own return in % (mean of months), t, events]}"""
    ev = [(h, c) for h, c in ev if h >= 25 and h + 73 <= len(r)]
    out = {}
    for name, (a, b) in WINDOWS.items():
        by = {}
        for h, c in ev:
            v = r[h + a:h + b, c].sum()
            if np.isfinite(v):
                by.setdefault(int(month[h]), []).append(100 * v)
        x = np.array([np.mean(v) for v in by.values()])
        out[name] = [round(float(x.mean()), 3), round(float(x.mean() / x.std(ddof=1) * len(x) ** .5), 2), sum(map(len, by.values()))] if len(x) > 2 else [0., 0., 0]
    return out


# ------------------------------------------------------------------ collection
_next, _lock = {}, threading.Lock()


def get(address: str):
    host = address.split("/")[2]
    if host not in ("api.upbit.com", "api.bithumb.com"):
        raise ValueError("korea: host not allowed")
    for k in range(6):
        with _lock:
            now = time.time()
            t = _next[host] = max(now, _next.get(host, 0) + HOSTS[host.split(".")[1]])
        time.sleep(max(t - now, 0))
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": "research-client/1.0"}), timeout=30).read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == 5:
                raise
            time.sleep(30 if e.code == 429 else 2 * (k + 1))
        except (OSError, ValueError):
            if k == 5:
                raise
            time.sleep(2 * (k + 1))


def url(exchange: str, coin: str, to: int) -> str:
    """Candles before `to`; Upbit reads the time as UTC, Bithumb as Korean time."""
    d = datetime.fromtimestamp(to / 1000, timezone.utc)
    s = d.strftime("%Y-%m-%dT%H:%M:%SZ") if exchange == "upbit" else (d + timedelta(hours=9)).strftime("%Y-%m-%d%%20%H:%M:%S")
    return f"https://api.{exchange}.com/v1/candles/minutes/60?market=KRW-{coin}&count=200&to={s}"


def candles(exchange: str, coin: str, to: int) -> list:
    return [(int(datetime.fromisoformat(x["candle_date_time_utc"]).replace(tzinfo=timezone.utc).timestamp() * 1000), float(x["trade_price"]), float(x["candle_acc_trade_price"]))
            for x in get(url(exchange, coin, to)) or []]


def pages(ask, start: int, end: int) -> list:
    """(open, close, turnover) of every hour in [start, end) that has a candle."""
    out, to = {}, end
    while to > start:
        r = [x for x in ask(to) if x[0] < to]
        if not r:
            break
        out |= {x[0]: x for x in r if x[0] >= start}
        to = min(x[0] for x in r)
    return [out[k] for k in sorted(out)]


def fetch() -> None:
    names = [s[:-4] for s in E.load()["names"].tolist()]
    for x in HOSTS:
        (folder() / x).mkdir(exist_ok=True)
        listed = {m["market"][4:] for m in get(f"https://api.{x}.com/v1/market/all") if m["market"].startswith("KRW-")}
        jobs = [n for n in names if n in listed and not (folder() / x / f"{n}.npz").exists()]
        print(time.strftime("%H:%M"), x, "markets", len(jobs), flush=True)

        def one(n, x=x):
            r = np.array(pages(lambda to: candles(x, n, to), T.ms(FROM), T.ms(TO)), float).reshape(-1, 3)
            np.savez(folder() / x / f"{n}.npz", t=r[:, 0].astype(np.int64), c=r[:, 1], q=r[:, 2])
            return n, len(r)
        with ThreadPoolExecutor(6) as ex:
            for i, (n, k) in enumerate(ex.map(one, jobs), 1):
                if i % 10 == 0 or n == "BTC":
                    print(time.strftime("%H:%M"), x, i, n, k, flush=True)


# ------------------------------------------------------------------ steps
def won(names) -> dict:
    """{exchange: (turnover, close, first hour)}, hours x coins."""
    out = {}
    for x in HOSTS:
        q, c, f = np.zeros((NH, len(names)), np.float32), np.full((NH, len(names)), np.nan, np.float32), np.full(len(names), 10 ** 9)
        for i, n in enumerate(names):
            p = folder() / x / f"{n[:-4]}.npz"
            if p.exists():
                with np.load(p) as z:
                    h = (z["t"] - T.ms(FROM)) // HOUR
                    if len(h):
                        q[h, i], c[h, i], f[i] = z["q"], z["c"], h[0]
        out[x] = q, c, f
    return out


def bench() -> dict:
    D, start, _ = L.history(0, False)
    names = [str(s) for s in D["names"].tolist()]
    W, btc = won(names), names.index("BTCUSDT")
    if not (folder() / "upbit" / "BTC.npz").exists() or not (folder() / "bithumb" / "BTC.npz").exists():
        raise SystemExit("no Korean data: run fetch")
    j = np.arange(E.N)
    end = ((T.ms(T.START) + (j + 1).astype(np.int64) * P.BAR_MS - T.ms(FROM)) // HOUR).astype(int)
    use = (end > 0) & (end <= NH)
    q, first = W["upbit"][0] + W["bithumb"][0], np.minimum(W["upbit"][2], W["bithumb"][2])
    k, old = surge(q, first, end[use])
    usd = D["c"].astype(float)[use]
    prem = np.full(k.shape, np.nan)
    for x in ("bithumb", "upbit"):
        kr = latest(W[x][1], end[use])
        p = premium(kr, kr[:, btc], usd, usd[:, btc])
        prem = np.where(np.isfinite(p) & (end[use][:, None] >= W[x][2]), p, prem)
    with np.load(L.folder() / "data.npz") as z:
        assert z["names"].tolist() == names
        bq = z["q"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s6, s180 = L._sum(bq, BPD), L._sum(bq, 30 * BPD)
        b = np.log(s6 / (np.vstack([np.full((BPD, bq.shape[1]), np.nan), s180[:-BPD]]) / 30))
        g, _, s = L.own_returns(D["c"], D["last"], D["ok"])
        z1 = L._sum(g, BPD) / (s * np.sqrt(BPD))
    k, prem, old = _place(k, use), _place(prem, use), _place(old, use) > 0
    cov = covered(D["ok"], old, prem)
    return {"D": D, "K": {**D, "ok": cov}, "start": start, "names": names, "k": k, "b": b, "prem": prem, "z1": z1, "cov": cov, "q": q, "first": first}


def _place(v, use) -> np.ndarray:
    out = np.full((len(use), v.shape[1]), np.nan)
    out[use] = v
    return out


def hourly(B: dict) -> dict:
    """2020-21: the own return on Binance around the hours of a surge."""
    import experiment_p6_newdata as X
    a, z = (T.ms("2019-12-01") - T.ms(FROM)) // HOUR, (T.ms("2022-01-01") - T.ms(FROM)) // HOUR
    c, v = np.full((z, len(B["names"])), np.nan), np.zeros((z, len(B["names"])))
    for i, n in enumerate(B["names"]):
        if B["first"][i] < 10 ** 9:
            x = X.raw15(n)
            if x:
                h = (x["t"] - T.ms(FROM)) // HOUR
                m = (h >= 0) & (h < z)
                c[h[m], i] = x["c"][m]                      # rows are in order, so the last quarter stays
                np.add.at(v[:, i], h[m], (x["c"] * x["v"])[m])
    r = np.vstack([np.full((1, c.shape[1]), np.nan), np.diff(np.log(c), axis=0)])
    bar = ((T.ms(FROM) + np.arange(z, dtype=np.int64) * HOUR - T.ms(T.START)) // P.BAR_MS).astype(int) - 1
    r = np.where(B["cov"][np.maximum(bar, 0)] & (bar >= 0)[:, None], np.clip(r, -1, 1), np.nan)
    with np.errstate(invalid="ignore"):
        r -= (np.nansum(r, 1) / np.maximum(np.isfinite(r).sum(1), 1))[:, None]
    month = (T.ms(FROM) + np.arange(z, dtype=np.int64) * HOUR).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    late = (T.ms("2020-01-01") - T.ms(FROM)) // HOUR
    return {n: path([e for e in events(y, B["first"]) if e[0] >= late], r, month) for n, y in (("Korea", B["q"][:z]), ("Binance", v))}


def need(q: dict) -> str:
    if not q["chosen"]:
        raise SystemExit("no rule was chosen: the check years stay closed")
    if "candidate" in q:
        raise SystemExit("2022-23 was already opened")
    return q["chosen"]


def save(q: dict) -> None:
    (T.RES / "KOREA_SURGE.json").write_text(json.dumps(q, indent=1), encoding="utf-8")


def first() -> None:
    import provenance as PV
    B, R, cache = bench(), {}, {}
    D, K, y = B["D"], B["K"], B["D"]["year"]
    cover = {int(v): [int(B["cov"][y == v].any(0).sum()), float(np.median(B["cov"][y == v].sum(1)))] for v in FIRST + SECOND}
    print("covered coins, median a bar", cover, flush=True)
    look = hourly(B)
    for n, v in look.items():
        print(n, v, flush=True)
    S = rules(B["k"], B["b"], B["prem"], B["z1"], B["cov"])
    for n, m in S.items():
        for x in EXITS:
            r = R[f"{n}|{x}"] = L.measure(K, TC.inside(D, m, FIRST), x, FIRST, cache, B["cov"])[0]
            print(time.strftime("%H:%M"), f"{n}|{x}", {a: (round(v, 2) if isinstance(v, float) else v) for a, v in r.items()}, flush=True)
    best = L.choose(R)
    save({"spec": "korea-surge-0101-spec.md", "verdict": None if best else "NO_RULE", "chosen": best, "first": R, "what comes first": look, "coverage": cover, "provenance": PV.block()})
    print("chosen", best)


def check() -> None:
    import work_talk as WT
    import provenance as PV
    q = json.loads((T.RES / "KOREA_SURGE.json").read_text(encoding="utf-8"))
    best = need(q)
    B, cache, plain = bench(), {}, {}
    D, K, (n, x) = B["D"], B["K"], best.split("|")

    def signal(k, prem):
        return TC.inside(D, rules(k, B["b"], prem, B["z1"], B["cov"])[n], SECOND)
    r, t = L.measure(K, signal(B["k"], B["prem"]), x, SECOND, cache, B["cov"])
    st = C.play(D, TC.inside(D, B["start"], SECOND), "B", plain)
    one, two = SP.pool(D, [st], SECOND), SP.pool(D, [st, t], SECOND)
    r.update(book_start=sum(v["growth"] for v in one.values()), book_both=sum(v["growth"] for v in two.values()))
    shift = [TC.stats(K, C.play(K, signal(*moved((B["k"], B["prem"]), 100 + i)), x, cache), SECOND)["excess"] for i in range(SHIFTS)]
    q["verdict"] = "PASSED" if WT.passed(r, shift) else "NOT_PASSED"
    q.update(candidate=r, moved=shift, sees=1.683 * (r["80"][1] - r["80"][0]) / 2.563, start=TC.stats(D, st, SECOND), check_provenance=PV.block())
    save(q)
    print(q["verdict"], json.dumps({"check": r, "moved": shift, "sees": q["sees"]}, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["fetch"]:
        fetch()
    elif a in (["choose"], ["check"]):
        PV.require_clean()
        first() if a == ["choose"] else check()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
