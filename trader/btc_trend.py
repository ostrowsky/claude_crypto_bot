"""A separate BTC trend signal: 4 entries x 2 exits against shuffled BTC bars (btc-trend-signal-1225-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 btc_trend.py choose | look | look2 | case
Reads the 15m archive and public 4h klines after it. Writes docs/audit/results/BTC_TREND_{CHOICE,LOOK,LOOK2}.json.
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402
import p6_depth as D              # noqa: E402
import p6_null as Z               # noqa: E402

ENTRIES, EXITS = ("HIGH5", "HIGH20", "REBOUND", "SURGE"), ("B", "WIDE")
SURGE_SD, SURGE_AGE, REBOUND_SD, STOP_SD = 1.5, 30, 2.0, 2.5
MIN_CAUGHT, MIN_N, WORLDS, WARM = .40, 20, 300, 720
WINDOWS = {"choose": ("2018-03-01", "2023-01-01"), "look": ("2023-01-01", "2026-12-22")}
SECOND, SHARE2 = "HIGH20|B", .975                              # section 9 of the spec
RES = HERE.parent / "docs/audit/results"


# ------------------------------------------------------------------ bars
def fill(b: dict) -> dict:
    """Missing 4h bars become flat bars at the previous close, volume 0."""
    t = np.arange(b["t"][0], b["t"][-1] + P.BAR_MS, P.BAR_MS, dtype=np.int64)
    i = np.searchsorted(b["t"], t, side="right") - 1
    miss = b["t"][i] != t
    return {"t": t, "q": np.where(miss, 0., b["q"][i]), **{k: np.where(miss, b["c"][i], b[k][i]) for k in "ohlc"}}


# ------------------------------------------------------------------ rules
def entries(s: dict) -> dict:
    """Signals known at the close of bar j; the fill is the open of j + 1."""
    c, sd, lg, n = s["c"], s["sd"], np.log(s["c"]), len(s["c"])
    ok = np.isfinite(sd)
    with np.errstate(invalid="ignore"):
        out = {f"HIGH{d}": ok & (c > P._prior(c, d * P.BPD, np.max)) for d in (5, 20)}
        low = np.asarray(s["low"])
        out["REBOUND"] = P._first(ok & (low >= 0) & (lg - lg[np.maximum(low, 0)] >= REBOUND_SD * sd))
        r2 = np.r_[np.zeros(2), lg[2:] - lg[:-2]]
        surge = np.flatnonzero(ok & (r2 >= SURGE_SD * sd))
    f = np.zeros(n, bool)
    for k in surge:
        top = c[k]
        for j in range(k + 1, min(n, k + SURGE_AGE + 1)):
            if c[j] < c[k - 2]:
                break
            if j >= k + 2 and c[j] > top:
                f[j] = True
                break
            top = max(top, c[j])
    out["SURGE"] = f
    return out


def exit_wide(s: dict, e: int) -> dict:
    c, o, px = s["c"], s["o"], float(s["o"][e])
    pk, k = px, math.exp(-STOP_SD * float(s["sd"][e - 1]))
    for j in range(e, len(c) - 1):
        pk = max(pk, float(c[j]))
        if c[j] < pk * k:
            return {"x": j + 1, "why": "trail", "net": float(o[j + 1]) / px * P.KEEP - 1}
    return {"x": -1, "why": "end", "net": float("nan"), "last": float(c[-1]) / px * P.KEEP - 1}


def trades(s: dict, sig, ex: str) -> list:
    """(fill bar, exit fill bar, net); one position at a time; the last one may be marked at the end of the data."""
    out, free, n, go = [], 1, len(s["c"]), D.exit_b if ex == "B" else exit_wide
    for j in np.flatnonzero(sig):
        e = int(j) + 1
        if e < free or e >= n or not np.isfinite(s["sd"][j]):
            continue
        r = go(s, e)
        x = r["x"] if r["x"] > 0 else n - 1
        out.append((e, x, r["net"] if r["x"] > 0 else r["last"]))
        free = x + 1
    return out


# ------------------------------------------------------------------ measures and decisions
def measure(s: dict, z: list, R: list, lo: int, hi: int) -> dict:
    t, n = s["t"], len(s["t"])
    held = np.zeros(n, bool)
    for e, x, _ in z:
        held[e:x] = True
    step = np.r_[np.log(s["o"][1:] / s["o"][:-1]), 0.]
    R = [r for r in R if lo <= t[r["t0"]] < hi]
    z = [a for a in z if lo <= t[a[0]] < hi]
    got = sum(float(step[r["t0"] + 1:r["t1"] + 1][held[r["t0"] + 1:r["t1"] + 1]].sum()) for r in R)
    net = 100 * np.array([a[2] for a in z])
    m = max(len(z), 1)
    w = (t >= lo) & (t < hi)
    return {"trends": len(R), "n": len(z), "caught": sum(bool(held[r["third"]]) for r in R) / max(len(R), 1),
            "kept": got / max(sum(r["g"] for r in R), 1e-9), "exposure": float(held[w].mean()),
            "early": sum(any(r["t0"] < a[0] <= r["third"] for r in R) for a in z) / m,
            "false": sum(not any(r["t0"] < a[0] <= r["t1"] for r in R) for a in z) / m,
            "net": float(net.mean()) if len(net) else 0., "median": float(np.median(net)) if len(net) else 0.,
            "won": float((net > 0).mean()) if len(net) else 0., "days_held": float(np.mean([a[1] - a[0] for a in z]) / P.BPD) if z else 0.}


def choose(table: dict):
    ok = {k: v["z_kept"] for k, v in table.items() if v["caught"] >= MIN_CAUGHT and v["n"] >= MIN_N}
    return max(ok, key=ok.get) if ok else None


def verdict(r: dict, p95: dict) -> str:
    if r["caught"] < MIN_CAUGHT or r["kept"] <= p95["kept"]:
        return "NOT_PASSED"
    return "SHADOW" if r["net"] > 0 and r["net"] > p95["net"] else "INFO_ONLY"


def verdict2(r: dict) -> str:
    w = r["worlds"]
    if w["caught"]["share_below"] < SHARE2:
        return "NOT_PASSED"
    return "SHADOW" if r["net"] > 0 and w["net"]["share_below"] >= SHARE2 else "INFO_ONLY"


def look_blocked(choice, exists: bool):
    if exists:
        return "the look was already taken"
    if choice is None:
        return "no saved choice"
    return None if choice["winner"] else "STOP: nothing was chosen"


# ------------------------------------------------------------------ study
def series() -> dict:
    """BTC 4h bars: the archive, then public klines up to the last closed bar."""
    import experiment_p6_newdata as E
    b = E.own_bars("BTCUSDT")
    parts, a = [b], int(b["t"][-1]) + P.BAR_MS
    while True:
        u = f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=4h&limit=1000&startTime={a}"
        k = np.array(json.load(urllib.request.urlopen(u, timeout=30)), dtype=float).reshape(-1, 12)[:, [0, 1, 2, 3, 4, 7]]
        if len(k):
            parts.append(dict(zip(("t", "o", "h", "l", "c", "q"), k.T)))
        if len(k) < 1000:
            break
        a = int(k[-1, 0]) + P.BAR_MS
    b = {k: np.concatenate([p[k] for p in parts]) for k in b}
    b["t"] = b["t"].astype(np.int64)
    return fill({k: v[:-1] for k, v in b.items()})                 # the last kline is still open


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


def cut(b: dict, w: str) -> dict:
    i, j = np.searchsorted(b["t"], [ms(d) for d in WINDOWS[w]])
    return {k: v[max(0, i - WARM):j] for k, v in b.items()}


def run(b: dict, lo: int, hi: int, names) -> dict:
    s = P.prepare(b)
    R, f = P.rises(s), entries(s)
    return {k: measure(s, trades(s, f[k.split("|")[0]], k.split("|")[1]), R, lo, hi) for k in names}


def _world(a):
    b, i, lo, hi, names = a
    return run(Z.shuffle(b, np.random.default_rng([20261225, i])), lo, hi, names)


def study(b: dict, w: str, names) -> dict:
    lo, hi = (ms(d) for d in WINDOWS[w])
    b, out = cut(b, w), {}
    real = run(b, lo, hi, names)
    with Pool(4) as p:
        W = p.map(_world, [(b, i, lo, hi, names) for i in range(WORLDS)], 5)
    for k in names:
        r, q = real[k], {m: np.array([x[k][m] for x in W]) for m in ("caught", "kept", "early", "false", "net", "exposure", "n", "trends")}
        out[k] = {**r, "z_kept": float((r["kept"] - q["kept"].mean()) / q["kept"].std()),
                  "worlds": {m: {"median": float(np.median(v)), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                                 "share_below": float((v < r[m]).mean())} for m, v in q.items()}}
    return out


def listing(b: dict, name: str, lo: int, hi: int) -> list:
    s = P.prepare(b)
    d = lambda i: str(s["t"][i].astype("datetime64[ms]"))[:16]    # noqa: E731
    return [{"in": d(e), "price": float(s["o"][e]), "out": d(x), "net_pct": round(100 * v, 2), "open": x == len(s["t"]) - 1}
            for e, x, v in trades(s, entries(s)[name.split("|")[0]], name.split("|")[1]) if lo <= s["t"][e] < hi]


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    fc, fl = RES / "BTC_TREND_CHOICE.json", RES / "BTC_TREND_LOOK.json"
    choice = json.loads(fc.read_text(encoding="utf-8")) if fc.exists() else None
    names = [f"{e}|{x}" for e in ENTRIES for x in EXITS]
    if a[:1] == ["choose"]:
        t = study(series(), "choose", names)
        r, f = {"spec": "btc-trend-signal-1225-spec.md", "window": WINDOWS["choose"], "winner": choose(t), "table": t}, fc
    elif a[:1] in (["look"], ["look2"]):
        import provenance as PV
        PV.require_clean()
        two = a[0] == "look2"
        fl = RES / "BTC_TREND_LOOK2.json" if two else fl
        why = look_blocked(choice, fl.exists())
        if why:
            sys.exit(why)
        k, b = SECOND if two else choice["winner"], series()
        t = study(b, "look", [k])[k]
        L = listing(cut(b, "look"), k, *(ms(d) for d in WINDOWS["look"]))
        y = {}
        for x in L:
            y.setdefault(x["in"][:4], []).append(x["net_pct"])
        r = {"spec": "btc-trend-signal-1225-spec.md", "window": WINDOWS["look"], "winner": k, "result": t,
             "verdict": verdict2(t) if two else verdict(t, {m: t["worlds"][m]["p95"] for m in ("kept", "net")}),
             "by_year": {u: {"n": len(v), "net": round(float(np.mean(v)), 2)} for u, v in y.items()}, "trades": L, "provenance": PV.block()}
        f = fl
    elif a[:1] == ["case"]:
        b = series()
        for k in names:
            print(k, "<- chosen" if choice and choice["winner"] == k else "", listing(b, k, ms("2026-12-10"), ms("2027-01-01")))
        return 0
    else:
        print(__doc__)
        return 0
    f.write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k not in ("trades", "table")}, indent=1))
    for k, v in r.get("table", {}).items():
        print(k, {m: round(v[m], 3) for m in ("trends", "n", "caught", "kept", "exposure", "early", "false", "net", "median", "won", "days_held", "z_kept")},
              {m: (round(q["median"], 3), round(q["p95"], 3), q["share_below"]) for m, q in v["worlds"].items() if m in ("caught", "kept", "early", "net")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
