"""The single look of the trend picker at 2026 (trend-picker-2026-1226-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 trend_picker_2026.py fetch    15m candles after the archive, public GET, no key
                                              trend_picker_2026.py look     fair histories first, then the look, once
Writes trader/runtime/look2026/, trader/runtime/trend_picker/ and docs/audit/results/TREND_PICKER_2026.json.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import trend_picker as T          # noqa: E402

P, STORE, FROM, TO, YEARS, FAIR = T.P, "look2026", "2026-10-25", "2026-12-26", (2026,), 5
BASE_COIN = T._coin


def coins() -> list:
    return json.loads((HERE.parent / "files/watchlist.json").read_text(encoding="utf-8"))


def use_new_store() -> None:
    import experiment_p6_newdata as E
    if STORE not in E.STORES:
        E.STORES = (*E.STORES, STORE)


def overlap(t0, c0, t1, c1):
    """(common bars, how many of them have another close)."""
    _, i, j = np.intersect1d(t0, t1, return_indices=True)
    return len(i), int((~np.isclose(np.asarray(c0)[i], np.asarray(c1)[j], rtol=1e-6)).sum())


def fetch() -> None:
    import experiment_p6_newdata as E
    d = E.DATA / STORE
    d.mkdir(exist_ok=True)
    for sym in coins():
        a, end, rows = T.ms(FROM), T.ms(TO), []
        while a < end:
            u = f"https://api.binance.com/api/v3/klines?symbol={sym}&interval=15m&limit=1000&startTime={a}&endTime={end - 1}"
            with urllib.request.urlopen(u, timeout=30) as r:
                x = json.loads(r.read())
            if not x:
                break
            rows += x
            a = int(x[-1][0]) + 900_000
            time.sleep(.15)
        z = np.array([[float(v) for v in q[:6]] for q in rows])
        t = z[:, 0].astype(np.int64)
        with np.load(E.DATA / "history" / f"{sym}_15m.npz") as h:
            n, bad = overlap(h["t"], h["c"], t, z[:, 4])
        if n < 500 or bad or (np.diff(t) != 900_000).any() or t[-1] != end - 900_000:
            raise RuntimeError(f"{sym}: overlap {n}, unequal {bad}, bars {len(t)}, last {np.datetime64(int(t[-1]), 'ms')}")
        np.savez(d / f"{sym}_15m.npz", t=t, **{k: z[:, i + 1] for i, k in enumerate("ohlcv")})
    print("coins", len(coins()), "bars each", len(t), "overlap equal", n)


def _market():
    import experiment_p6_newdata as E
    import fair_game as F
    f = F.folder() / "market_2026.npz"
    if not f.exists():
        use_new_store()
        a, b = (T.ms(d) // P.BAR_MS for d in ("2017-08-01", "2027-01-01"))
        s, n = np.zeros(b - a), np.zeros(b - a)
        for sym in E.own_pairs():
            x = E.own_bars(sym)
            if len(x["t"]) < 2:
                continue
            k = x["t"] // P.BAR_MS - a
            g = np.flatnonzero((np.diff(k) == 1) & (k[1:] >= 0) & (k[1:] < b - a)) + 1
            s[k[g]] += np.log(x["c"][g] / x["c"][g - 1])
            n[k[g]] += 1
        np.savez(f, first=a, m=np.where(n >= 5, s / np.maximum(n, 1), 0.))
    with np.load(f) as z:
        F._M[:] = [(int(z["first"]), z["m"])]


def _coin(a):
    use_new_store()
    if a[2]:
        _market()
    return BASE_COIN(a)


def refuse(exists: bool):
    return "the look at 2026 was already taken" if exists else None


def passes(r: dict, above: int) -> bool:
    return T.passes(r) and above >= 4


def without_best(x, control: list, share: float = .02):
    """Mean of the trades without the best share, and the mean of the controls each cut in the same way."""
    cut = lambda v: float(np.mean(np.sort(v)[:len(v) - max(1, round(share * len(v)))]))      # noqa: E731
    return cut(np.asarray(x)), float(np.mean([cut(np.asarray(c)) for c in control]))


def detail(D: dict) -> dict:
    (y, a, S, _), = T.scores(D, "START", YEARS)
    k = slice(a, a + len(S))
    stop = np.where(D["stop"][k] >= 0, D["stop"][k] - a, -1)
    j, c = np.array([(p + a, q) for p, q in T.pick(S, T.floors(S), stop)]).T
    net = D["net"][j, c]
    t = (T.ms(T.START) + j.astype(np.int64) * P.BAR_MS).astype("datetime64[ms]")
    dm = T.against(D["net"], list(zip(j, c)))
    same = [v[np.isfinite(v)] for v in D["net"][j]]
    q = (t.astype("datetime64[M]").astype(int) % 12) // 3 + 1
    a, b = without_best(net, same)
    return {"months": t.astype("datetime64[M]").astype(int).tolist(), "money_each": [round(float(v), 3) for v in dm],
            "quarters": {int(u): {"n": int((q == u).sum()), "net": round(float(net[q == u].mean()), 2), "money": round(float(np.nanmean(dm[q == u])), 2)} for u in np.unique(q)},
            "without_best_2pct": {"signals": a, "control": b}, "control_net": float(np.mean([v.mean() for v in same])),
            "control_median": float(np.mean([np.median(v) for v in same])), "open_at_the_end": int((D["stop"][j, c] >= D["stop"].max()).sum()),
            "days": int((T.ms(TO) - T.ms("2026-01-01")) // T.DAY),
            "largest": [(str(D["coins"][c[i]]), str(t[i])[:10], round(float(net[i]), 1)) for i in np.argsort(-net)[:5]]}


def look() -> None:
    import provenance as PV
    f = T.RES / "TREND_PICKER_2026.json"
    PV.require_clean()
    if refuse(f.exists()):
        sys.exit(refuse(True))
    T._coin = _coin
    _market()
    keys, R = ("n", "early_minus", "money", "p_money", "net"), []
    for w in range(FAIR):
        T.WINDOWS[f"look2026_fair{w}"] = ("2027-01-01", YEARS, 1001 + w)
        T.build(f"look2026_fair{w}")
        r = T.judge(T.load(f"look2026_fair{w}"), "START", YEARS)
        R.append({k: r[k] for k in keys})
        print(w, R[-1], flush=True)
    T.WINDOWS["look2026"] = ("2027-01-01", YEARS, 0)
    T.build("look2026")
    D = T.load("look2026")
    r, d = T.judge(D, "START", YEARS), detail(D)
    r["per_day"] = r["n"] / d["days"]
    r.pop("days_without")                                          # judge() counts a whole year
    above = sum(r["money"] > x["money"] for x in R)
    out = {"spec": "trend-picker-2026-1226-spec.md", "verdict": "TRIAL" if passes(r, above) else "NOT_PASSED", "above_fair": above, "result": r, "detail": d, "fair": R, "provenance": PV.block()}
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    d = {k: v for k, v in d.items() if k not in ("months", "money_each")}
    print(json.dumps({"verdict": out["verdict"], "above_fair": above, "result": r, "detail": d}, indent=1))


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a == ["fetch"]:
        fetch()
    elif a == ["look"]:
        look()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
