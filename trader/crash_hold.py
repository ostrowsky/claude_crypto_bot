"""Buying after a market-wide crash and holding to the end of the rise (crash-hold-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 crash_hold.py run
Reads the 15m stores before 2024; writes docs/audit/results/CRASH_HOLD.json.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

M15, DAY = 900_000, 86_400_000
WINDOWS = (("bh", "2018-03-01", "2023-01-01"), ("live", "2023-03-01", "2024-01-01"))
END, LOOK, AHEAD, NEAR, BOOT, FLIPS, LEVEL = "2024-01-01", 200, 200, 5, 20_000, 2000, .80
FEATURES, EXITS = ("fall", "before60", "turnover", "sd"), ("h24", "B", "WIDE")


# ------------------------------------------------------------------ one coin at one moment
def bars_from(x: dict, at: int):
    """(4h bars counted from the 15m bar that opens at `at`, the bar of the purchase)."""
    import trend_picker as T
    a, b = np.searchsorted(x["t"], (at - LOOK * DAY, at + AHEAD * DAY))
    off = at % P.BAR_MS
    y = P.to_4h(x["t"][a:b] - off, *(x[k][a:b].astype(float) for k in "ohlc"), x["c"][a:b].astype(float) * x["v"][a:b])
    for g in T.mend(y) if len(y["t"]) else []:
        e = int(np.searchsorted(g["t"], at - off))
        if e < len(g["t"]) and g["t"][e] == at - off:
            return g, e
    return y, -1


def results(x: dict, at: int):
    """Net % of the three exits, hindsight grade and the features known at the purchase; None when the coin cannot be judged."""
    import hold_model as H
    import p6_depth as D
    i = int(np.searchsorted(x["t"], at))
    if i >= len(x["t"]) or x["t"][i] != at:
        return None
    g, e = bars_from(x, at)
    if e < 61 * P.BPD - 1 or e >= len(g["t"]) - 1:
        return None
    s = P.prepare(g)
    if not np.isfinite(s["sd"][e - 1]):
        return None
    o, c, n = s["o"], s["c"], len(s["c"])
    q, w = D.exit_b(s, e), H.path(s, e)[0]
    net = q["net"] if q["x"] > 0 else q["last"]
    y = P.grade(s, P.labels(s), e, {"x": q["x"], "net": net})
    d1 = o[e + P.BPD] if e + P.BPD < n else c[-1]
    return {"h24": 100 * (d1 / o[e] * P.KEEP - 1), "B": 100 * net, "WIDE": 100 * (o[w] / o[e] * P.KEEP - 1), "days": ((q["x"] if q["x"] > 0 else n - 1) - e) / P.BPD,
            "early": float(y["early"]) if y["known"] else np.nan, "fall": float(np.log(o[e] / c[e - 2])), "before60": float(np.log(c[e - 2] / c[max(0, e - 2 - 60 * P.BPD)])),
            "turnover": float(s["q"][max(0, e - 181):e - 1].sum()), "sd": float(s["sd"][e - 1])}


def _coin(a):
    import experiment_p6_newdata as E
    sym, moments = a
    x = E.raw15(sym)
    if not x:
        return []
    k = x["t"] < int(np.datetime64(END, "ms").astype(np.int64))
    x = {n: v[k] for n, v in x.items()}
    return [(m, sym, r) for m, at in moments if (r := results(x, at)) is not None]


# ------------------------------------------------------------------ judgement
def draws(x, month) -> np.ndarray:
    _, i = np.unique(month, return_inverse=True)
    n = i.max() + 1
    s, c = np.bincount(i, x, n), np.bincount(i, minlength=n)
    z = np.random.default_rng(1231).integers(0, n, (BOOT, n))
    return s[z].sum(1) / c[z].sum(1)


def family(z, month) -> tuple:
    """(t of every column over months, share of random flips of whole months whose largest t is below)."""
    _, i = np.unique(month, return_inverse=True)
    n = i.max() + 1
    s = np.array([np.bincount(i, v, n) for v in np.asarray(z, float).T])          # cells x months
    t = lambda q: q.sum(1) / np.sqrt((q ** 2).sum(1))                 # noqa: E731
    f = np.random.default_rng(1232).integers(0, 2, (FLIPS, n)) * 2 - 1
    top = np.array([t(s * k).max() for k in f])
    v = t(s)
    return v, np.array([(top < u).mean() for u in v])


def verdict(r: dict) -> str:
    ok = min(r["p_net"], r["p_excess"], r["p_vs_24h"]) >= LEVEL and r["net_without_two"] > 0 and r["years_up"] * 2 > r["years"]
    return "HOLD_WORTH" if ok else "NOT_PASSED"


# ------------------------------------------------------------------ the study
def moments() -> tuple:
    """[(kind, event number, purchase ms, coins)] and the crash bars; ordinary moments of the same month."""
    import experiment_p6_newdata as E
    import trader_config as TC
    TC.RUNTIME = E.DATA                                            # the stores live in the main checkout; read only
    import cap
    import experiment_cap as X
    c, out = X.candidates()[X.RULE_2026], []
    n = 0
    for kind, lo, hi in WINDOWS:
        grid, pairs, uni = X.load_window(kind, lo, hi, cut=END)
        ev = cap.events(cap.breadth(grid, pairs, uni, c["W"], c["Y"]), c["X"], c["H"])
        month = P.months(grid)
        for i in ev:
            if i + 2 >= len(grid):
                continue
            pool = np.flatnonzero(month == month[i])
            pool = pool[pool + 2 < len(grid)]
            out.append(("crash", n, int(grid[i + 2]), X._syms_at(grid, uni, i)))
            for j in np.random.default_rng((1231, n)).choice(pool, NEAR, replace=False):
                out.append(("near", n, int(grid[j + 2]), X._syms_at(grid, uni, int(j))))
            n += 1
    return out, n


def study() -> dict:
    M, n = moments()
    by = {}
    for m, (_, _, at, coins) in enumerate(M):
        for s in coins:
            by.setdefault(s, []).append((m, at))
    R = [[] for _ in M]
    with Pool(5) as p:
        for v in p.imap_unordered(_coin, sorted(by.items()), 2):
            for m, s, r in v:
                R[m].append(r)
    mean = lambda v, k: float(np.nanmean([r[k] for r in v])) if v else np.nan      # noqa: E731
    keys = (*EXITS, "days", "early")
    ev = [m for m, z in enumerate(M) if z[0] == "crash" and len(R[m]) >= 20]
    near = {e: [m for m, z in enumerate(M) if z[0] == "near" and z[1] == e and len(R[m]) >= 20] for e in range(n)}
    ev = [m for m in ev if near[M[m][1]]]
    A = {k: np.array([mean(R[m], k) for m in ev]) for k in keys}
    N = {k: np.array([np.mean([mean(R[j], k) for j in near[M[m][1]]]) for m in ev]) for k in keys}
    at = np.array([M[m][2] for m in ev], np.int64)
    month = P.months(at)
    yr = month // 12 + 1970
    iv = lambda v: [float(q) for q in np.percentile(v, [10, 90])]                  # noqa: E731
    exits = {}
    for k in EXITS:
        a, b = draws(A[k], month), draws(A[k] - N[k], month)
        exits[k] = {"net": float(A[k].mean()), "net_80": iv(a), "p_net": float((a > 0).mean()), "median": float(np.median(A[k])), "won": 100 * float((A[k] > 0).mean()), "ordinary": float(N[k].mean()),
                    "excess": float((A[k] - N[k]).mean()), "excess_80": iv(b), "p_excess": float((b > 0).mean()), "without_two": float(np.sort(A[k])[:-2].mean()),
                    "years": {int(y): [int((yr == y).sum()), round(float(A[k][yr == y].mean()), 2), round(float((A[k] - N[k])[yr == y].mean()), 2)] for y in np.unique(yr)}}
    d = draws(A["B"] - A["h24"], month)
    yb = [v[1] for v in exits["B"]["years"].values() if v[0] >= 3]
    # which coins
    cells, names = [], [(f, q, k) for f in FEATURES for k in ("h24", "B") for q in range(3)]
    for m in ev:
        v, row = R[m], []
        for f in FEATURES:
            o = np.argsort(np.argsort([r[f] for r in v], kind="stable")) * 3 // len(v)
            for k in ("h24", "B"):
                y = np.array([r[k] for r in v])
                g = np.array([y[o == q].mean() for q in range(3)])
                row += (g - g.mean()).tolist()
        cells.append(row)
    cells = np.array(cells)
    t, rank = family(cells, month)
    r = {"events": n, "judged": len(ev), "months": len(np.unique(month)), "coins_an_event": float(np.mean([len(R[m]) for m in ev])), "exits": exits,
         "B_minus_24h": float((A["B"] - A["h24"]).mean()), "B_minus_24h_80": iv(d), "p_vs_24h": float((d > 0).mean()), "p_net": exits["B"]["p_net"], "p_excess": exits["B"]["p_excess"], "net_without_two": exits["B"]["without_two"],
         "years": len(yb), "years_up": sum(v > 0 for v in yb), "days_B": float(A["days"].mean()), "early": 100 * float(np.nanmean(A["early"])), "early_ordinary": 100 * float(np.nanmean(N["early"])),
         "cells": [{"feature": f, "third": q + 1, "exit": k, "value": round(float(cells[:, i].mean()), 2), "t": round(float(t[i]), 2), "above": round(float(rank[i]), 3)} for i, (f, q, k) in enumerate(names)],
         "list": [{"at": str(np.datetime64(int(x), "ms"))[:16], "coins": len(R[m]), **{k: round(float(A[k][i]), 1) for k in keys[:4]}} for i, (m, x) in enumerate(zip(ev, at))]}
    r["verdict"] = verdict(r)
    return r


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    r = study()
    (E.RES / "CRASH_HOLD.json").write_text(json.dumps({"spec": "crash-hold-1227-spec.md", "result": r, "provenance": PV.block()}, indent=1, default=float), encoding="utf-8")
    for x in r.pop("list"):
        print(x)
    for x in sorted(r.pop("cells"), key=lambda q: -q["t"]):
        print(x)
    print(json.dumps(r, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
