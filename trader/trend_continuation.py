"""Buying a trend that already runs, after a pullback (trend-continuation-1230-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 trend_continuation.py choose     2020-21, writes the choice
                                              trend_continuation.py fair N     1001-1005, the chosen candidate on a fair history
                                              trend_continuation.py check      2022-23, once
Writes trader/runtime/trend_continuation/ and docs/audit/results/TREND_CONTINUATION.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402

E, T, BPD, WORLDS, LEVEL = C.E, C.T, C.BPD, C.WORLDS, C.LEVEL
FIRST, SECOND, LEAST = (2020, 2021), (2022, 2023), 50
WINDOW, LEG, BACK = 180, np.log(1.2), .25
GRID = {f"L{d}_Q{int(100 * q)}_n{n}|{x}": (d * BPD, q, n, x) for d, q, n, x in product((14, 30), (.10, .20), (6, 12), ("B", "X8"))}


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "trend_continuation"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ the rule, known at the close of bar j
def shape(c, last, n: int) -> np.ndarray:
    """A leg of 20%, a pullback of a quarter or more above the old low, and a close above the n before it, below the peak."""
    c, out = np.asarray(c, float), np.zeros(np.shape(c), bool)
    for i in range(c.shape[1]):
        w = np.lib.stride_tricks.sliding_window_view(c[:, i], WINDOW + 1)            # rows end at bar WINDOW + row
        j = np.flatnonzero(np.isfinite(w).all(1) & (last[WINDOW:, i] == last[:len(w), i]))
        if not len(j):
            continue
        w = np.log(w[j])
        now, old, k = w[:, -1], w[:, :-1], np.arange(len(j))
        p = old.argmax(1)
        peak, low0 = old[k, p], np.minimum.accumulate(old, 1)[k, p]
        after = np.c_[np.minimum.accumulate(old[:, ::-1], 1)[:, ::-1], np.full(len(j), np.inf)][k, p + 1]
        leg = peak - low0
        good = (leg >= LEG) & np.isfinite(after) & (peak - after >= BACK * leg) & (after > low0) & (now < peak) & (now > old[:, -n:].max(1))
        out[WINDOW + j[good], i] = True
    return out


def strong(c, last, ok, back: int, share: float) -> np.ndarray:
    """The best share of the eligible coins of a bar by the return of the last `back` bars."""
    c, out = np.asarray(c, float), np.zeros(np.shape(c), bool)
    r = np.full(c.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[back:] = np.where(ok[back:] & (last[back:] == last[:-back]), c[back:] / c[:-back], np.nan)
    for j in range(back, len(c)):
        k = np.flatnonzero(np.isfinite(r[j]))
        if len(k) >= 10:
            out[j, k[np.argsort(-r[j, k], kind="stable")[:max(1, int(round(share * len(k))))]]] = True
    return out


def signals(D: dict, name: str) -> tuple:
    """(signals, strong coins without the pullback)"""
    back, share, n, _ = GRID[name]
    s = strong(D["c"], D["last"], D["ok"], back, share)
    m = s & shape(D["c"], D["last"], n) & D["ok"]
    return m & ~np.r_[np.zeros((1, m.shape[1]), bool), m[:-1]], s


def inside(D: dict, m, years) -> np.ndarray:
    return m & np.isin(D["year"], years)[:, None]


# ------------------------------------------------------------------ numbers
def firsts(t: dict) -> np.ndarray:
    return np.r_[True, (np.diff(t["j"]) != 0) | (np.diff(t["c"]) != 0)]


def stats(D: dict, t: dict, years) -> dict:
    if not len(t["j"]):
        return {"n": 0, "least": 0, "net": -99., "excess": -99., "p": 0., "80": [-99., -99.], "years": {y: -99. for y in years}}
    j = t["j"][firsts(t)].astype(int)
    net, ex, y = E.whole(t, "net"), E.whole(t, "excess"), D["year"][j]
    m = D["month"][j] - D["month"][D["year"] == years[0]].min()
    size = 12 * len(years)
    z = C.draws(np.bincount(m, ex, size)[None], np.bincount(m, minlength=size)[None].astype(float))[:, 0]
    return {"n": len(j), "least": int(min((y == v).sum() for v in years)), "net": float(net.mean()), "excess": float(ex.mean()), "p": float((z > 0).mean()),
            "80": np.percentile(z, [10, 90]).round(3).tolist(), "years": {v: float(ex[y == v].mean()) if (y == v).any() else -99. for v in years}}


def more(D: dict, t: dict) -> dict:
    k = firsts(t)
    j, c, net, ex = t["j"][k].astype(int), t["c"][k].astype(int), E.whole(t, "net"), E.whole(t, "excess")
    return {"median": float(np.median(net)), "won": 100 * float((net > 0).mean()), "cut": C.without_best(ex), "early": 100 * float(np.nanmean(D["early"][j, c])),
            "early_any": 100 * float(np.nanmean(D["early"][np.unique(j)])), "days": float((t["x"] - t["e"]).mean() / BPD), "coins": len(np.unique(c)), "bars": len(np.unique(j)),
            "net_years": {int(v): float(net[D["year"][j] == v].mean()) for v in np.unique(D["year"][j])}}


def choose(R: dict):
    ok = [n for n, r in R.items() if r["least"] >= LEAST and r["net"] > 0 and r["p"] >= LEVEL and all(v > 0 for v in r["years"].values())]
    return max(ok, key=lambda n: R[n]["80"][0], default=None)


def passed(r: dict, fair) -> bool:
    return bool(r["p"] >= LEVEL and all(v > 0 for v in r["years"].values()) and r["net"] > 0 and sum(r["excess"] > v for v in fair) >= 4)


# ------------------------------------------------------------------ steps
def first() -> None:
    import provenance as PV
    D, R, cache = E.load(), {}, {}
    for n in GRID:
        t = C.play(D, inside(D, signals(D, n)[0], FIRST), GRID[n][3], cache)
        R[n] = stats(D, t, FIRST)
        if R[n]["n"]:
            R[n].update(more(D, t))
        print(n, {k: R[n][k] for k in ("n", "least", "net", "excess", "p", "80", "years")}, flush=True)
    best = choose(R)
    (folder() / "choice.json").write_text(json.dumps({"chosen": best, "first": R, "provenance": PV.block()}, indent=1), encoding="utf-8")
    if best is None:
        write({"verdict": "NO_RULE", "chosen": None, "first": R})
    print("chosen", best)


def write(out: dict) -> None:
    import provenance as PV
    (T.RES / "TREND_CONTINUATION.json").write_text(json.dumps({"spec": "trend-continuation-1230-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")


def fair(w: int, q: dict) -> None:
    n, f = need(q), folder() / f"w{w}.json"
    if f.exists():
        return
    D = E.rows(w)
    del D["X"]
    D = E.unpack(D)
    m = signals(D, n)[0]
    out = {str(y): stats(D, C.play(D, inside(D, m, y), GRID[n][3], {}), y) for y in (FIRST, SECOND)}
    f.write_text(json.dumps(out), encoding="utf-8")
    print("fair", w, "done", flush=True)                            # no number is shown before the check


def need(q: dict) -> str:
    if not q.get("chosen"):
        raise SystemExit("no candidate was chosen on 2020-21: 2022-23 stays closed")
    return q["chosen"]


def check(q: dict) -> None:
    n = need(q)
    F = [json.loads((folder() / f"w{w}.json").read_text(encoding="utf-8")) for w in WORLDS]
    D, cache, x = E.load(), {}, GRID[n][3]
    m, s = signals(D, n)
    t = C.play(D, inside(D, m, SECOND), x, cache)
    r, start = stats(D, t, SECOND), inside(D, E.mask(D, "START"), SECOND)
    bars = np.zeros(len(m), bool)
    bars[np.unique(t["j"]).astype(int)] = True
    k = firsts(t)
    near = [bool(start[max(0, a - 3 * BPD):a + 3 * BPD + 1, b].any()) for a, b in zip(t["j"][k].astype(int), t["c"][k].astype(int))]
    beside = {"strong_same_bars": stats(D, C.play(D, inside(D, s & bars[:, None], SECOND), x, cache), SECOND), "start_B": stats(D, C.play(D, start, "B", cache), SECOND),
              "near_a_START_signal": 100 * float(np.mean(near))}
    fairs = [f[str(SECOND)]["excess"] for f in F]
    write({"verdict": "PASSED" if passed(r, fairs) else "NOT_PASSED", "chosen": n, "check": {**r, **more(D, t)}, "fair": fairs, "fair_first": [f[str(FIRST)]["excess"] for f in F],
           "beside": beside, "first": q["first"]})
    print(json.dumps({"verdict": passed(r, fairs), "check": {**r, **more(D, t)}, "fair": fairs, "beside": beside}, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a == ["choose"]:
        PV.require_clean()
        first()
    elif len(a) == 2 and a[0] == "fair" or a == ["check"]:
        PV.require_clean()
        q = json.loads((folder() / "choice.json").read_text(encoding="utf-8"))
        fair(int(a[1]), q) if a[0] == "fair" else check(q)
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
