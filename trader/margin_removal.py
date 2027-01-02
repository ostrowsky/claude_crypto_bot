"""A coin can no longer be borrowed on margin (margin-removal-0102-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 margin_removal.py run
Reads trader/margin_notices.json and the bench, writes docs/audit/results/MARGIN_REMOVAL.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402

E, T, P, BPD = C.E, C.T, C.P, C.BPD
HOLD, NEAR, BEFORE, LEVEL = 7 * BPD, 20, 30 * BPD, .80
WEEKS = [w for w in range(-26, 27) if abs(w) >= 2]


def table() -> list:
    return json.loads((HERE / "margin_notices.json").read_text(encoding="utf-8"))["events"]


def bar(release: str) -> int:
    """First 4h open at least five minutes after the release."""
    h, m = map(int, release[11:16].split(":"))
    return int(-(-(T.ms(release[:10]) + (h * 60 + m + 5) * 60_000 - T.ms(T.START)) // P.BAR_MS))


def there(D: dict, e: int) -> np.ndarray:
    return D["live"][e - 1] & D["live"][e] & (D["last"][e - 1] > e)


def neighbours(D: dict, e: int, c: int, events: set) -> np.ndarray:
    """The pairs nearest in turnover of the 30 days before the open of e; coins of the table are left out."""
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.log(np.nansum(D["q"][max(0, e - BEFORE):e], 0))
    k = np.array([i for i in np.flatnonzero(there(D, e) & np.isfinite(q)) if i not in events and i != c])
    return k[np.argsort(np.abs(q[k] - q[c]), kind="stable")[:NEAR]]


def move(D: dict, e: int, c, hold: int = HOLD):
    """Net of one or several pairs, %; a pair that stops trading is sold at its last open."""
    x = np.minimum(e + hold, D["last"][e - 1, c] - 1)
    return 100 * (D["px"][x, c] / D["px"][e, c] * P.KEEP - 1)


def trade(D: dict, e: int, c: int, events: set):
    if e < BEFORE or e + HOLD >= len(D["px"]) or not there(D, e)[c]:
        return None
    g = neighbours(D, e, c, events)
    if len(g) < NEAR:
        return None
    net, near = float(move(D, e, c)), move(D, e, g)
    return {"e": e, "c": c, "net": net, "excess": net - float(near.mean()), "near": near.tolist()}


def judge(t: list, luck: list, moved: list) -> dict:
    x, n = np.array([v["excess"] for v in t]), np.unique([v["notice"] for v in t], return_inverse=True)[1]
    k = n.max() + 1
    s, m = np.bincount(n, x, k), np.bincount(n, minlength=k)
    i = np.random.default_rng(102).integers(0, k, (20_000, k))
    d = s[i].sum(1) / m[i].sum(1)
    half = [float(x[n < k / 2].mean()), float(x[n >= k / 2].mean())]
    net = float(np.mean([v["net"] for v in t]))
    out = {"n": len(x), "notices": int(k), "excess": float(x.mean()), "80": np.percentile(d, [10, 90]).round(2).tolist(), "p": float((d > 0).mean()), "sees": float(1.683 * d.std()), "net": net,
           "median": float(np.median([v["net"] for v in t])), "won": 100 * float(np.mean([v["net"] > 0 for v in t])), "cut3": float(np.sort(x)[:-3].mean()), "halves": half,
           "above": int(sum(x.mean() > v for v in luck)), "above_moved": int(sum(x.mean() > v for v in moved))}
    ok = out["p"] >= LEVEL and net > 0 and out["cut3"] > 0 and min(half) > 0 and out["above"] >= 80 and out["above_moved"] >= 40
    return {**out, "verdict": "PASSED" if ok else "NOT_PASSED"}


def run() -> None:
    import experiment_p6_newdata as X
    import provenance as PV
    PV.require_clean()
    D = E.load()
    names = [str(s) for s in D["names"]]
    D["q"] = C.turnover({s: g for s, g in ((s, C.pieces(s)) for s in sorted(X.own_pairs())) if g}, names)
    at, ev = {s: i for i, s in enumerate(names)}, table()
    notice = {r: i for i, r in enumerate(sorted({v["release"] for v in ev}))}
    events = {at[v["coin"] + "USDT"] for v in ev if v["coin"] + "USDT" in at}

    def play(kinds, weeks=0):
        out = []
        for v in ev:
            c = at.get(v["coin"] + "USDT")
            t = trade(D, bar(v["release"]) + weeks * 7 * BPD, c, events) if v["kind"] in kinds and c is not None else None
            if t:
                out.append({**t, "notice": notice[v["release"]], "coin": v["coin"]})
        return out
    res = {}
    for name, kinds in (("CROSS", ("CROSS",)), ("WIDE", ("CROSS", "OTHER"))):
        t, r = play(kinds), np.random.default_rng(103)
        luck = [float(np.mean([v["near"][r.integers(NEAR)] - np.mean(v["near"]) for v in t])) for _ in range(100)]
        moved = [float(np.mean([v["excess"] for v in play(kinds, w)])) for w in WEEKS]
        diff = lambda a, b: float(np.mean([100 * (D["px"][v["e"] + b, v["c"]] / D["px"][v["e"] + a, v["c"]] - (D["px"][v["e"] + b, g] / D["px"][v["e"] + a, g]).mean())        # noqa: E731
                                           for v in t for g in [neighbours(D, v["e"], v["c"], events)]]))
        res[name] = {**judge(t, luck, moved), "day_before": diff(-BPD, 0), "week_before": diff(-7 * BPD, 0), "by_day": [round(diff(0, k * BPD), 2) for k in range(1, 15)],
                     "luck": np.percentile(luck, [10, 50, 90]).round(2).tolist(), "moved": np.percentile(moved, [10, 50, 90]).round(2).tolist(),
                     "trades": [[v["coin"], v["notice"], round(v["net"], 2), round(v["excess"], 2)] for v in t]}
        print(name, json.dumps(res[name]), flush=True)
    (T.RES / "MARGIN_REMOVAL.json").write_text(json.dumps({"spec": "margin-removal-0102-spec.md", **res, "provenance": PV.block()}, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    if list(sys.argv[1:] if argv is None else argv) == ["run"]:
        run()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
