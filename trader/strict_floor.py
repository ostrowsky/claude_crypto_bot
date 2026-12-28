"""A stricter floor of the trend signals, one look at 2024-26 (strict-floor-1228-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 strict_floor.py fair     five fair histories, before the look
                                              strict_floor.py look     once
Writes trader/runtime/trend_wide/strict_fair.json and docs/audit/results/STRICT_FLOOR.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import task_ensemble as E         # noqa: E402
import trend_picker as T          # noqa: E402
import trend_picker_2026 as T26   # noqa: E402
import trend_wide as W            # noqa: E402

P, YEARS, NOW, STRICT = T.P, (2024, 2025, 2026), 1.5, .75


def floor(S, per_day: float) -> np.ndarray:
    f = E.floors(S, per_day)
    return np.r_[f, np.full(len(S) - len(f), np.nan)]


def table(D: dict, O: dict):
    """Core coins first, then the other pairs on the bars where their turnover is enough."""
    liquid = O["turn"] >= W.TURNOVER
    out = {}
    for q in ("net", "early", "stop"):
        far = np.full((len(D["net"]), len(O["names"])), -1 if q == "stop" else np.nan, np.int32 if q == "stop" else np.float32)
        far[O["bar"][liquid], O["coin"][liquid]] = O[q][liquid]
        out[q] = np.concatenate([D[q], far], 1)
    return out, liquid


def signals(world: int):
    D, O, own = W.load(world)
    V, liquid = table(D, O)
    n, c0, picks = len(D["net"]), D["net"].shape[1], {NOW: [], STRICT: []}
    for y in YEARS:
        a, b = E.at(f"{y}-01-01") - T.FLOOR_DAYS * P.BPD, min(E.at(f"{y + 1}-01-01"), n)
        k = W.train_rows(own["bar"], y) & np.isfinite(own["early"])
        m = W.fit("START", own["X"][k], own["early"][k])
        S = np.full((b - a, V["net"].shape[1]), np.nan)
        g = np.isfinite(D["net"][a:b])
        S[:, :c0][g] = W.predict("START", m, D["X"][a:b][g])
        r = np.flatnonzero(liquid & (O["bar"] >= a) & (O["bar"] < b))
        S[O["bar"][r] - a, c0 + O["coin"][r]] = W.predict("START", m, O["X"][r])
        for f in picks:
            with np.errstate(invalid="ignore"):
                hit = S >= floor(S[:, :c0], f)[:, None]
            picks[f] += [(j + a, c) for j, c in E.take(hit, np.where(V["stop"][a:b] >= 0, V["stop"][a:b] - a, -1))]
        print(world, y, {f: len(v) for f, v in picks.items()}, flush=True)
    return V, picks, c0


def result(V: dict, picks: dict, c0: int) -> dict:
    def cols(p):
        j, c = np.array(p).T
        m = W.months(j)
        return T.against(V["net"], p).astype(float), m, m // 12 + 1970, V["net"][j, c].astype(float), V["early"][j, c], c
    a, b = cols(picks[STRICT]), cols(picks[NOW])

    def one(v):
        d, m, y, net, early, c = v
        z = E.gain(d, m, y)
        return {"n": len(d), "money": z["gain"], "80": z["80"], "p": z["p"], "years": z["years"], "net": float(net.mean()), "median": float(np.median(net)),
                "won": 100 * float((net > 0).mean()), "early": 100 * float(np.nanmean(early)), "without_best_1pct": float(np.sort(d)[:-max(1, len(d) // 100)].mean()),
                "net_years": {int(u): round(float(net[y == u].mean()), 2) for u in np.unique(y)}, "n_years": {int(u): int((y == u).sum()) for u in np.unique(y)},
                "core": [int((c < c0).sum()), float(d[c < c0].mean())], "others": [int((c >= c0).sum()), float(d[c >= c0].mean())]}
    no = lambda v: int((v[4] == 0).sum())                          # noqa: E731
    return {"gain": E.gain(*a[:3], b[:3]), "strict": one(a), "now": one(b), "all_removed": 100 * (1 - len(a[0]) / len(b[0])), "false_removed": 100 * (1 - no(a) / no(b))}


def passes(r: dict, fair: list) -> bool:
    g = r["gain"]
    return g["p"] >= T.LEVEL and sum(v > 0 for v in g["years"].values()) >= 2 and sum(g["gain"] > v for v in fair) >= 4 and r["strict"]["p"] >= T.LEVEL and r["strict"]["net"] > 0


def refuse(taken: bool, controls: int):
    if taken:
        return "the look was already taken"
    return None if controls == len(W.WORLDS) else "the fair histories come first"


def controls() -> dict:
    f = W.folder() / "strict_fair.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def fair() -> None:
    T._coin = T26._coin
    done = controls()
    for w in W.WORLDS:
        if str(w) in done:
            continue
        T26._market()
        name = f"look2026_fair{w - 1001}"
        T.WINDOWS[name] = ("2027-01-01", T26.YEARS, w)
        T.build(name)
        W.build(w)
        done[str(w)] = result(*signals(w))["gain"]
        (W.folder() / "strict_fair.json").write_text(json.dumps(done), encoding="utf-8")
        print(w, done[str(w)], flush=True)
        for q in (T.folder() / f"{name}.npz", W.folder() / f"rows{w}.npz"):     # tables built above, 0.5 GB a history
            q.unlink()


def look() -> None:
    import provenance as PV
    f, c = T.RES / "STRICT_FLOOR.json", controls()
    why = refuse(f.exists(), len(c))
    if why:
        sys.exit(why)
    r, z = result(*signals(0)), [v["gain"] for v in c.values()]
    out = {"spec": "strict-floor-1228-spec.md", "verdict": "PASSED" if passes(r, z) else "NOT_PASSED", "above": sum(r["gain"]["gain"] > v for v in z), "fair": z, **r, "provenance": PV.block()}
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a, jobs = sys.argv[1:] if argv is None else argv, {"fair": fair, "look": look}
    if len(a) != 1 or a[0] not in jobs:
        print(__doc__)
        return 0
    PV.require_clean()
    jobs[a[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
