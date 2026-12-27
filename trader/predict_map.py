"""Where is anything predictable: 13 features x 5 horizons x 5 groups at once (predictability-map-1227-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -X utf8 predict_map.py map | parts
Reads the 15m archive; writes docs/audit/results/PREDICT_MAP.json and PREDICT_PARTS.json. Nothing after 2023.
"""
from __future__ import annotations

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

DAY, FIRST, END = 86_400_000, "2017-08-01", "2024-01-01"
START, YEARS, HORIZONS, WORLDS = "2018-01-01", (2019, 2020, 2021, 2022, 2023), (1, 3, 7, 14, 30), 100
NAMES = ("r1", "r3", "r7", "r14", "r30", "r60", "r120", "sd30", "turn30", "turn7_30", "high90", "low90", "age")
TURNOVER, GROUPS, MIN_COINS, COST, LEVEL = 1e6, 5, 20, .30, .80


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


# ------------------------------------------------------------------ parts of the table
def _windows(x, n, fn):
    out = np.full(x.shape, np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(np.lib.stride_tricks.sliding_window_view(x, n, axis=0), -1)
    return out


def features(p, q) -> np.ndarray:
    """p: open at 00 UTC, days x coins; q: turnover of the PREVIOUS day. Row d knows nothing after the open of day d."""
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lp = np.log(p)
        back = lambda k: np.r_[np.full((min(k, len(p)), p.shape[1]), np.nan), lp[k:] - lp[:-k]] if len(p) > k else np.full(p.shape, np.nan)      # noqa: E731
        q30 = _windows(q, 30, np.mean)
        out = [back(k) for k in (1, 3, 7, 14, 30, 60, 120)]
        out += [_windows(back(1), 30, np.std), q30, _windows(q, 7, np.mean) / q30, lp - _windows(lp, 90, np.max), lp - _windows(lp, 90, np.min)]
        live = np.isfinite(p)
        born = np.where(live.any(0), live.argmax(0), len(p))
        out.append(np.where(live, np.arange(len(p))[:, None] - born, np.nan))
    return np.array(out, float)


def forward(p, h: int) -> np.ndarray:
    """Return in % over h days; a coin that stops trading is sold at its last price."""
    f = np.isfinite(p)
    last = np.maximum.accumulate(np.where(f, np.arange(len(p))[:, None], -1), 0)
    out = np.full(p.shape, np.nan)
    if len(p) > h:
        end = last[h:]
        v = np.take_along_axis(p, np.maximum(end, 0), 0)
        out[:-h] = np.where(f[:-h], 100 * (v / p[:-h] - 1), np.nan)
    return out


def groups(x, y, ok) -> np.ndarray:
    """Days x groups: mean of y in the group minus the mean of the groups (equal groups of the day by x)."""
    k = ok & np.isfinite(x) & np.isfinite(y)
    n = k.sum(1)
    r = np.argsort(np.argsort(np.where(k, x, np.inf), 1, kind="stable"), 1)
    g = np.where(k, r * GROUPS // np.maximum(n, 1)[:, None], -1)
    out = np.full((len(x), GROUPS), np.nan)
    use = n >= MIN_COINS
    for j in range(GROUPS):
        m = g == j
        out[use, j] = (np.where(m, y, 0).sum(1) / np.maximum(m.sum(1), 1))[use]
    return out - out.mean(1, keepdims=True)


def cluster_t(d, month):
    """(mean, t with months as clusters)."""
    _, i = np.unique(month, return_inverse=True)
    n, k = len(d), i.max() + 1
    m = float(np.mean(d))
    s = np.bincount(i, d - m, k)
    se = np.sqrt((s ** 2).sum() * k / (k - 1)) / n
    return m, m / se if se > 1e-15 else np.inf * np.sign(m)


def table(p, q, month, first: int = 0, year=None) -> list:
    X, out = features(p, q), []
    ok = X[NAMES.index("turn30")] >= TURNOVER
    ok[:first] = False
    for h in HORIZONS:
        y = forward(p, h)
        for a, x in zip(NAMES, X):
            g = groups(x, y, ok)
            k = np.isfinite(g[:, 0])
            for j in range(GROUPS):
                m, t = cluster_t(g[k, j], month[k])
                c = {"feature": a, "days": h, "group": j + 1, "excess": m, "t": float(t)}
                if year is not None:
                    c["years"] = {v: round(float(g[k & (year == v), j].mean()), 2) for v in YEARS if (k & (year == v)).any()}
                    c["n_days"] = int(k.sum())
                out.append(c)
    return out


# ------------------------------------------------------------------ the archive
def columns(segs: list, world: int) -> tuple:
    """(open at 00 UTC, turnover of the previous day), a column for every unbroken stretch of trading."""
    import gpt_models as G
    days = np.arange(ms(FIRST) // DAY, ms(END) // DAY)
    p, q = np.full((len(days), len(segs)), np.nan), np.full((len(days), len(segs)), np.nan)
    for i, g in enumerate(segs):
        b = G.shuffle(g, world)
        d = (b["t"] // DAY - days[0]).astype(int)
        k = (b["t"] % DAY == 0) & (d >= 0) & (d < len(days))
        p[d[k], i] = b["o"][k]
        s = (d >= 0) & (d + 1 < len(days))
        v, u = np.bincount(d[s] + 1, b["q"][s], len(days)), np.unique(d[s] + 1)
        q[u, i] = v[u]
    return p, q


def _world(w: int) -> list:
    """The whole table of one history, in its own process."""
    import gpt_models as G
    z = [columns(v, w) for v in G._bars().values()]
    days = np.arange(ms(FIRST) // DAY, ms(END) // DAY) * DAY
    month = P.months(days)
    return table(np.column_stack([a for a, _ in z]), np.column_stack([b for _, b in z]), month, int((ms(START) - ms(FIRST)) // DAY), None if w else month // 12 + 1970)


def places(cells: list, maxima) -> list:
    """Cells that pass every condition of section 2; `rank` = share of fair histories whose largest t is below."""
    for c in cells:
        c["rank"] = float(np.mean(c["t"] > np.asarray(maxima)))
    same = lambda c: sum(np.sign(v) == np.sign(c["excess"]) for v in c["years"].values())      # noqa: E731
    return [c for c in cells if c["rank"] >= LEVEL and same(c) >= 4 and c["excess"] > COST]


def study() -> dict:
    import gpt_models as G
    bars, hi, lo = G._bars(), [], []
    with Pool(6) as p:
        for i, c in enumerate(p.imap(_world, range(1001, 1001 + WORLDS))):
            t = [x["t"] for x in c]
            hi.append(max(t))
            lo.append(-min(t))
            if i % 10 == 9:
                print(i + 1, "histories, mean largest t", round(float(np.mean(hi)), 2), flush=True)
        real = p.apply(_world, (0,))
    found = places(real, hi)
    o = sorted(real, key=lambda c: -c["t"])
    avoid = [{**c, "rank_low": float(np.mean(-c["t"] > np.asarray(lo)))} for c in o[::-1][:12]]
    return {"coins": len(bars), "cells": len(real), "fair_max_t_50_80_95": [float(v) for v in np.percentile(hi, [50, 80, 95])], "fair_min_t_50_80_95": [-float(v) for v in np.percentile(lo, [50, 80, 95])],
            "places": found, "highest": o[:15], "lowest": avoid, "all": real}


def parts() -> dict:
    import experiment_p6_newdata as E
    import wide_hold as W
    R = {}
    with Pool(5) as p:
        for name, a in (("real_market_random_own", 2001), ("random_market_real_own", 3001)):
            R[name] = [{k: r[k] for k in ("net", "money", "money_minus_B")} for r in (W.world(w, p) for w in range(a, a + 10))]
            print(name, R[name], flush=True)
    f = json.loads((E.RES / "FAIR_GAME_WIDE.json").read_text(encoding="utf-8"))
    top = max(f["money"]["fair"])
    return {"real": f["money"]["real"], "both_random_max": top, "above_it": {k: sum(r["money"] > top for r in v) for k, v in R.items()}, "histories": R}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    jobs = {"map": study, "parts": parts}
    if len(a) != 1 or a[0] not in jobs:
        print(__doc__)
        return 0
    PV.require_clean()
    r = jobs[a[0]]()
    (E.RES / f"PREDICT_{a[0].upper()}.json").write_text(json.dumps({"spec": "predictability-map-1227-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k not in ("all", "histories")}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
