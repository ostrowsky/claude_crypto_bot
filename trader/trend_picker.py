"""One model ranks all coins; the best 0-2 a day become multi-day trend signals (trend-picker-1225-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 trend_picker.py build choose|look|null1..null7   prepare the table
                                              trend_picker.py choose | null | look | nullK     judge (K = 3..7: one shuffled history of the look window)
Reads the 15m archive and files/watchlist.json; writes trader/runtime/trend_picker/ and docs/audit/results/TREND_PICKER_*.json.
"""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

DAY, BPD, MAX_GAP = 86_400_000, P.BPD, 12
OWN = ("pos", "age", "dd20", "dd60", "r1", "r3", "r7", "r14", "r30", "sd", "atr", "v1", "v3", "d7", "d25", "d99", "squeeze", "up")
MARKET = ("breadth", "med1", "med7", "rel1", "rel7", "btc1", "btc7", "btc30")
ARMS = ("START", "MONEY")
PER_DAY, CAP, FLOOR_DAYS, PURGE, CLIP, LEVEL = 1.5, 2, 90, 120, 30., .80
START = "2017-11-01"
WINDOWS = {"choose": ("2024-01-01", (2020, 2021, 2022, 2023), 0), "look": ("2026-01-01", (2024, 2025), 0),
           "null1": ("2024-01-01", (2020, 2021, 2022, 2023), 1), "null2": ("2024-01-01", (2020, 2021, 2022, 2023), 2),
           **{f"null{i}": ("2026-01-01", (2024, 2025), i) for i in range(3, 8)}}
RES = HERE.parent / "docs/audit/results"


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


# ------------------------------------------------------------------ one coin
def mend(b: dict) -> list:
    """Contiguous series; gaps of up to MAX_GAP bars become flat bars, longer ones cut."""
    out = []
    cuts = np.flatnonzero(np.diff(b["t"]) > (MAX_GAP + 1) * P.BAR_MS) + 1
    for k in np.split(np.arange(len(b["t"])), cuts):
        if not len(k):
            continue
        g = {x: v[k] for x, v in b.items()}
        t = np.arange(g["t"][0], g["t"][-1] + P.BAR_MS, P.BAR_MS, dtype=np.int64)
        i = np.searchsorted(g["t"], t, side="right") - 1
        miss = g["t"][i] != t
        out.append({"t": t, "q": np.where(miss, 0., g["q"][i]), **{x: np.where(miss, g["c"][i], g[x][i]) for x in "ohlc"}})
    return out


def _roll(x, n, fn) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(win(x, n), axis=1)
    return out


def features(s: dict) -> np.ndarray:
    c, lg, sd, n = s["c"], np.log(s["c"]), s["sd"], len(s["c"])
    low, i = np.asarray(s["low"]), np.arange(n)
    ok = low >= 0
    d = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        d["pos"] = np.where(ok, lg - lg[np.maximum(low, 0)], np.nan) / sd
        d["age"] = np.where(ok, np.log1p(i - low), np.nan)
        for k in (20, 60):
            d[f"dd{k}"] = (_roll(lg, k * BPD, np.max) - lg) / sd
        for k in (1, 3, 7, 14, 30):
            r = np.full(n, np.nan)
            r[k * BPD:] = lg[k * BPD:] - lg[:-k * BPD]
            d[f"r{k}"] = r / sd
        d["sd"], d["atr"] = sd, s["atr"] / c / sd
        v20 = _roll(s["q"], 20 * BPD, np.mean)
        for k in (1, 3):
            d[f"v{k}"] = np.log((_roll(s["q"], k * BPD, np.mean) + 1e-9) / (v20 + 1e-9))
        for k in (7, 25, 99):
            d[f"d{k}"] = np.log(c / _roll(c, k * BPD, np.mean)) / sd
        d["squeeze"] = (_roll(lg, 5 * BPD, np.max) - _roll(lg, 5 * BPD, np.min)) / (_roll(lg, 20 * BPD, np.max) - _roll(lg, 20 * BPD, np.min) + 1e-9)
        d["up"] = _roll(np.r_[0., (c[1:] > c[:-1]).astype(float)], 12, np.mean)
    x = np.column_stack([d[k] for k in OWN]).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return x


def outcomes(s: dict):
    """For a decision at the close of bar j and a fill at the open of j + 1: early, full, net %, exit bar."""
    import p6_depth as D
    n, lab = len(s["c"]), P.labels(s)
    early, full, net = (np.full(n, np.nan, np.float32) for _ in range(3))
    end = np.full(n, -1, np.int32)
    for j in np.flatnonzero(np.isfinite(s["sd"][:-1]) & (np.asarray(s["low"])[:-1] >= 0)):
        e = int(j) + 1
        r = D.exit_b(s, e)
        v = r["net"] if r["x"] > 0 else r["last"]
        net[j], end[j] = 100 * v, r["x"] if r["x"] > 0 else n - 1
        g = P.grade(s, lab, e, {"x": r["x"], "net": v})
        if g["known"]:
            early[j], full[j] = g["early"], g["full"]
    return early, full, net, end


def _coin(a):
    import experiment_p6_newdata as E
    import gpt_models as G
    sym, end, world = a
    b = E.own_bars(sym)
    if not len(b["t"]):
        return []
    k = (b["t"] >= ms(START)) & (b["t"] < ms(end))
    out = []
    for g in mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        if len(g["t"]) < 100 * BPD:
            continue
        s = P.prepare(G.shuffle(g, world))
        i0 = int((g["t"][0] - ms(START)) // P.BAR_MS)
        early, full, net, x = outcomes(s)
        R = [(i0 + r["t0"], i0 + r["third"], i0 + r["t1"]) for r in P.rises(s)]
        out.append((i0, features(s), early, full, net, np.where(x >= 0, x + i0, -1), R))
    return out


# ------------------------------------------------------------------ the table
def market(X: np.ndarray, btc: int) -> np.ndarray:
    import warnings
    col = {k: X[:, :, i] for i, k in enumerate(OWN)}
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore")
        have = np.isfinite(col["d25"])
        one = {"breadth": (have & (col["d25"] > 0)).sum(1) / np.maximum(have.sum(1), 1),
               "med1": np.nanmedian(col["r1"], 1), "med7": np.nanmedian(col["r7"], 1),
               "btc1": col["r1"][:, btc], "btc7": col["r7"][:, btc], "btc30": col["r30"][:, btc]}
    wide = {k: np.broadcast_to(v[:, None], X.shape[:2]) for k, v in one.items()}
    wide["rel1"], wide["rel7"] = col["r1"] - wide["med1"], col["r7"] - wide["med7"]
    return np.concatenate([X, np.stack([wide[k] for k in MARKET], 2).astype(np.float32)], 2)


def folder() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "trend_picker"
    d.mkdir(exist_ok=True)
    return d


def build(w: str) -> None:
    end, _, world = WINDOWS[w]
    W = json.loads((HERE.parent / "files/watchlist.json").read_text(encoding="utf-8"))
    n = (ms(end) - ms(START)) // P.BAR_MS
    X = np.full((n, len(W), len(OWN)), np.nan, np.float32)
    early, full, net = (np.full((n, len(W)), np.nan, np.float32) for _ in range(3))
    stop, R = np.full((n, len(W)), -1, np.int32), []
    with Pool(4) as p:
        for c, parts in enumerate(p.imap(_coin, [(s, end, world) for s in W], 2)):
            for i0, x, e, f, v, z, r in parts:
                k = slice(i0, i0 + len(x))
                X[k, c], early[k, c], full[k, c], net[k, c], stop[k, c] = x, e, f, v, z
                R += [(c, *q) for q in r]
    np.savez(folder() / f"{w}.npz", X=X, early=early, full=full, net=net, stop=stop, rises=np.array(R), coins=np.array(W))
    print(w, X.shape, "rows with an outcome", int(np.isfinite(net).sum()), "uptrends", len(R))


# ------------------------------------------------------------------ model and choice of signals
def train_mask(t: np.ndarray, year: int) -> np.ndarray:
    return t < ms(f"{year}-01-01") - PURGE * DAY


def floors(S: np.ndarray) -> np.ndarray:
    """Per day: the score that 1.5 coin-days a day reached over the previous 90 days."""
    d = len(S) // BPD
    best = np.where(np.isfinite(S), S, -np.inf)[:d * BPD].reshape(d, BPD, -1).max(1)
    k, out = int(PER_DAY * FLOOR_DAYS) - 1, np.full(d, np.nan)
    for i in range(FLOOR_DAYS, d):
        v = np.sort(best[i - FLOOR_DAYS:i].ravel())[::-1]
        if len(v) > k and np.isfinite(v[k]):
            out[i] = v[k]
    return out


def pick(S: np.ndarray, floor: np.ndarray, stop: np.ndarray) -> list:
    """(bar, coin) of the signals; stop = bar at whose open the trade opened after bar j is sold."""
    free, used, out = np.zeros(S.shape[1], int), {}, []
    for j in range(len(S)):
        f = floor[j // BPD]
        if not np.isfinite(f):
            continue
        for c in np.argsort(-np.where(np.isfinite(S[j]), S[j], -np.inf), kind="stable"):
            if not S[j, c] >= f or used.get(j // BPD, 0) >= CAP:
                break
            if j >= free[c]:
                out.append((j, int(c)))
                free[c] = int(stop[j, c])
                used[j // BPD] = used.get(j // BPD, 0) + 1
    return out


def scores(D: dict, arm: str, years) -> list:
    """[(year, first bar scored, scores)]: one model a year, 90 days before the year scored too, for the floor."""
    from catboost import CatBoostClassifier, CatBoostRegressor
    n = len(D["net"])
    t = ms(START) + np.arange(n, dtype=np.int64) * P.BAR_MS
    if arm == "START":
        Y = D["early"]
    else:
        v = np.clip(D["net"], -CLIP, CLIP)
        have = np.isfinite(v)
        Y = v - (np.where(have, v, 0).sum(1) / np.maximum(have.sum(1), 1))[:, None]
    out = []
    for y in years:
        k = np.isfinite(Y) & (train_mask(t, y) & (np.arange(n) % 3 == 0))[:, None]
        m = (CatBoostClassifier if arm == "START" else CatBoostRegressor)(iterations=300, depth=4, learning_rate=.05, random_seed=42,
                                                                       verbose=0, allow_writing_files=False, thread_count=4)
        m.fit(D["X"][k], Y[k].astype(int) if arm == "START" else Y[k])
        a, b = (int((ms(q) - ms(START)) // P.BAR_MS) for q in (f"{y}-01-01", f"{y + 1}-01-01"))
        a -= FLOOR_DAYS * BPD
        g = np.isfinite(D["net"][a:b])
        S = np.full(g.shape, np.nan)
        S[g] = m.predict_proba(D["X"][a:b][g])[:, 1] if arm == "START" else m.predict(D["X"][a:b][g])
        out.append((y, a, S, sorted(zip(m.feature_importances_.round(1).tolist(), OWN + MARKET), reverse=True)[:6]))
    return out


# ------------------------------------------------------------------ judgement
def against(V: np.ndarray, picks: list) -> np.ndarray:
    """Outcome of each signal minus the mean of all coins at the same bar."""
    import warnings
    j, c = np.array(picks).T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return V[j, c] - np.nanmean(V[j], 1)


def draws(d: np.ndarray, month: np.ndarray, boot: int = 20_000) -> np.ndarray:
    k = np.isfinite(d)
    u, i = np.unique(month[k], return_inverse=True)
    s, n = np.bincount(i, d[k]), np.bincount(i).astype(float)
    w = np.random.default_rng(1225).integers(0, len(u), (boot, len(u)))
    return s[w].sum(1) / n[w].sum(1)


def prob(d, month) -> float:
    return float((draws(np.asarray(d, float), np.asarray(month)) > 0).mean())


def passes(r: dict) -> bool:
    return r["p_early"] >= LEVEL and r["p_money"] >= LEVEL and r["net"] > 0


def choose(table: dict):
    ok = {k: v["money"] for k, v in table.items() if passes(v)}
    return max(ok, key=ok.get) if ok else None


def blocked(choice, exists: bool):
    if exists:
        return "the look was already taken"
    if choice is None:
        return "no saved choice"
    return None if choice["winner"] else "STOP: no arm qualified, 2024-25 stays closed"


def judge(D: dict, arm: str, years) -> dict:
    picks, top = [], {}
    for y, a, S, imp in scores(D, arm, years):
        k = slice(a, a + len(S))
        stop = np.where(D["stop"][k] >= 0, D["stop"][k] - a, -1)
        picks += [(j + a, c) for j, c in pick(S, floors(S), stop)]
        top[y] = [q[1] for q in imp]
    j, c = np.array(picks).T
    t = (ms(START) + j.astype(np.int64) * P.BAR_MS).astype("datetime64[ms]")
    month, year = t.astype("datetime64[M]").astype(int), t.astype("datetime64[Y]").astype(int) + 1970
    days = sum((ms(f"{y + 1}-01-01") - ms(f"{y}-01-01")) // DAY for y in years)
    net, early, full = (D[k][j, c] for k in ("net", "early", "full"))
    de, dm = against(D["early"], picks) * 100, against(D["net"], picks)
    lo, hi = (int((ms(f"{y}-01-01") - ms(START)) // P.BAR_MS) for y in (min(years), max(years) + 1))
    R = [r for r in D["rises"] if lo <= r[1] < hi]
    mine = {}
    for a, b in picks:
        mine.setdefault(b, []).append(a + 1)
    q = lambda x: [round(float(v), 2) for v in np.percentile(draws(x, month), [10, 90])]      # noqa: E731
    return {"n": len(picks), "per_day": len(picks) / days, "days_without": 1 - len(np.unique(t.astype("datetime64[D]"))) / days,
            "early": 100 * float(np.nanmean(early)), "early_minus": float(np.nanmean(de)), "early_80": q(de), "p_early": prob(de, month),
            "net": float(net.mean()), "median": float(np.median(net)), "won": float((net > 0).mean()), "money": float(np.nanmean(dm)), "money_80": q(dm),
            "p_money": prob(dm, month), "full": 100 * float(np.nanmean(full)), "full_minus": 100 * float(np.nanmean(against(D["full"], picks))),
            "days_held": float((D["stop"][j, c] - j - 1).mean() / BPD), "uptrends": len(R),
            "uptrends_signalled_early": float(np.mean([any(r[1] < e <= r[2] for e in mine.get(r[0], ())) for r in R])),
            "by_year": {int(y): {"n": int((year == y).sum()), "net": round(float(net[year == y].mean()), 2), "money": round(float(np.nanmean(dm[year == y])), 2),
                                 "early": round(100 * float(np.nanmean(early[year == y])), 1), "early_minus": round(float(np.nanmean(de[year == y])), 1)}
                        for y in np.unique(year)}, "top_features": top}


def load(w: str) -> dict:
    with np.load(folder() / f"{w}.npz") as z:
        D = {k: z[k] for k in z.files}
    D["X"] = market(D["X"], D["coins"].tolist().index("BTCUSDT"))
    return D


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 2 and a[0] == "build" and a[1] in WINDOWS:
        build(a[1])
        return 0
    if a[0:1] and a[0] in WINDOWS and a[0] >= "null3":
        PV.require_clean()
        r = judge(load(a[0]), "START", WINDOWS[a[0]][1])
        (RES / f"TREND_PICKER_{a[0].upper()}.json").write_text(json.dumps({"spec": "trend-picker-1225-spec.md", "result": r, "provenance": PV.block()}, indent=1), encoding="utf-8")
        print(a[0], {k: r[k] for k in ("n", "early_minus", "money", "money_80", "p_money", "net")})
        return 0
    if a[:1] not in (["choose"], ["null"], ["look"]):
        print(__doc__)
        return 0
    f = {k: RES / f"TREND_PICKER_{k.upper()}.json" for k in ("choose", "null", "look")}
    PV.require_clean()
    if a[0] == "look":
        choice = json.loads(f["choose"].read_text(encoding="utf-8")) if f["choose"].exists() else None
        why = blocked(choice, f["look"].exists())
        if why:
            sys.exit(why)
        r = judge(load("look"), choice["winner"], WINDOWS["look"][1])
        out = {"winner": choice["winner"], "result": r, "verdict": "TRIAL" if passes(r) else "NOT_PASSED"}
    elif a[0] == "null":
        out = {w: {arm: judge(load(w), arm, WINDOWS[w][1]) for arm in ARMS} for w in ("null1", "null2")}
    else:
        D = load("choose")
        table = {arm: judge(D, arm, WINDOWS["choose"][1]) for arm in ARMS}
        out = {"winner": choose(table), "table": table}
    f[a[0]].write_text(json.dumps({"spec": "trend-picker-1225-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
