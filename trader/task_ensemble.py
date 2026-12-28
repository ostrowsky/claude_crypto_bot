"""Seven tasks of the trend signal, the best candidate for each, and the assembled cascade (task-ensemble-1228-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 task_ensemble.py build                 rows and model scores of the real history
                                              task_ensemble.py fair                  gains on five fair histories, kept in memory
                                              task_ensemble.py judge                 all tasks, fair histories, leave one year out
Writes trader/runtime/task_ensemble/ and docs/audit/results/TASK_ENSEMBLE.json. Nothing after 2023 is read.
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

import trend_picker as T          # noqa: E402
import trend_wide as W            # noqa: E402

P, BPD = T.P, T.BPD
END, YEARS, WORLDS, LEVEL = "2024-01-01", (2020, 2021, 2022, 2023), (1001, 1002, 1003, 1004, 1005), .80
TURN, SEEDS, MAX_BARS, REACH, FLOORS = 1e6, (42, 1, 2, 3, 4), 540, 180, (1.5, .75, 6.)
N = (T.ms(END) - T.ms(T.START)) // P.BAR_MS
SOURCES = ("P6", "A", "D", "H20")
NOW = {"detect": "START", "filter": None, "moment": None, "exit": "B", "again": None, "book": "S20"}


def at(d: str) -> int:
    return int((T.ms(d) - T.ms(T.START)) // P.BAR_MS)


def folder() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "task_ensemble"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ rows of one history
def _coin(a):
    import alert_cascade as A
    import experiment_p6_newdata as E
    import gpt_models as G
    import p6_depth as D
    sym, world, core = a
    b, out = E.own_bars(sym), []
    if not len(b["t"]):
        return out
    k = (b["t"] >= T.ms(T.START)) & (b["t"] < T.ms(END))
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        n = len(g["t"])
        if n < 100 * BPD:
            continue
        s = P.prepare(G.shuffle(g, world))
        turn = T._roll(g["q"], 20 * BPD, np.mean) * BPD
        ok = np.isfinite(s["sd"]) & (np.asarray(s["low"]) >= 0) & (core | (np.nan_to_num(turn) >= TURN))
        ok[-1] = False
        j = np.flatnonzero(ok)
        lab, x = P.labels(s), T.features(s)
        early, net, stop, trail = np.full(len(j), np.nan, np.float32), np.zeros(len(j), np.float32), np.zeros(len(j), np.int32), np.zeros(len(j), bool)
        for i, q in enumerate(j.tolist()):
            r = D.exit_b(s, q + 1)
            v = r["net"] if r["x"] > 0 else r["last"]
            net[i], stop[i], trail[i] = 100 * v, r["x"] if r["x"] > 0 else n - 1, r["why"] == "trail"
            y = P.grade(s, lab, q + 1, {"x": r["x"], "net": v})
            if y["known"]:
                early[i] = y["early"]
        src, d = np.zeros(n, np.int8), A.detect(s)
        for m, q in enumerate(SOURCES[:3]):
            e = np.array(d[q], int)
            src[e[(e > 0) & (e < n)] - 1] |= 1 << m
        with np.errstate(invalid="ignore"):
            new = s["c"] > P._prior(s["c"], 20 * BPD, np.max)
        src[new & ~np.r_[False, new[:-1]]] |= 8
        i0 = int((g["t"][0] - T.ms(T.START)) // P.BAR_MS)
        out.append({"i0": i0, "n": n, "o": s["o"], "c": s["c"], "atr": s["atr"], "sd": s["sd"], "x": x if core else x[j], "j": j + i0, "early": early, "net": net,
                    "stop": stop + i0, "trail": trail, "src": src[j], "rises": [(i0 + r["t0"], i0 + r["third"], i0 + r["t1"]) for r in P.rises(s)]})
    return out


def rows(world: int) -> dict:
    import experiment_p6_newdata as E
    core = json.loads((HERE.parent / "files/watchlist.json").read_text(encoding="utf-8"))
    names = core + sorted(set(E.own_pairs()) - set(core))
    D = {k: np.full((N, len(names)), np.nan, np.float32) for k in ("o", "c", "atr", "sd")}
    D["last"] = np.zeros((N, len(names)), np.int32)
    XC = np.full((N, len(core), len(T.OWN)), np.nan, np.float32)
    R, X, up = {k: [] for k in ("bar", "coin", "early", "net", "stop", "trail", "src")}, [], []
    with Pool(4) as p:
        for c, parts in enumerate(p.imap(_coin, [(s, world, s in core) for s in names], 2)):
            for q in parts:
                k = slice(q["i0"], q["i0"] + q["n"])
                for z in ("o", "c", "atr", "sd"):
                    D[z][k, c] = q[z]
                D["last"][k, c] = q["i0"] + q["n"]
                if c < len(core):
                    XC[k, c] = q["x"]
                X.append(q["x"][q["j"] - q["i0"]] if c < len(core) else q["x"])
                for z, v in {**{z: q[z] for z in ("early", "net", "stop", "trail", "src")}, "bar": q["j"], "coin": np.full(len(q["j"]), c)}.items():
                    R[z].append(v)
                up += [(c, *r) for r in q["rises"]]
    R = {k: np.concatenate(v) for k, v in R.items()}
    M = T.market(XC, core.index("BTCUSDT"))
    R["X"] = W.with_market(np.concatenate(X), R["bar"], W.market_lines(M))
    return {**D, **R, "up": np.array(up), "names": np.array(names), "core": len(core)}


# ------------------------------------------------------------------ scores
def floors(S, per_day: float) -> np.ndarray:
    old, T.PER_DAY = T.PER_DAY, per_day
    try:
        return np.repeat(T.floors(S), BPD)
    finally:
        T.PER_DAY = old


def ranks(S) -> np.ndarray:
    """Place of every coin inside its bar, 0..1."""
    o = np.where(np.isfinite(S), S, np.inf).argsort(1, kind="stable").argsort(1, kind="stable")
    n = np.isfinite(S).sum(1, keepdims=True)
    return np.where(np.isfinite(S), o / np.maximum(n - 1, 1), np.nan)


def model(money: bool, X, y, seed: int = 42):
    from catboost import CatBoostClassifier, CatBoostRegressor
    m = (CatBoostRegressor if money else CatBoostClassifier)(iterations=300, depth=4, learning_rate=.05, random_seed=seed, verbose=0, allow_writing_files=False,
                                                          thread_count=6)
    return m.fit(X, y if money else y.astype(int))


def scores(D: dict) -> dict:
    """Dense in-year scores and the floor of every bar; every number at bar j is known at its close."""
    bar, coin, X, nc, C = D["bar"], D["coin"], D["X"], D["core"], len(D["names"])
    own = coin < nc
    y_money = np.full(len(bar), np.nan)
    y_money[own] = W.minus_bar(bar[own], D["net"][own], N)
    y_meta = W.minus_bar(bar, D["net"], N)
    names = ("START", "BAG", "MONEY", "BOTH", "META", "AGREE")
    S = {k: np.full((N, C), np.nan, np.float32) for k in names}
    F = {(k, f): np.full(N, np.nan) for k in names[:4] for f in FLOORS}
    for y in YEARS:
        a, lo, hi = at(f"{y}-01-01") - T.FLOOR_DAYS * BPD, at(f"{y}-01-01"), at(f"{y + 1}-01-01")
        k = own & W.train_rows(bar, y)
        r = np.flatnonzero((bar >= a) & (bar < hi))
        dense = lambda v: _fill(np.full((hi - a, C), np.nan), bar[r] - a, coin[r], v)      # noqa: E731
        e = k & np.isfinite(D["early"])
        five = [model(False, X[e], D["early"][e], s).predict_proba(X[r])[:, 1] for s in SEEDS]
        V = {"START": dense(five[0]), "BAG": dense(np.mean(five, 0)), "MONEY": dense(model(True, X[k], y_money[k]).predict(X[r]))}
        V["BOTH"] = (ranks(V["BAG"]) + ranks(V["MONEY"])) / 2
        votes = np.zeros((hi - a, C))
        for v in five:
            z = dense(v)
            votes += z >= floors(z[:, :nc], 1.5)[:, None]
        for q, v in V.items():
            S[q][lo:hi] = v[lo - a:]
            for f in FLOORS:
                F[q, f][lo:hi] = floors(v[:, :nc], f)[lo - a:]
        S["AGREE"][lo:hi] = votes[lo - a:]
        # the second model: rows above a loose floor in the earlier years, never those of this year
        now = np.flatnonzero((bar >= lo) & (bar < hi))
        old = np.flatnonzero((bar >= at("2020-01-01")) & (bar < lo - T.PURGE * BPD))
        old = old[S["START"][bar[old], coin[old]] >= F["START", 6.][bar[old]]]
        x2 = lambda i: np.column_stack([X[i], S["START"][bar[i], coin[i]]])               # noqa: E731
        v = model(True, x2(old), y_meta[old]).predict(x2(now)) if len(old) > 1000 else np.ones(len(now))
        S["META"][bar[now], coin[now]] = v
        print("  scored", y, "rows", int(k.sum()), "second model", len(old), flush=True)
    return {"S": S, "F": F}


def _fill(A, i, j, v):
    A[i, j] = v
    return A


def make(world: int) -> dict:
    D = rows(world)
    Z = scores(D)
    del D["X"]
    print("world", world, "coins", len(D["names"]), "rows", len(D["bar"]), flush=True)
    return {**D, **{f"S_{k}": v for k, v in Z["S"].items()}, **{f"F_{k}_{f}": v for (k, f), v in Z["F"].items()}}


def build() -> None:
    np.savez(folder() / "w0.npz", **make(0))


def fair() -> None:
    """The disk has no room for five more tables: each history is built, judged and dropped."""
    for w in WORLDS:
        f = folder() / f"fair{w}.json"
        if f.exists():
            continue
        K = candidates(unpack(make(w)))
        f.write_text(json.dumps({t: {n: g()["gain"] for n, g in c.items()} for t, c in K["tasks"].items()}), encoding="utf-8")
        print("fair", w, flush=True)


def load() -> dict:
    with np.load(folder() / "w0.npz") as z:
        return unpack({k: z[k] for k in z.files})


def unpack(D: dict) -> dict:
    D["core"] = int(D["core"])
    shape = D["o"].shape
    for k, e in (("net", np.nan), ("early", np.nan), ("stop", -1), ("trail", False), ("src", 0)):
        D[k] = _fill(np.full(shape, e, D[k].dtype), D["bar"], D["coin"], D[k])
    D["ok"] = np.isfinite(D["net"])
    o, live = D["o"].astype(float), np.isfinite(D["o"])
    f = np.maximum.accumulate(np.where(live, np.arange(N)[:, None], -1), 0)
    D["px"], D["live"] = np.where(f >= 0, np.take_along_axis(o, np.maximum(f, 0), 0), np.nan), live
    r = np.where(live[1:] & live[:-1], np.clip(D["px"][1:] / np.where(live[:-1], D["px"][:-1], 1.) - 1, -.9, 3), np.nan)
    D["mlog"] = np.r_[0., np.log1p(np.nan_to_num(np.nansum(r, 1) / np.maximum(np.isfinite(r).sum(1), 1)))]
    n = np.maximum(D["ok"].sum(1), 1)
    D["money"] = D["net"] - (np.nansum(D["net"], 1) / n)[:, None]
    m = (T.ms(T.START) + np.arange(N, dtype=np.int64) * P.BAR_MS).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    D["month"], D["year"] = m, m // 12 + 1970
    return D


# ------------------------------------------------------------------ tasks 1-3: who and when
def take(m, stop) -> list:
    """(bar, coin) of the purchases; a held coin is not bought again."""
    free, out = np.zeros(m.shape[1], int), []
    for j, c in zip(*np.nonzero(m)):
        if j >= free[c]:
            out.append((int(j), int(c)))
            free[c] = stop[j, c]
    return out


def h48(c) -> np.ndarray:
    """First close above the twelve closes before it."""
    c = np.asarray(c, float)
    up = np.zeros(c.shape, bool)
    with np.errstate(invalid="ignore"):
        up[12:] = c[12:] > np.lib.stride_tricks.sliding_window_view(c, 12, axis=0)[:-1].max(-1)
    return up & ~np.r_[np.zeros((1, c.shape[1]), bool), up[:-1]]


def mask(D: dict, name: str, per_day: float = 1.5) -> np.ndarray:
    span = (np.arange(N) >= at(f"{YEARS[0]}-01-01"))[:, None] & D["ok"]
    if name in ("H48", "UNION"):
        return span & (h48(D["c"]) | ((D["src"] > 0) & (name == "UNION")))
    if name in SOURCES:
        return span & ((D["src"] >> SOURCES.index(name)) & 1).astype(bool)
    with np.errstate(invalid="ignore"):
        return span & (D[f"S_{name}"] >= D[f"F_{name}_{per_day}"][:, None])


def last_win(sig: list, net, stop, back: int = 90 * BPD) -> np.ndarray:
    old, out = {}, []
    for i, (j, c) in enumerate(sig):
        z = [q for q in old.get(c, []) if stop[q] <= j and stop[q] > j - back]
        out.append(not z or net[max(z, key=lambda q: stop[q])] >= 0)
        old.setdefault(c, []).append(i)
    return np.array(out)


def own20(bar, net, stop, n: int = 20) -> np.ndarray:
    out = np.ones(len(bar), bool)
    for i, j in enumerate(bar):
        k = np.flatnonzero((stop[:i] <= j) & (bar[:i] < j))
        if len(k) >= n:
            out[i] = net[k[np.argsort(stop[k], kind="stable")[-n:]]].mean() > 0
    return out


def mass(bar, n: int = 3, back: int = BPD) -> np.ndarray:
    bar = np.asarray(bar)
    return np.searchsorted(bar, bar, side="right") - np.searchsorted(bar, bar - back, side="right") >= n


def filtered(D: dict, det: str, name) -> list:
    m = mask(D, det)
    with np.errstate(invalid="ignore"):
        if name == "STRICT":
            m = mask(D, det, .75)
        elif name == "AGREE":
            m = m & (D["S_AGREE"] >= 4)
        elif name == "MPOS":
            m = m & (D["S_MONEY"] > 0)
        elif name == "META":
            m = m & (D["S_META"] > 0)
        elif name == "LOWVOL":
            m = m & (ranks(np.where(D["ok"], D["sd"], np.nan)) <= .2)
        elif name == "WEEKUP":
            m[7 * BPD:] &= D["c"][7 * BPD:] > D["c"][:-7 * BPD]
        elif name == "NOTHOT":
            r = np.full(m.shape, np.nan)
            r[BPD:] = D["c"][BPD:] / D["c"][:-BPD]
            m = m & ~(ranks(np.where(D["ok"], r, np.nan)) >= .8)
        elif name == "TOP3":
            s = np.where(m, D["S_START"], -np.inf)
            m = m & (s >= np.sort(s, 1)[:, -3][:, None])
    sig = take(m, D["stop"])
    if name == "LASTWIN":
        j, c = np.array(sig).T
        k = last_win(sig, D["net"][j, c], D["stop"][j, c])
        sig = [q for q, z in zip(sig, k) if z]
    return sig


def moments(D: dict, sig: list, name: str) -> np.ndarray:
    j, c = np.array(sig).T
    if name == "BTC200":
        b = D["c"][:, D["names"].tolist().index("BTCUSDT")].astype(float)
        with np.errstate(invalid="ignore"):
            return (b > T._roll(b, 200 * BPD, np.mean))[j]
    return own20(j, D["net"][j, c], D["stop"][j, c]) if name == "OWN20" else mass(j)


# ------------------------------------------------------------------ tasks 4-5: sale and return
def _sold(q, line, e: int, last: int) -> int:
    hit = np.flatnonzero(q < line)
    return e + int(hit[0]) + 1 if len(hit) else last


def _way(s: dict, e: int):
    last = min(e + MAX_BARS, len(s["c"]) - 1)
    q = np.asarray(s["c"][e:last], float)
    return last, q, np.maximum(np.maximum.accumulate(q), float(s["o"][e])) if len(q) else q


def trail(s: dict, e: int, k: float) -> int:
    last, q, pk = _way(s, e)
    return _sold(q, pk - k * s["atr"][e:last], e, last)


def tight(s: dict, e: int) -> int:
    last, q, pk = _way(s, e)
    k = np.where(pk >= float(s["o"][e]) * np.exp(8 * float(s["sd"][e - 1])), 4., 8.)
    return _sold(q, pk - k * s["atr"][e:last], e, last)


def cut3(s: dict, e: int, x: int, bars: int = 3 * BPD) -> int:
    j = e + bars - 1
    return e + bars if e + bars < x and s["c"][j] < s["o"][e] else x


def early12(s: dict, e: int, x: int) -> int:
    return e + 3 if e + 3 < x and s["c"][e + 2] < s["o"][e] - s["atr"][e - 1] else x


def msell(score, e: int, x: int, need: int = 6) -> int:
    run = 0
    for j in range(e, x - 1):
        run = run + 1 if score[j] < 0 else 0
        if run == need:
            return j + 1
    return x


def again(s: dict, e: int, x: int):
    """Bar of the repeated purchase after a sale at the open of x, or None."""
    pk = max(float(s["o"][e]), float(np.max(s["c"][e:x])))
    k = np.flatnonzero(s["c"][x:min(x + REACH, len(s["c"]) - 1)] > pk)
    return x + int(k[0]) + 1 if len(k) else None


EXITS = ("W6", "W8", "HALF", "TIGHT", "T14", "CUT3", "MSELL", "EARLY12")


def view(D: dict, e: int, c: int) -> dict:
    n = int(D["last"][e - 1, c])
    return {k: D[k][:n, c] for k in ("o", "c", "atr", "sd")}


def sale(D: dict, j: int, c: int, name: str) -> list:
    """Bars at whose open the trade bought at j + 1 is sold (two halves for HALF)."""
    e, x = j + 1, int(D["stop"][j, c])
    if name == "B":
        return [x]
    s = view(D, e, c)
    return {"W6": lambda: [trail(s, e, 6.)], "W8": lambda: [trail(s, e, 8.)], "HALF": lambda: [x, trail(s, e, 8.)], "TIGHT": lambda: [tight(s, e)],
            "T14": lambda: [min(e + 14 * BPD, len(s["c"]) - 1)], "CUT3": lambda: [cut3(s, e, x)], "EARLY12": lambda: [early12(s, e, x)], "MSELL": lambda: [msell(D["S_MONEY"][:, c], e, x)]}[name]()


def held(D: dict, a: int, b: int) -> float:
    """Equal purchase of every pair at bar a; a pair whose series ends earlier keeps its last price (new tokens after a gap are another asset)."""
    w = np.flatnonzero(D["live"][a])
    return 100 * float((D["px"][np.minimum(b, D["last"][a, w] - 1), w] / D["px"][a, w]).mean() - 1)


def trades(D: dict, sig: list, ex: str = "B", back: bool = False) -> dict:
    """One line per leg: signal bar, coin, purchase, sale, weight, net %, net minus the market %, repeated or not."""
    out = []

    def leg(j, c, e, x, w, rep):
        net = 100 * (D["px"][x, c] / D["px"][e, c] * P.KEEP - 1) if ex != "B" else float(D["net"][e - 1, c])
        out.append((j, c, e, x, w, net, net - held(D, e, x), rep))
    until = {}
    for j, c in sig:
        X = sale(D, j, c, ex)
        for x in X:
            leg(j, c, j + 1, x, 1 / len(X), 0)
        until.setdefault(c, []).append((j + 1, max(X)))
    if back:
        for j, c in sig:
            a, n = j, 0
            while n < 2 and D["trail"][a, c] and ex == "B":
                e = again(view(D, a + 1, c), a + 1, int(D["stop"][a, c]))
                if e is None or not D["ok"][e - 1, c] or any(p <= e < q for p, q in until[c]):
                    break
                a, n = e - 1, n + 1
                until[c].append((e, int(D["stop"][a, c])))
                leg(a, c, e, int(D["stop"][a, c]), 1., 1)
    k = ("j", "c", "e", "x", "w", "net", "money", "rep")
    return {q: np.array(v) for q, v in zip(k, zip(*out))}


def whole(t: dict, v: str) -> np.ndarray:
    """Per signal: the weighted sum of its legs."""
    k = np.r_[True, (np.diff(t["j"]) != 0) | (np.diff(t["c"]) != 0)]
    return np.add.reduceat(t[v] * t["w"], np.flatnonzero(k))


# ------------------------------------------------------------------ task 6: the book
def book(bar, coin, end, score, px, mlog, lo: int, hi: int, slots: int, weight=None, per_bar: int = 10 ** 9, part=None) -> dict:
    """Profit reinvested; bought at the open of `bar`, sold at the open of `end`; part = share of a slot. Everything is valued at every open."""
    weight = np.ones(len(bar)) if weight is None else np.asarray(weight, float)
    part = np.ones(len(bar)) if part is None else np.asarray(part, float)
    todo = {}
    for i in np.lexsort((-np.asarray(score, float), bar)):
        if lo <= bar[i] < hi - 1:
            todo.setdefault(int(bar[i]), []).append(int(i))
    cash, pos, eq, base, shared, top, fall, bought = 1., [], 1., 0., 0., 1., 0., 0
    for t in range(lo, hi):
        value = [q[1] * px[t, q[0]] for q in pos]
        base += np.log1p(shared * np.expm1(mlog[t]))
        for q, v in list(zip(pos, value)):
            if t >= q[2] or t == hi - 1:
                cash += v * P.KEEP
                pos.remove(q)
        eq = cash + sum(q[1] * px[t, q[0]] for q in pos)
        fresh = {}
        for i in todo.get(t, []):
            c = int(coin[i])
            same = c in fresh and fresh[c] == score[i] and part[i] < 1
            if any(q[0] == c for q in pos) and not same:
                continue
            if sum(q[3] for q in pos) + part[i] > slots + 1e-9 or (len(fresh) >= per_bar and not same):
                continue
            v = min(eq / slots * weight[i] * part[i], cash)
            if v <= 1e-9:
                continue
            pos.append((c, v / px[t, c], int(end[i]), part[i]))
            cash -= v
            fresh[c] = score[i]
            bought += 1
        shared = (eq - cash) / eq
        top = max(top, eq)
        fall = max(fall, 1 - eq / top)
    return {"growth": float(np.log(eq)), "market": float(base), "fall": float(fall), "bought": bought}


BOOKS = {"S20": {"slots": 20}, "S10": {"slots": 10}, "S40": {"slots": 40}, "VOL": {"slots": 20, "vol": True}, "BAR3": {"slots": 20, "per_bar": 3}}


def books(D: dict, t: dict, name: str, years=YEARS) -> dict:
    kw = dict(BOOKS[name])
    w = None
    if kw.pop("vol", False):                                       # median volatility of the signals before this one / its own
        sd = D["sd"][t["e"] - 1, t["c"]].astype(float)
        w = np.array([np.clip(np.median(sd[max(0, i - 200):i]) / sd[i], .5, 2) if i >= 20 else 1. for i in range(len(sd))])
    score = np.nan_to_num(D["S_START"][t["j"], t["c"]].astype(float), nan=-1.)
    out = {}
    for y in years:
        k = D["year"][t["j"]] == y
        out[y] = book(t["e"][k], t["c"][k], t["x"][k], score[k], D["px"], D["mlog"], at(f"{y}-01-01"), at(f"{y + 1}-01-01"), weight=None if w is None else w[k],
                      part=t["w"][k], **kw)
    return out


# ------------------------------------------------------------------ judgement
def _sums(d, m, u):
    i = np.searchsorted(u, m)
    return np.bincount(i, d, len(u)), np.bincount(i, minlength=len(u))


def gain(d, m, y, base=None, skip=None, boot: int = 20_000) -> dict:
    """Mean of d, or mean of d minus mean of the base, with draws of whole months."""
    k = y != skip
    d, m, y = np.asarray(d, float)[k], m[k], y[k]
    if base is not None:
        q = base[2] != skip
        base = tuple(np.asarray(v)[q] for v in base)
    u = np.unique(m if base is None else np.r_[m, base[1]])
    w = np.random.default_rng(1228).integers(0, len(u), (boot, len(u)))
    f = lambda s, n: s[w].sum(1) / np.maximum(n[w].sum(1), 1)      # noqa: E731
    z, g = f(*_sums(d, m, u)), float(d.mean())
    yr = {int(v): float(d[y == v].mean()) for v in np.unique(y)}
    if base is not None:
        z, g = z - f(*_sums(base[0], base[1], u)), g - float(base[0].mean())
        yr = {v: x - float(base[0][base[2] == v].mean()) for v, x in yr.items() if (base[2] == v).any()}
    return {"n": len(d), "gain": g, "p": float((z > 0).mean()), "80": np.percentile(z, [10, 90]).round(2).tolist(), "years": {v: round(x, 2) for v, x in yr.items()}}


def inside(net, k, m, y, skip=None, boot: int = 5_000) -> dict:
    """Open minus closed moments inside every year, weighted by the signals of the year."""
    rng, g, z, n, yr = np.random.default_rng(1228), 0., np.zeros(boot), 0, {}
    for v in np.unique(y[y != skip]):
        a, b = (y == v) & k, (y == v) & ~k
        if min(a.sum(), b.sum()) < 5:
            continue
        u = np.unique(m[y == v])
        w = rng.integers(0, len(u), (boot, len(u)))
        (s1, n1), (s2, n2) = _sums(net[a], m[a], u), _sums(net[b], m[b], u)
        c = int((y == v).sum())
        q = s1[w].sum(1) / np.maximum(n1[w].sum(1), 1) - s2[w].sum(1) / np.maximum(n2[w].sum(1), 1)
        yr[int(v)] = round(float(net[a].mean() - net[b].mean()), 2)
        g, z, n = g + c * float(net[a].mean() - net[b].mean()), z + c * q, n + c
    if not n:
        return {"n": 0, "gain": -99., "p": 0., "80": [0, 0], "years": {}}
    return {"n": int((k & (y != skip)).sum()), "gain": g / n, "p": float((z > 0).mean()), "80": np.percentile(z / n, [10, 90]).round(2).tolist(), "years": yr}


def passes(r: dict) -> bool:
    ys = r["years"]
    return r["p"] >= LEVEL and sum(v > 0 for v in ys.values()) >= max(len(YEARS) - 1 - r.get("skipped", 0), 1) and r.get("above", 4) >= 4 and r["net"] > 0


def choose(table: dict):
    ok = {k: v["gain"] for k, v in table.items() if passes(v)}
    return max(ok, key=ok.get) if ok else None


DETECT, FILTER, MOMENT = ("BAG", "MONEY", "BOTH", *SOURCES, "H48", "UNION"), ("STRICT", "AGREE", "LOWVOL", "WEEKUP", "MPOS", "NOTHOT", "TOP3", "LASTWIN", "META"), ("BTC200", "OWN20", "MASS3")


def candidates(D: dict) -> dict:
    """{task: {name: function of the skipped year -> result}} and the signals of the live rule."""
    pick = {n: take(mask(D, n), D["stop"]) for n in ("START", *DETECT)}
    now = pick["START"]

    def cols(sig):
        j, c = np.array(sig).T
        return j, c, D["money"][j, c].astype(float), D["net"][j, c].astype(float), D["month"][j], D["year"][j]
    j, c, d0, n0, m0, y0 = cols(now)
    base = (d0, m0, y0)

    def versus(sig):
        _, _, d, n, m, y = cols(sig)
        return lambda skip=None: {**gain(d, m, y, base, skip), "net": float(n[y != skip].mean())}
    out = {"detect": {n: versus(pick[n]) for n in DETECT}}
    keep = {n: filtered(D, "START", n) for n in FILTER}
    out["filter"] = {n: versus(keep[n]) for n in FILTER}
    out["moment"] = {}
    for n in MOMENT:
        k = moments(D, now, n)
        out["moment"][n] = lambda skip=None, k=k: {**inside(n0, k, m0, y0, skip), "net": float(n0[k & (y0 != skip)].mean())}
    tr = {x: trades(D, now, x) for x in ("B", *EXITS)}
    money_b = whole(tr["B"], "money")
    out["exit"] = {}
    for x in EXITS:
        d, n = whole(tr[x], "money") - money_b, whole(tr[x], "net")
        out["exit"][x] = lambda skip=None, d=d, n=n: {**gain(d, m0, y0, None, skip), "net": float(n[y0 != skip].mean())}
    t = trades(D, now, "B", True)
    k = t["rep"] == 1
    rm, ry = D["month"][t["j"][k]], D["year"][t["j"][k]]
    out["again"] = {"AGAIN": lambda skip=None: {**gain(t["money"][k], rm, ry, None, skip), "net": float(t["net"][k][ry != skip].mean())}}
    B = {n: books(D, tr["B"], n) for n in BOOKS}
    adv = {n: {y: v["growth"] - v["market"] for y, v in b.items()} for n, b in B.items()}

    def sized(n):
        def f(skip=None):
            ys = {y: adv[n][y] - adv["S20"][y] for y in YEARS if y != skip}
            return {"gain": float(np.mean(list(ys.values()))), "years": {y: round(v, 3) for y, v in ys.items()}, "p": 1., "net": 1.}
        return f
    out["book"] = {n: sized(n) for n in BOOKS if n != "S20"}
    return {"tasks": out, "now": now, "pick": pick, "keep": keep, "trades": tr, "books": B}


def describe(D: dict, K: dict) -> dict:
    """Beside the gains: what every task sees, and the room with knowledge of the future."""
    now = K["now"]
    j, c = np.array(now).T
    day = (at(END) - at(f"{YEARS[0]}-01-01")) / BPD
    ok = D["ok"] & (D["year"] >= YEARS[0])[:, None]
    up = [r for r in D["up"] if r[2] >= at(f"{YEARS[0]}-01-01") and ok[r[1]:r[2], r[0]].any()]
    all_early = np.nanmean(np.where(ok, D["early"], np.nan), 1)

    def one(sig):
        a, b = np.array(sig).T
        mine = {}
        for q, z in sig:
            mine.setdefault(z, []).append(q + 1)
        e = D["early"][a, b]
        return {"n": len(sig), "a_day": len(sig) / day, "coins_a_bar": len(sig) / len(np.unique(a)), "early": 100 * float(np.nanmean(e)), "early_minus_bar": 100 * float(np.nanmean(e - all_early[a])),
                "starts_caught": 100 * float(np.mean([any(r[1] < q <= r[2] for q in mine.get(r[0], ())) for r in up])), "net": float(D["net"][a, b].mean()),
                "median": float(np.median(D["net"][a, b])), "won": 100 * float((D["net"][a, b] > 0).mean()), "money": float(D["money"][a, b].mean())}
    out = {"eligible_rows": int(ok.sum()), "eligible_early": 100 * float(np.nanmean(D["early"][ok])), "eligible_net": float(np.mean(D["net"][ok])), "uptrends": len(up),
           "detect": {n: one(s) for n, s in K["pick"].items()}, "filter": {}, "exit": {}, "books": K["books"]}
    m = D["money"][j, c]
    best = [now[i] for i in np.argsort(-m)[:len(now) // 10]]
    false = lambda sig: sum(D["early"][q] == 0 for q in sig)       # noqa: E731
    for n, s in K["keep"].items():
        by = {}
        for a, b in s:
            by.setdefault(b, []).append(a)
        out["filter"][n] = {**one(s), "all_removed": 100 * (1 - len(s) / len(now)), "false_removed": 100 * (1 - false(s) / false(now)),
                            "best_tenth_kept": 100 * float(np.mean([any(a <= q < D["stop"][a, b] for q in by.get(b, ())) for a, b in best]))}
    room = np.array([100 * (float(np.max(D["c"][a + 1:min(a + 1 + REACH, int(D["last"][a, b])), b])) / D["px"][a + 1, b] - 1) for a, b in now])
    for n, t in K["trades"].items():
        net = whole(t, "net")
        out["exit"][n] = {"net": float(net.mean()), "median": float(np.median(net)), "won": 100 * float((net > 0).mean()), "money": float(whole(t, "money").mean()),
                          "days": float(((t["x"] - t["e"]) * t["w"]).sum() / t["w"].sum() / BPD), "kept_of_the_rise": 100 * float(net.sum() / room.sum())}
    out["exit_books"] = {n: books(D, t, "S20") for n, t in K["trades"].items()}
    top = []
    for q in np.unique(j):
        v = np.sort(D["money"][q][D["ok"][q]])
        top.append(v[-max(1, len(v) // 10):].mean())
    out["room"] = {"money_now": float(m.mean()), "money_of_the_better_half": float(np.sort(m)[len(m) // 2:].mean()), "sold_at_the_best_close": float(room.mean()),
                   "best_tenth_of_coins": float(np.mean(top))}
    return out


def cascade(D: dict, w: dict) -> dict:
    """The assembled rule: legs of all trades."""
    sig = filtered(D, w["detect"], w["filter"])
    if w["moment"]:
        k = moments(D, sig, w["moment"])
        sig = [q for q, z in zip(sig, k) if z]
    return trades(D, sig, w["exit"], bool(w["again"]))


def winners(tasks: dict, skip=None, above=None) -> dict:
    out = dict(NOW)
    for t, c in tasks.items():
        r = {n: {**f(skip), "skipped": int(skip is not None), **({"above": above[t][n]} if above else {})} for n, f in c.items()}
        out[t] = choose(r) or NOW[t]
    return out


def compare(D: dict, w: dict, years=YEARS) -> dict:
    out = {}
    for name, q in (("now", NOW), ("cascade", w)):
        t = cascade(D, q)
        y = D["year"][t["j"]]
        B = books(D, t, q["book"], years)
        out[name] = {v: {"trades": float(t["w"][y == v].sum()), "net": float(np.average(t["net"][y == v], weights=t["w"][y == v])),
                         "money": float(np.average(t["money"][y == v], weights=t["w"][y == v])), **B[v]} for v in years if (y == v).any()}
    return out


def judge() -> None:
    import provenance as PV
    D = load()
    K = candidates(D)
    real = {t: {n: f() for n, f in c.items()} for t, c in K["tasks"].items()}
    left = {}
    for y in YEARS:
        w = winners(K["tasks"], y)
        left[y] = {"winners": w, **{k: v[y] for k, v in compare(D, w, (y,)).items()}}
        print(y, json.dumps(left[y]), flush=True)
    out = {"about": describe(D, K)}
    print(json.dumps(out["about"], indent=1), flush=True)
    Z = [json.loads((folder() / f"fair{w}.json").read_text(encoding="utf-8")) for w in WORLDS]
    fair = {t: {n: [z[t][n] for z in Z] for n in c} for t, c in real.items()}
    for t, c in real.items():
        for n, r in c.items():
            r["fair"] = [round(v, 3) for v in fair[t][n]]
            r["above"] = sum(r["gain"] > v for v in fair[t][n])
            r["passes"] = passes(r)
    final = winners(K["tasks"], None, {t: {n: r["above"] for n, r in c.items()} for t, c in real.items()})
    money = {k: float(np.average([left[y][k]["money"] for y in YEARS], weights=[left[y][k]["trades"] for y in YEARS])) for k in ("now", "cascade")}
    grow = {k: float(np.mean([left[y][k]["growth"] for y in YEARS])) for k in ("now", "cascade")}
    ok = final != NOW and money["cascade"] > money["now"] and grow["cascade"] > grow["now"]
    out.update(tasks=real, winners=final, all_years=compare(D, final), left_one_out=left, money=money, growth=grow, verdict="ASK FOR THE LOOK" if ok else "KEEP NOW")
    (T.RES / "TASK_ENSEMBLE.json").write_text(json.dumps({"spec": "task-ensemble-1228-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "about"}, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    jobs = {"build": build, "fair": fair, "judge": judge}
    if len(a) == 1 and a[0] in jobs:
        PV.require_clean()
        jobs[a[0]]()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
