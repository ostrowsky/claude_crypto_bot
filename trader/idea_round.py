"""Ideas of a separate author on the championship bench (idea-review-1229-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 idea_round.py world N      0 = the real history, 1001-1005 = fair ones
                                              idea_round.py judge
Writes trader/runtime/idea_round/ and docs/audit/results/IDEA_ROUND_1.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402

E, T, P, W, BPD, YEARS, WORLDS = C.E, C.T, C.P, C.E.W, C.BPD, C.YEARS, C.WORLDS
MODELS, FILTERS = ("OWNRISE", "WITHIN", "ONEVOTE"), ("ABSORB", "SPOTLED", "PEERCONF")
IDEAS = {**{f"{k}|B": k for k in (*MODELS, *FILTERS)}, "START|OWNTRAIL": "OWNTRAIL"}
CONTROLS = (1, 2, 3, 4, 5)
FIT, RECENT, LEAST_FIT, PEERS = 180, 18, 120, 10


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "idea_round"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ a coin's own move
def returns(c, last) -> np.ndarray:
    c, r = np.asarray(c, float), np.full(np.shape(c), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = np.where(last[1:] == last[:-1], np.log(c[1:] / c[:-1]), np.nan)
    return r


def common(r, ok, least: int = 5) -> np.ndarray:
    """Log of one plus the mean clipped return of the coins eligible one bar earlier; 0 with too few of them."""
    k = np.isfinite(r) & np.vstack([np.zeros((1, r.shape[1]), bool), ok[:-1]])
    n = k.sum(1)
    s = np.where(k, np.clip(np.expm1(np.where(k, r, 0)), -.9, 3), 0).sum(1)
    return np.where(n >= least, np.log1p(s / np.maximum(n, 1)), 0.)


def own(c, last, ok) -> tuple:
    r = returns(c, last)
    return r, r - common(r, ok)[:, None]


def own_labels(c, last) -> np.ndarray:
    """1 = the purchase after bar j is in the first third of a rise of the coin's own path, NaN = not known."""
    g, out, t = own(c, last, np.isfinite(c))[1], np.full(np.shape(c), np.nan, np.float32), T.ms(T.START) + np.arange(len(c), dtype=np.int64) * P.BAR_MS
    for i in range(g.shape[1]):
        live = np.isfinite(np.asarray(c, float)[:, i])
        for v in np.unique(last[live, i]):
            k = np.flatnonzero(live & (last[:, i] == v))
            if len(k) < 100 * BPD:
                continue
            x = np.exp(np.cumsum(np.nan_to_num(g[k, i])))
            s = {"c": x, "o": np.r_[x[0], x[:-1]], "sd": P.sigma(t[k], x)}
            s.update(P.swing(x, s["sd"]))
            lab = P.labels(s)
            for q in range(max(lab["first"], 0), min(lab["known"], len(k) - 1)):
                out[k[q], i] = P.grade(s, lab, q + 1, {"x": -1, "net": 0.})["early"]
    return out


def own_trail(D: dict, r, g, e: int, c: int) -> int:
    """Bar at whose open the coin bought at the open of e is sold."""
    n = int(D["last"][e - 1, c])
    last = min(e + E.MAX_BARS, n - 1)
    if last <= e:
        return last
    px, atr, a = D["c"][:n, c].astype(float), D["atr"][:n, c].astype(float), e - FIT
    gg, rr = (np.concatenate([np.full(max(0, -a), np.nan), v[max(a, 0):last, c]]) for v in (g, r))       # bars a .. last - 1
    b = np.arange(max(a, 0), last)
    bad = D["last"][b, c] != n
    gg[len(gg) - len(b):][bad], rr[len(rr) - len(b):][bad] = np.nan, np.nan
    ww = lambda v: np.lib.stride_tricks.sliding_window_view(v, FIT)                                       # noqa: E731
    k = np.isfinite(ww(gg))                                         # window i ends at bar e - 1 + i
    m = k.sum(1)
    sd = lambda v: np.sqrt(np.maximum(np.where(k, v ** 2, 0).sum(1) / np.maximum(m, 1) - (np.where(k, v, 0).sum(1) / np.maximum(m, 1)) ** 2, 0))     # noqa: E731
    s1, s2 = sd(ww(gg)), sd(ww(rr))
    rho = np.where((m >= FIT // 2) & (s2 > 1e-9), np.clip(s1 / np.maximum(s2, 1e-9), .3, 1.5), 1.)
    w = rho * atr[e - 1:last] / px[e - 1:last]
    u = np.cumsum(np.nan_to_num(g[e:last, c]))
    k4, pk, top, first = 4., 0., -np.inf, w[0]
    for i, x in enumerate(u):
        pk, top = max(pk, x), max(top, px[e + i])
        if i >= 2 and x > u[i - 1] > u[i - 2] and x >= 2 * first:
            k4 = 6.
        if x < pk - k4 * w[i + 1] - 1e-12 or px[e + i] < top - 8 * atr[e + i]:
            return e + i + 1
    return last


# ------------------------------------------------------------------ filters of the signals (bars j, coins c)
def absorb(r, m, f, last, j, c) -> np.ndarray:
    out = np.ones(len(j), bool)
    for i, (a, k) in enumerate(zip(j, c)):
        lo = a - FIT - RECENT + 1
        if lo < 0:
            continue
        y, x, z = r[lo:a + 1, k], f[lo:a + 1, k], m[lo:a + 1]
        ok = np.isfinite(y) & np.isfinite(x) & (last[lo:a + 1, k] == last[a, k])
        old, new = ok.copy(), ok.copy()
        old[FIT:], new[:FIT] = False, False
        if old.sum() < LEAST_FIT or new.sum() < 15:
            continue
        x = np.clip(x, *np.percentile(x[old], [1, 99]))
        A = np.column_stack([np.ones(len(y)), x, z])
        b = np.linalg.lstsq(A[old], y[old], rcond=None)[0]
        out[i] = (y[new] - A[new] @ b).sum() > 0
    return out


def lead(p, s) -> np.ndarray:
    """Per UTC day: log ratio of perp to spot turnover of three days minus that of the thirty days before."""
    def total(v, n, shift):
        out = np.full(v.shape, np.nan)
        w = np.lib.stride_tricks.sliding_window_view(v, n, axis=0).sum(-1)
        out[n - 1 + shift:] = w[:len(w) - shift]
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.log(total(p, 3, 0) / total(s, 3, 0)) - np.log(total(p, 30, 3) / total(s, 30, 3))
    return np.where(np.isfinite(d), d, np.nan)


def spotled(d, j, c) -> np.ndarray:
    v = d[(np.asarray(j) + 1) // BPD - 1, c]
    return ~(np.nan_to_num(v, nan=-1.) > 0)


def peers(g, ok, j, c, rng=None) -> np.ndarray:
    out = np.ones(len(j), bool)
    for a in np.unique(j):
        lo = a - FIT - RECENT + 1
        if lo < 0:
            continue
        w = np.flatnonzero(ok[a])
        x, new = g[lo:lo + FIT, w], g[lo + FIT:a + 1, w]
        k = np.isfinite(x)
        n = np.maximum(k.sum(0), 1)
        z = np.where(k, x, 0)
        sd = np.sqrt(np.maximum((z ** 2).sum(0) / n - (z.sum(0) / n) ** 2, 1e-18))
        q = np.where(np.isfinite(new).all(0), np.nan_to_num(new).sum(0) / (sd * RECENT ** .5), np.nan)
        for i in np.flatnonzero(j == a):
            me = int(np.flatnonzero(w == c[i])[0])
            b = k & k[:, [me]]
            m = b.sum(0)
            y, v = np.where(b, x, 0), np.where(b, x[:, [me]], 0)
            nn = np.maximum(m, 1)
            cov = (y * v).sum(0) / nn - y.sum(0) * v.sum(0) / nn ** 2
            va, vb = ((s ** 2).sum(0) / nn - (s.sum(0) / nn) ** 2 for s in (y, v))
            rho = np.where((m >= 150) & np.isfinite(q), cov / np.sqrt(np.maximum(va * vb, 1e-30)), -1.)
            rho[me] = -1.
            good = np.flatnonzero(rho > (0 if rng is None else -1.))
            pick = good[np.argsort(-rho[good], kind="stable")[:PEERS]] if rng is None else rng.choice(good, min(PEERS, len(good)), replace=False)
            if len(pick) >= 5:
                out[i] = np.median(q[pick]) > 0
    return out


def turnovers(names, seed: int = 0) -> tuple:
    """Net aggressive buying over the mean turnover of 180 bars, and the daily perp lead; a seed moves both in a circle inside every coin."""
    import spot_demand as SD
    import experiment_p6_newdata as Q
    n, zero = E.N, T.ms(T.START)
    f, days = np.full((n, len(names)), np.nan), n // BPD
    p, s = np.full((days, len(names)), np.nan), np.full((days, len(names)), np.nan)
    rng = np.random.default_rng(seed)

    def moved(v, gap):
        k = np.flatnonzero(np.isfinite(v))
        if seed and len(k):
            v[k] = np.roll(v[k], int(rng.integers(gap, len(k) - gap + 1)) if len(k) >= 2 * gap else len(k) // 2)
        return v
    for i, name in enumerate(names):
        name = str(name)
        z = SD.F._npz(SD.folder() / f"{name}.npz")
        if z is not None and len(z["t"]):
            b = (z["t"] - zero) // P.BAR_MS
            k = (b >= 0) & (b < n)
            q, net = np.full(n, np.nan), np.full(n, np.nan)
            q[b[k]], net[b[k]] = z["qv"][k], 2 * z["tq"][k] - z["qv"][k]
            w = np.lib.stride_tricks.sliding_window_view(q, FIT)
            m, cnt = np.nansum(w, 1), np.isfinite(w).sum(1)
            mean = np.full(n, np.nan)
            mean[FIT:] = np.where((cnt >= LEAST_FIT) & (m > 0), m / np.maximum(cnt, 1), np.nan)[:-1]
            f[:, i] = moved(net / mean, 180 * BPD)
            d = q.reshape(days, BPD)
            s[:, i] = np.where(np.isfinite(d).any(1), np.nansum(d, 1), np.nan)
        path = next((x for x in (Q.DATA / "usdt_1d" / f"{name}.npz", Q.DATA / "usdt_1d" / f"1000{name}.npz") if x.exists()), None)
        if path is not None:
            with np.load(path) as y:
                b, v = (y["t"] - zero) // (BPD * P.BAR_MS), y["qv"]
            k = (b >= 0) & (b < days)
            p[b[k], i] = v[k]
    d = lead(p, s)
    if not (np.isfinite(f).any() and np.isfinite(d).any()):
        raise SystemExit("turnover data not found")
    for i in range(d.shape[1]):
        d[:, i] = moved(d[:, i], 180)
    return f, d


# ------------------------------------------------------------------ models
def quarter(bar) -> np.ndarray:
    t = (T.ms(T.START) + np.asarray(bar, np.int64) * P.BAR_MS).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    return t // 3


def votes(bar, coin, y, last, up) -> np.ndarray:
    """Weights: a rise is one vote, a block of 24 bars without a start is one vote, every quarter weighs the same; 0 = dropped."""
    key = np.full(len(bar), -1, np.int64)
    for i in np.unique(coin):
        k = np.flatnonzero((coin == i) & (y == 1))
        u = np.flatnonzero(up[:, 0] == i)
        for a in u:
            key[k[(bar[k] + 1 > up[a, 1]) & (bar[k] + 1 <= up[a, 2])]] = a
    neg = key < 0
    _, q = np.unique(np.column_stack([coin[neg], last[neg], bar[neg] // 24]), axis=0, return_inverse=True)
    key[neg] = len(up) + q.ravel()
    w = 1. / np.bincount(key)[key]
    z = quarter(bar)
    for v in np.unique(z):
        k = z == v
        w[k] = w[k] / w[k].sum() if len(np.unique(coin[k])) >= 5 else 0.
    return w / w[w > 0].mean()


def group_rows(bar, y, least: int = 10) -> np.ndarray:
    """Training rows in the order of bars; bars with too few coins or with one class only are left out."""
    n, s = np.bincount(bar), np.bincount(bar, y)
    good = (n >= least) & (s > 0) & (s < n)
    k = np.flatnonzero(good[bar])
    return k[np.argsort(bar[k], kind="stable")]


def minus_common(v, least: int = 10) -> np.ndarray:
    k = np.isfinite(v)
    n, top = k.sum(1), np.where(k, v, -np.inf).max(1, initial=-1e9)
    lm = top + np.log(np.where(k, np.exp(np.where(k, v - top[:, None], 0)), 0).sum(1) / np.maximum(n, 1) + 1e-300)
    return np.where((n >= least)[:, None], v - lm[:, None], np.nan)


def fit(X, y, seed: int, weight=None, group=None):
    from catboost import CatBoost, CatBoostClassifier
    kw = dict(iterations=300, depth=4, learning_rate=.05, random_seed=seed, verbose=0, allow_writing_files=False, thread_count=6)
    if group is not None:
        return CatBoost({**kw, "loss_function": "QuerySoftMax", "boosting_type": "Plain", "leaf_estimation_iterations": 10}).fit(X, y, group_id=group)
    return CatBoostClassifier(**kw).fit(X, y.astype(int), sample_weight=weight)


def scores(D: dict) -> dict:
    """{model: signals mask}; every number at bar j is known at its close."""
    bar, coin, X, nc, K = D["bar"].astype(np.int64), D["coin"], D["X"], D["core"], len(D["names"])
    lab = np.full(len(bar), np.nan)
    k = coin < nc
    lab[k] = own_labels(D["c"][:, :nc].astype(float), D["last"][:, :nc])[bar[k], coin[k]]
    last = D["last"][bar, coin]
    mine = [*range(len(T.OWN)), *(len(T.OWN) + T.MARKET.index(q) for q in ("rel1", "rel7"))]
    M = {q: np.zeros((E.N, K), bool) for q in ("START", "BAG", *MODELS)}
    for y in YEARS:
        a, lo, hi = E.at(f"{y}-01-01") - T.FLOOR_DAYS * BPD, E.at(f"{y}-01-01"), E.at(f"{y + 1}-01-01")
        r = np.flatnonzero((bar >= a) & (bar < hi))
        dense = lambda v: E._fill(np.full((hi - a, K), np.nan), bar[r] - a, coin[r], v)                   # noqa: B023,E731
        base = (coin < nc) & W.train_rows(bar, y)
        e, o = np.flatnonzero(base & np.isfinite(D["early"])), np.flatnonzero(base & np.isfinite(lab))
        w = votes(bar[e], coin[e], D["early"][e], last[e], D["up"])
        v_, g = e[w > 0], e[group_rows(bar[e], D["early"][e])]
        prob = lambda m: m.predict_proba(X[r])[:, 1]                                                       # noqa: B023,E731
        five = [prob(fit(X[e], D["early"][e], s)) for s in E.SEEDS]
        V = {"START": dense(five[0]), "BAG": dense(np.mean(five, 0)),
             "OWNRISE": dense(np.mean([prob(fit(X[o], lab[o], s)) for s in E.SEEDS], 0)),
             "ONEVOTE": dense(np.mean([prob(fit(X[v_], D["early"][v_], s, w[w > 0])) for s in E.SEEDS], 0)),
             "WITHIN": minus_common(dense(np.mean([fit(X[g][:, mine], D["early"][g], s, group=bar[g]).predict(X[r][:, mine]) for s in E.SEEDS], 0)))}
        for q, v in V.items():
            with np.errstate(invalid="ignore"):
                M[q][lo:hi] = (v >= E.floors(v[:, :nc], 1.5)[:, None])[lo - a:]
        print("  scored", y, "rows", len(e), "own label", len(o), round(100 * float(lab[o].mean()), 1), "% against", round(100 * float(D["early"][e].mean()), 1), "%, groups", len(np.unique(bar[g])), flush=True)
    return M


# ------------------------------------------------------------------ one history
def play_trail(D: dict, m, r, g, cache: dict) -> dict:
    j, c = np.nonzero(m)
    free, keep = np.zeros(m.shape[1], int), {}
    for a, b in zip(j.tolist(), c.tolist()):
        if a >= free[b]:
            keep["OWNTRAIL", a, b] = [max(own_trail(D, r, g, a + 1, b), a + 1)]
            free[b] = keep["OWNTRAIL", a, b][0]
    cache.update(keep)
    return C.play(D, m, "OWNTRAIL", cache)


def groups(D: dict, t: dict) -> dict:
    ex, k = E.whole(t, "excess"), np.r_[True, (np.diff(t["j"]) != 0) | (np.diff(t["c"]) != 0)]
    c = t["c"][k]
    gone = np.array([D["last"][:, i].max() < E.N for i in range(len(D["names"]))])[c]
    return {n: [int(q.sum()), round(float(ex[q].mean()), 3) if q.any() else None] for n, q in {"core": c < D["core"], "other": c >= D["core"], "ended": gone, "not_ended": ~gone}.items()}


def world(w: int) -> None:
    f = folder() / f"w{w}.json"
    if f.exists():
        return
    t0, D = time.time(), E.rows(w)
    M = scores(D)
    del D["X"]
    D = E.unpack(D)
    span = (np.arange(E.N) >= E.at(f"{YEARS[0]}-01-01"))[:, None] & D["ok"]
    M = {k: v & span for k, v in M.items()}
    r, g = own(D["c"], D["last"], D["ok"])
    m = common(r, D["ok"])
    now, cache = M["START"], {}
    j, c = np.nonzero(now)

    def kept(k):
        out = np.zeros(now.shape, bool)
        out[j[k], c[k]] = True
        return out
    flow, d = turnovers(D["names"])
    K = {"ABSORB": absorb(r, m, flow, D["last"], j, c), "SPOTLED": spotled(d, j, c), "PEERCONF": peers(g, D["ok"], j, c)}
    print("world", w, "signals", len(j), "kept", {k: round(float(v.mean()), 3) for k, v in K.items()}, round(time.time() - t0), "s", flush=True)
    t = {"START|B": C.play(D, now, "B", cache), "BAG|B": C.play(D, M["BAG"], "B", cache), "START|OWNTRAIL": play_trail(D, now, r, g, cache),
         **{f"{k}|B": C.play(D, M[k], "B", cache) for k in MODELS}, **{f"{k}|B": C.play(D, kept(v), "B", cache) for k, v in K.items()}}
    out = {k: C.card(D, v, w == 0) for k, v in t.items()}
    old = json.loads((C.folder() / f"w{w}.json").read_text(encoding="utf-8"))["pairs"]["START|B"]
    if any(abs(old[k] - out["START|B"][k]) > 1e-6 for k in ("n", "net", "excess", "cut")):
        raise SystemExit(f"START|B differs from the championship: {old['n']} {old['excess']} / {out['START|B']['n']} {out['START|B']['excess']}")
    more = {}
    if w == 0:
        more["groups"] = {k: groups(D, v) for k, v in t.items()}
        s, more["filters"] = t["START|B"], {}
        at = {q: i for i, q in enumerate(zip(j.tolist(), c.tolist()))}
        i = np.array([at[q] for q in zip(s["j"].tolist(), s["c"].tolist())])
        covered = {"ABSORB": np.isfinite(flow[j, c]), "SPOTLED": np.isfinite(d[(j + 1) // BPD - 1, c]), "PEERCONF": np.ones(len(j), bool)}
        e, y = D["early"][s["j"], s["c"]], D["year"][s["j"]]
        for k, v in K.items():
            a, z = v[i], covered[k][i]
            mean = lambda q: round(float(s["excess"][q].mean()), 3) if q.any() else None                  # noqa: B023,E731
            more["filters"][k] = {"covered": int(z.sum()), "kept": [int((a & z).sum()), mean(a & z)], "skipped": [int((~a).sum()), mean(~a)], "all_removed": 100 * float((~a).mean()),
                                  "false_removed": 100 * float((~a)[e == 0].mean()), "years": {v_: [mean(a & z & (y == v_)), mean(~a & (y == v_))] for v_ in YEARS}}
        more["controls"] = {k: [] for k in FILTERS}
        for q in CONTROLS:
            f2, d2 = turnovers(D["names"], q)
            for k, v in {"ABSORB": absorb(r, m, f2, D["last"], j, c), "SPOTLED": spotled(d2, j, c), "PEERCONF": peers(g, D["ok"], j, c, np.random.default_rng(q))}.items():
                more["controls"][k].append(C.card(D, C.play(D, kept(v), "B", cache), False)["excess"])
        print("controls", more["controls"], round(time.time() - t0), "s", flush=True)
    f.write_text(json.dumps({"pairs": out, **more}), encoding="utf-8")
    print("world", w, "done", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------ judgement
def wins(r: dict, fair_best: list, extra: dict) -> bool:
    return bool(C.wins(r, fair_best, r["without_best_year"]) and all(extra.values()))


def judge() -> None:
    import provenance as PV
    Z = {w: json.loads((folder() / f"w{w}.json").read_text(encoding="utf-8")) for w in (0, *WORLDS)}
    A, S, K, year, live = C.table(Z[0]["pairs"])
    names, R = list(A), Z[0]["pairs"]
    F = []
    for w in WORLDS:
        t = C.table(Z[w]["pairs"])[0]
        F.append({k: {"z": t[k]["z"], "gain": t[k]["gain"]} for k in IDEAS})
    best = [max(v["z"] for v in t.values()) for t in F]
    for n in IDEAS:
        i, a = names.index(n), A[n]
        mean = lambda q, k: S[q, k].sum() / max(K[q, k].sum(), 1e-9)                                      # noqa: E731
        a["without_best_year"] = float(min(mean(i, year != y) - mean(live, year != y) for y in YEARS))
        a["above"] = sum(a["z"] > v for v in best)
        a["fair_gain"] = [round(t[n]["gain"], 3) for t in F]
        extra = {}
        if IDEAS[n] in MODELS:
            extra["above BAG"] = R[n]["excess"] > R["BAG|B"]["excess"]
        if IDEAS[n] in FILTERS:
            v = Z[0]["controls"][IDEAS[n]]
            a["control_gain"] = [round(q - R["START|B"]["excess"], 3) for q in v]
            extra["above its control"] = sum(R[n]["excess"] > q for q in v) >= 4
        a["extra"], a["wins"] = extra, wins(a, best, extra)
    won = [n for n in IDEAS if A[n]["wins"]]
    out = {"verdict": won or "NONE_PASSED", "fair_best": best, "ideas": {n: A[n] for n in IDEAS}, "bag": A["BAG|B"], "groups": Z[0]["groups"], "filters": Z[0]["filters"],
           "cards": {n: {k: v for k, v in r.items() if k not in ("sum", "count")} for n, r in R.items()}}
    (T.RES / "IDEA_ROUND_1.json").write_text(json.dumps({"spec": "idea-review-1229-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 2 and a[0] == "world":
        PV.require_clean()
        world(int(a[1]))
    elif a == ["judge"]:
        PV.require_clean()
        judge()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
