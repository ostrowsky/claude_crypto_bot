"""Which coin to enter, scored as real minus shuffled (entry-model-1226-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 entry_model.py build        candidates of the real and the shuffled histories
                                              entry_model.py judge        models, books, verdict
Reads the 15m archive; writes trader/runtime/entry_model/ and docs/audit/results/ENTRY_MODEL.json. Nothing after 2023.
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
import trend_picker as T          # noqa: E402
import wide_hold as W             # noqa: E402

ms, DAY, BPD = T.ms, T.DAY, P.BPD
END, YEARS, PURGE, TURNOVER = "2024-01-01", (2019, 2020, 2021, 2022, 2023), 120, 1e6
PER_DAY, SLOTS, RANDOM, LO, HI, LEVEL = 2, 20, 200, -30., 100., .80
JUDGED, NULL = tuple(range(11)), (101, 102, 103)                  # 0 is the real history
ORDER = ("er5", "er20", "er60", "ac30", "vr30", "upq7", "upq30", "q30_90", "listed")
OWN = T.OWN + ORDER
RANKED, MARKET = ("r7", "r30", "v1", "sd"), ("breadth", "med1", "med7", "btc1", "btc7", "btc30")
NAMES = OWN + tuple("rank_" + k for k in RANKED) + MARKET


# ------------------------------------------------------------------ features
def own_features(s: dict) -> np.ndarray:
    """Row j uses bars up to j only."""
    c, q, n = s["c"], s["q"], len(s["c"])
    r = np.r_[0., np.diff(np.log(c))]
    mean = lambda v, k: T._roll(v, k, np.mean)                     # noqa: E731
    d = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in (5, 20, 60):
            d[f"er{k}"] = mean(r, k * BPD) / mean(np.abs(r), k * BPD)
        w = 30 * BPD
        m, v = mean(r, w), mean(r * r, w)
        v = v - m * m
        d["ac30"] = (mean(r * np.r_[0., r[:-1]], w) - m * m) / v
        day = np.r_[np.zeros(BPD), np.log(c[BPD:] / c[:-BPD])]
        dm = mean(day, w)
        d["vr30"] = (mean(day * day, w) - dm * dm) / (BPD * v)
        for k in (7, 30):
            d[f"upq{k}"] = mean(np.where(r > 0, q, 0.), k * BPD) / mean(q, k * BPD)
        d["q30_90"] = np.log(mean(q, w) / mean(q, 3 * w))
        d["listed"] = np.log1p(np.arange(n))
    x = np.column_stack([d[k] for k in ORDER]).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return np.column_stack([T.features(s), x])


def day_rank(day, x) -> np.ndarray:
    """Rank inside the day scaled to 0..1 (0.5 when alone); NaN stays NaN."""
    day, x = np.asarray(day), np.asarray(x, float)
    out, k = np.full(len(x), np.nan), np.flatnonzero(np.isfinite(x))
    k = k[np.lexsort((x[k], day[k]))]
    _, a, c = np.unique(day[k], return_index=True, return_counts=True)
    i, m = np.arange(len(k)) - np.repeat(a, c), np.repeat(c, c)
    out[k] = np.where(m > 1, i / np.maximum(m - 1, 1), .5)
    return out


def day_mean(day, x) -> np.ndarray:
    _, i = np.unique(day, return_inverse=True)
    return (np.bincount(i, x) / np.bincount(i))[i]


def minus_day(day, x) -> np.ndarray:
    return np.asarray(x, float) - day_mean(day, x)


# ------------------------------------------------------------------ candidates
def _coin(a):
    import experiment_p6_newdata as E
    import gpt_models as G
    import p6_depth as D
    sym, world = a
    b, out = E.own_bars(sym), []
    if not len(b["t"]):
        return out
    k = (b["t"] >= ms("2017-08-01")) & (b["t"] < ms(END))
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        n = len(g["t"])
        if n < 100 * BPD:
            continue
        s = P.prepare(G.shuffle(g, world))
        x, lab, rows, js = own_features(s), P.labels(s), [], []
        for e in np.flatnonzero(g["t"] % DAY == 0).tolist():
            if e < 60 * BPD or e >= n - 1 or not np.isfinite(s["sd"][e - 1]) or not P.liquid(s, e, TURNOVER):
                continue
            q = D.exit_b(s, e)
            net = q["net"] if q["x"] > 0 else q["last"]
            y = P.grade(s, lab, e, {"x": q["x"], "net": net})
            rows.append((int(g["t"][e]), int(g["t"][q["x"]] if q["x"] > 0 else g["t"][-1]), 100 * net, y["early"] if y["known"] else np.nan, y["full"] if y["known"] else np.nan))
            js.append(e - 1)
        out.append((g["t"], s["o"], np.array(rows, float).reshape(-1, 5), x[js]))
    return out


def folder() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "entry_model"
    d.mkdir(exist_ok=True)
    return d


def build(world: int, p) -> None:
    import experiment_p6_newdata as E
    import p6_depth as D
    syms, opens, R, X, C, S = E.own_pairs(), {}, [], [], [], []
    for c, parts in enumerate(p.imap(_coin, [(s, world) for s in syms], 4)):
        for t, o, r, x in parts:
            R.append(r)
            X.append(x)
            C.append(np.full(len(r), c))
            S.append(np.full(len(r), len(opens)))
            opens[len(opens)] = (t, o)
    r, x, c, s = np.concatenate(R), np.concatenate(X), np.concatenate(C), np.concatenate(S)
    o = np.lexsort((c, r[:, 0]))
    r, x, c, s = r[o], x[o], c[o], s[o]
    day = r[:, 0].astype(np.int64) // DAY
    u, i = np.unique(day, return_inverse=True)
    get = lambda k: x[:, OWN.index(k)]                             # noqa: E731
    M = np.full((len(u), len(MARKET)), np.nan)
    for d, g in enumerate(np.split(np.arange(len(day)), np.flatnonzero(np.diff(day)) + 1)):
        M[d, :3] = np.mean(get("d25")[g] > 0), np.nanmedian(get("r1")[g]), np.nanmedian(get("r7")[g])
        b = g[c[g] == syms.index("BTCUSDT")]
        if len(b):
            M[d, 3:] = get("r1")[b[0]], get("r7")[b[0]], get("r30")[b[0]]
    x = np.column_stack([x, *[day_rank(day, get(k)) for k in RANKED], M[i]]).astype(np.float32)
    extra = {}
    if not world:
        mk = D.Market(opens)
        extra = {"px": mk.px, "live": mk.live, "level": mk.level, "t0": mk.t0, "coins": np.array(syms)}
    np.savez(folder() / f"world{world}.npz", X=x, coin=c, series=s, t=r[:, 0].astype(np.int64), end=r[:, 1].astype(np.int64), net=r[:, 2], early=r[:, 3], full=r[:, 4], **extra)
    print("world", world, "candidates", len(r), "days", len(u), flush=True)


# ------------------------------------------------------------------ models
def load(w: int) -> dict:
    with np.load(folder() / f"world{w}.npz") as z:
        return {k: z[k] for k in z.files}


def train_mask(t, year: int) -> np.ndarray:
    return np.asarray(t) < ms(f"{year}-01-01") - PURGE * DAY


def fit(D: dict, year: int, seed: int):
    from catboost import CatBoostRegressor
    k = train_mask(D["t"], year)
    y = minus_day(D["t"][k], np.clip(D["net"][k], LO, HI))
    m = CatBoostRegressor(iterations=300, depth=4, learning_rate=.05, random_seed=seed, verbose=0, allow_writing_files=False, thread_count=6)
    return m.fit(D["X"][k], y)


# ------------------------------------------------------------------ books
def pick(bar, coin, end, score, quota: dict | None = None) -> np.ndarray:
    """Rows bought: the best scores of each bar above zero, coin not held, a slot free. quota: {bar: number} instead of PER_DAY."""
    o = np.lexsort((-np.asarray(score), bar))
    live, out = {}, []
    for g in np.split(o, np.flatnonzero(np.diff(np.asarray(bar)[o])) + 1):
        b = int(bar[g[0]])
        live = {c: e for c, e in live.items() if e > b}
        left = min(PER_DAY if quota is None else quota.get(b, 0), SLOTS - len(live))
        for i in g.tolist():
            if left <= 0 or score[i] <= 0:
                break
            if int(coin[i]) in live:
                continue
            live[int(coin[i])] = int(end[i])
            out.append(i)
            left -= 1
    return np.array(out, int)


def random_book(bar, coin, end, taken, seed: int) -> np.ndarray:
    u, n = np.unique(np.asarray(bar)[taken], return_counts=True)
    return pick(bar, coin, end, np.random.default_rng((1227, seed)).random(len(bar)) + 1e-9, dict(zip(u.tolist(), n.tolist())))


def capital(a, x, series, px):
    """(capital, share invested) at the open of every day's first bar; a, x = bars bought and sold, 1/SLOTS of the capital each."""
    n = (len(px) - 1) // BPD + 1
    by, pos, cash, eq, inv = {}, [], 1., np.ones(n), np.zeros(n)
    for i, b in enumerate(np.asarray(a).tolist()):
        by.setdefault(b // BPD, []).append(i)
    for d in range(n):
        b, keep, v = d * BPD, [], 0.
        for i, q in pos:
            s = series[i]
            if x[i] <= b:
                cash += q * float(px[x[i], s] / px[a[i], s]) * P.KEEP
            else:
                keep.append((i, q))
                v += q * float(px[b, s] / px[a[i], s])
        pos, eq[d] = keep, cash + v
        for i in by.get(d, ()):
            q = min(eq[d] / SLOTS, cash)
            cash -= q
            v += q
            pos.append((i, q))
        inv[d] = v / eq[d]
    return eq, inv


def deepest(eq) -> float:
    return 100 * float((1 - eq / np.maximum.accumulate(eq)).max())


# ------------------------------------------------------------------ judgement
def passes(r: dict) -> bool:
    return min(r["p_edge"], r["p_net"], r["rank_shuffled"], r["rank_random_books"]) >= LEVEL and r["edge_without_best"] > 0


def history(w: int, null: dict) -> dict:
    D = load(w)
    F, Q, N = [], [], []
    for y in YEARS:
        i = np.flatnonzero((D["t"] >= ms(f"{y}-01-01")) & (D["t"] < ms(f"{y + 1}-01-01")))
        m = [fit(D, y, s) for s in (1, 2, 3)]
        F.append(i)
        Q.append(np.mean([k.predict(D["X"][i]) for k in m], 0))
        N.append(np.mean([k.predict(D["X"][i]) for k in null[y]], 0))
    i, real, base = np.concatenate(F), np.concatenate(Q), np.concatenate(N)
    bar, end = D["t"][i] // P.BAR_MS, D["end"][i] // P.BAR_MS
    edge, yr = minus_day(D["t"][i], D["net"][i]), P.months(D["t"][i]) // 12 + 1970
    out, K = {}, {}
    for k, sc in (("SCORE", real - base), ("REAL_only", real), ("NULL_only", base)):
        g = K[k] = pick(bar, D["coin"][i], end, sc)
        out[k] = {"trades": len(g), "net": float(D["net"][i][g].mean()), "edge": float(edge[g].mean()), "days_held": float((end - bar)[g].mean() / BPD)}
        if not w:
            mo = P.months(D["t"][i][g])
            for q, v in (("edge", edge), ("net", D["net"][i])):
                z = W.draws(v[g], mo)
                out[k][f"p_{q}"], out[k][f"{q}_80"] = float((z > 0).mean()), [float(a) for a in np.percentile(z, [10, 90])]
            tot = {y: float(edge[g][yr[g] == y].sum()) for y in YEARS}
            best = max(tot, key=tot.get)
            out[k].update(best_year=best, edge_without_best=float(edge[g][yr[g] != best].mean()), won=100 * float((D["net"][i][g] > 0).mean()), median=float(np.median(D["net"][i][g])),
                          net_without_best_1pct=float(np.sort(D["net"][i][g])[:-max(1, len(g) // 100)].mean()), median_edge=float(np.median(edge[g])),
                          by_year={y: {"trades": int((yr[g] == y).sum()), "net": round(float(D["net"][i][g][yr[g] == y].mean()), 2), "edge": round(float(edge[g][yr[g] == y].mean()), 2)} for y in YEARS})
            for q in ("early", "full"):
                v = D[q][i]
                ok = np.isfinite(v)
                dm = np.full(len(v), np.nan)
                dm[ok] = day_mean(D["t"][i][ok], v[ok])
                out[k][q], out[k][q + "_same_days"] = 100 * float(np.nanmean(v[g])), 100 * float(np.nanmean(dm[g]))
    if w:
        return out
    # portfolios
    a0, x0 = ((D[q][i] - D["t0"]) // P.BAR_MS for q in ("t", "end"))
    shift = int(ms(f"{YEARS[0]}-01-01") - D["t0"]) // P.BAR_MS
    a0, x0, px = (a0 - shift).astype(int), (x0 - shift).astype(int), D["px"][shift:]
    x0 = np.minimum(x0, len(px) - 1)
    lv, s = D["level"][shift:][::BPD], D["series"][i]
    dy = ((ms(f"{YEARS[0]}-01-01") // DAY + np.arange(len(lv))) * DAY).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970

    def stat(e):
        ends = [e[np.flatnonzero(dy == y)[-1]] for y in YEARS]
        return {"growth": float(e[-1]), "fall": deepest(e), "years": [round(100 * float(b / a - 1)) for a, b in zip([1.] + ends, ends)]}
    for k in ("SCORE", "REAL_only"):
        g = K[k]
        e, v = capital(a0[g], x0[g], s[g], px)
        out[k]["book"] = {**stat(e), "invested": float(v.mean())}
        f = float(v.mean())
        out[k]["basket_same_exposure"] = stat(np.cumprod(1 + f * np.r_[0, lv[1:] / lv[:-1] - 1]))
        held = 100 * np.array([float((px[b][m] / px[a][m]).mean()) - 1 for a, b in zip(a0[g], x0[g]) for m in (D["live"][shift + a],)])
        z = W.draws(D["net"][i][g] - held, P.months(D["t"][i][g]))
        out[k]["money"], out[k]["p_money"] = float((D["net"][i][g] - held).mean()), float((z > 0).mean())
        R = []
        for q in range(RANDOM):
            r = random_book(bar, D["coin"][i], end, g, q)
            e, _ = capital(a0[r], x0[r], s[r], px)
            R.append((e[-1], deepest(e), len(r)))
        R = np.array(R)
        out[k]["random_books"] = {"growth_10_50_90": np.percentile(R[:, 0], [10, 50, 90]).tolist(), "fall_median": float(np.median(R[:, 1])), "trades": float(R[:, 2].mean())}
        out[k]["rank_random_books"] = float((out[k]["book"]["growth"] > R[:, 0]).mean())
    return out


def judge() -> None:
    import experiment_p6_newdata as E
    import provenance as PV
    PV.require_clean()
    null = {y: [] for y in YEARS}
    for n, w in enumerate(NULL):
        D = load(w)
        for y in YEARS:
            null[y].append(fit(D, y, n + 1))
    R = []
    for w in JUDGED:
        R.append(history(w, null))
        print(w, json.dumps(R[-1], indent=None if w else 1), flush=True)
    r = R[0]
    for k in ("SCORE", "REAL_only", "NULL_only"):
        r[k]["edge_shuffled"] = [q[k]["edge"] for q in R[1:]]
        r[k]["rank_shuffled"] = float(np.mean([r[k]["edge"] > v for v in r[k]["edge_shuffled"]]))
    r["verdict"] = "PASSED" if passes(r["SCORE"]) else "NOT_PASSED"
    (E.RES / "ENTRY_MODEL.json").write_text(json.dumps({"spec": "entry-model-1226-spec.md", "real": r, "shuffled": R[1:], "provenance": PV.block()}, indent=1), encoding="utf-8")
    print("rank", r["SCORE"]["rank_shuffled"], r["verdict"])


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a == ["build"]:
        import provenance as PV
        PV.require_clean()
        with Pool(5) as p:
            for w in NULL + JUDGED:
                build(w, p)
    elif a == ["judge"]:
        judge()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
