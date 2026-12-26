"""A wide detector and a second model that removes false alerts (alert-cascade-1226-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 alert_cascade.py build 0..5     signals of the real history (0) or a shuffled one
                                              alert_cascade.py judge          second model, controls, answers Q1-Q3
                                              alert_cascade.py ordinary       exploratory: signals against ordinary bars of the month
Reads the 15m archive; writes trader/runtime/alert_cascade/ and docs/audit/results/ALERT_CASCADE.json. Nothing after 2023.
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

ms, DAY = T.ms, T.DAY
END, YEARS, WORLDS = "2024-01-01", (2020, 2021, 2022, 2023), 6
A_BARS, D_HIGH, D_BACK, D_FALL, D_GAP = 18, 12, 42, 1.0, 6
WINDOW, PURGE, PER_DAY, CAP, LEVEL = 90, 120, 1.5, 2, .80
SOURCES = ("P6", "A", "D")
SHARES = (.72, .50, .25, .10)
MARKET_COLS = ("d25", "r1", "r7", "r30")


# ------------------------------------------------------------------ first stage
def detect(s: dict) -> dict:
    """Fill bars of every source. Bar e needs closed bars up to e - 1 and its own open."""
    c, l, n = s["c"], s["l"], len(s["c"])
    w = P.entries(s)
    p6 = [int(e) for e in w["signal"] if e < n]
    again, taken = [], set(p6)
    for k in w["expired"]:
        i = int(k) - 3
        low = s["low"][i - 1]
        for e in range(int(k) + 1, min(int(k) + A_BARS, n - 1) + 1):
            if s["low"][e - 1] != low or low < 0:
                break
            above = c[e - 3:e] > s["o"][i]
            if above[-1] and above.sum() >= 2 and l[e - 1] > l[e - 3]:
                if e not in taken:
                    again.append(e)
                    taken.add(e)
                break
    with np.errstate(invalid="ignore", divide="ignore"):
        fall = np.log(P._prior(c, D_BACK, np.max) / P._prior(c, D_HIGH, np.min))
        up = (c > P._prior(c, D_HIGH, np.max)) & (fall >= D_FALL * s["sd"]) & (np.asarray(s["low"]) >= 0)
    out, last = [], -10**9
    for j in np.flatnonzero(up):
        e = int(j) + 1
        if e < n and e - last > D_GAP:
            out.append(e)
            last = e
    return {"P6": p6, "A": sorted(again), "D": out}


def _coin(a):
    import experiment_p6_newdata as E
    import gpt_models as G
    import p6_depth as D
    sym, world = a
    b = E.own_bars(sym)
    if not len(b["t"]):
        return sym, [], [], []
    k = (b["t"] >= ms(T.START)) & (b["t"] < ms(END))
    sig, mk, up = [], [], []
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        n = len(g["t"])
        if n < 100 * P.BPD:
            continue
        s = P.prepare(G.shuffle(g, world))
        x, lab, d = T.features(s), P.labels(s), detect(s)
        i0 = int((g["t"][0] - ms(T.START)) // P.BAR_MS)
        mk.append((i0, x[:, [T.OWN.index(q) for q in MARKET_COLS]]))
        base = len(up)
        up += [(int(g["t"][r["t0"]]), int(g["t"][r["t1"]])) for r in lab["rises"]]
        src = {}
        for m, q in enumerate(SOURCES):
            for e in d[q]:
                src[e] = src.get(e, 0) | 1 << m
        for e in sorted(src):
            j = e - 1
            if s["low"][j] < 0 or not np.isfinite(s["sd"][j]):
                continue
            r = D.exit_b(s, e)
            net = r["net"] if r["x"] > 0 else r["last"]
            y = P.grade(s, lab, e, {"x": r["x"], "net": net})
            sig.append((int(g["t"][e]), i0 + j, src[e], y["known"], y["early"], y["full"], base + lab["look"][e] if y["early"] else -1,
                        100 * net, *x[j]))
    return sym, sig, mk, up


def folder() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "alert_cascade"
    d.mkdir(exist_ok=True)
    return d


def build(world: int) -> None:
    import warnings
    import experiment_p6_newdata as E
    syms = E.own_pairs()
    n = (ms(END) - ms(T.START)) // P.BAR_MS
    M = np.full((n, len(syms), len(MARKET_COLS)), np.nan, np.float32)
    S, C, U = [], [], []
    with Pool(6) as p:
        for c, (_, sig, mk, up) in enumerate(p.imap(_coin, [(s, world) for s in syms], 4)):
            for i0, x in mk:
                M[i0:i0 + len(x), c] = x
            S += [(*q[:6], len(U) + q[6] if q[6] >= 0 else -1, *q[7:]) for q in sig]
            C += [c] * len(sig)
            U += [(c, *u) for u in up]
    A, C = np.array(S, float), np.array(C)
    btc = syms.index("BTCUSDT")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        have = np.isfinite(M[:, :, 0])
        med1, med7 = np.nanmedian(M[:, :, 1], 1), np.nanmedian(M[:, :, 2], 1)
    breadth = (have & (M[:, :, 0] > 0)).sum(1) / np.maximum(have.sum(1), 1)
    j, own, src = A[:, 1].astype(int), A[:, 8:], A[:, 2].astype(int)
    r1, r7 = own[:, T.OWN.index("r1")], own[:, T.OWN.index("r7")]
    X = np.column_stack([own, breadth[j], med1[j], med7[j], r1 - med1[j], r7 - med7[j], M[j, btc, 1], M[j, btc, 2], M[j, btc, 3],
                         *[(src >> m) & 1 for m in range(3)]]).astype(np.float32)
    o = np.argsort(A[:, 0], kind="stable")
    np.savez(folder() / f"world{world}.npz", X=X[o], coin=C[o], t=A[o, 0].astype(np.int64), src=src[o], known=A[o, 3] > 0, early=A[o, 4] > 0,
             full=A[o, 5] > 0, trend=A[o, 6].astype(int), net=A[o, 7], uptrends=np.array(U), coins=np.array(syms))
    print("world", world, "signals", len(o), "uptrends", len(U), flush=True)


# ------------------------------------------------------------------ second stage
def train_mask(t, year: int) -> np.ndarray:
    return np.asarray(t) < ms(f"{year}-01-01") - PURGE * DAY


def keep(t, p, share: float | None = None, per_day: float | None = None) -> np.ndarray:
    """Score at or above what `share` of the signals (or `per_day` signals a day) reached over the 90 days before; t is sorted."""
    t, p = np.asarray(t), np.asarray(p)
    d = t // DAY
    out = np.zeros(len(t), bool)
    for u in np.unique(d):
        a, b, c = np.searchsorted(d, [u - WINDOW, u, u + 1])
        if b - a < 50:
            continue
        ref = np.sort(p[a:b])[::-1]
        k = int(round(share * len(ref))) if share is not None else int(per_day * WINDOW)
        now = np.arange(b, c)
        ok = now[p[b:c] >= ref[min(max(k, 1), len(ref)) - 1]]
        out[ok if per_day is None else ok[np.argsort(t[ok], kind="stable")][:CAP]] = True
    return out


def scores(D: dict, year: int):
    """(rows from 90 days before the year to its end, their scores)."""
    from catboost import CatBoostClassifier
    k = D["known"] & train_mask(D["t"], year)
    m = CatBoostClassifier(iterations=300, depth=4, learning_rate=.05, random_seed=42, verbose=0, allow_writing_files=False, thread_count=4)
    m.fit(D["X"][k], D["early"][k].astype(int))
    a, b = np.searchsorted(D["t"], [ms(f"{year}-01-01") - WINDOW * DAY, ms(f"{year + 1}-01-01")])
    return np.arange(a, b), m.predict_proba(D["X"][a:b])[:, 1]


# ------------------------------------------------------------------ judgement
def caught(trend, hit) -> int:
    return len(np.unique(np.asarray(trend)[np.asarray(hit)]))


def thinned(trend, hit, p) -> float:
    """Expected number of caught uptrends when signal i survives with probability p[i]."""
    trend, hit, p = np.asarray(trend), np.asarray(hit), np.asarray(p, float)
    u, i = np.unique(trend[hit], return_inverse=True)
    miss = np.ones(len(u))
    np.multiply.at(miss, i, 1 - p[hit])
    return float((1 - miss).sum())


def beats(real: float, null: list) -> bool:
    return sum(real > x for x in null) >= LEVEL * len(null)


def auc(y, p) -> float:
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    r = rankdata(p)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def minus_day(D: dict, i) -> np.ndarray:
    """Net of the signals i minus the mean of all first-stage signals of the same UTC day."""
    d = D["t"] // DAY
    u, ix = np.unique(d, return_inverse=True)
    return D["net"][i] - (np.bincount(ix, D["net"]) / np.bincount(ix))[ix[i]]


def subset(D: dict, i, k, days: float) -> dict:
    """Rows i, kept where k: alerts, uptrends, cycles and money, with random thinning at the same share per source group."""
    e, f, tr, kn = (D[x][i] for x in ("early", "full", "trend", "known"))
    p = np.full(len(i), k.mean())
    a, c = caught(tr, e), caught(tr, f)
    m = P.months(D["t"][i][k])
    x = minus_day(D, i[k])
    q = T.draws(x, m)
    return {"alerts": int(k.sum()), "per_day": float(k.sum() / days), "share_early": 100 * float(e[k & kn].mean()),
            "false_removed": 100 * (1 - float((k & kn & ~e).sum() / (kn & ~e).sum())),
            "starts_kept": 100 * caught(tr, e & k) / a, "starts_random": 100 * thinned(tr, e, p) / a,
            "cycles_kept": 100 * caught(tr, f & k) / c, "cycles_random": 100 * thinned(tr, f, p) / c,
            "net": float(D["net"][i][k].mean()), "median": float(np.median(D["net"][i][k])), "net_removed": float(D["net"][i][~k].mean()) if (~k).any() else None,
            "money": float(x.mean()), "money_80": [float(v) for v in np.percentile(q, [10, 90])], "p_money": float((q > 0).mean())}


def judge_world(w: int) -> dict:
    with np.load(folder() / f"world{w}.npz") as z:
        D = {k: z[k] for k in z.files}
    I, K, S = [], {}, []
    for y in YEARS:
        i, p = scores(D, y)
        now = D["t"][i] >= ms(f"{y}-01-01")
        I.append(i[now])
        S.append(p[now])
        for s in SHARES:
            K.setdefault(f"keep_{int(100 * s)}", []).append(keep(D["t"][i], p, share=s)[now])
        K.setdefault("best_1.5_a_day", []).append(keep(D["t"][i], p, per_day=PER_DAY)[now])
        K.setdefault("bypass_50", []).append((keep(D["t"][i], p, share=.5) | (D["src"][i] & 3 > 0))[now])
    i, p = np.concatenate(I), np.concatenate(S)
    lo, hi = ms(f"{YEARS[0]}-01-01"), ms(f"{YEARS[-1] + 1}-01-01")
    days = (hi - lo) / DAY
    U = D["uptrends"]
    ups = int(((U[:, 1] >= lo) & (U[:, 1] < hi)).sum())
    kn, src = D["known"][i], D["src"][i]

    def stage(m):
        return {"alerts": int(m.sum()), "per_day": float(m.sum() / days), "share_early": 100 * float(D["early"][i][m & kn].mean()),
                "uptrends_caught": 100 * caught(D["trend"][i][m], D["early"][i][m]) / ups, "cycles": caught(D["trend"][i][m], D["full"][i][m]),
                "net": float(D["net"][i][m].mean())}
    own = np.isin(D["coins"][D["coin"][i]], json.loads((HERE.parent / "files/watchlist.json").read_text(encoding="utf-8")))
    return {"uptrends": ups, "first_stage": {"all": stage(np.ones(len(i), bool)), "P6": stage(src & 1 > 0), "P6_and_A": stage(src & 3 > 0),
                                              "D": stage(src & 4 > 0), "all_bot_list": stage(own)},
            "auc": auc(D["early"][i][kn], p[kn]), "auc_P6_and_A": auc(D["early"][i][kn & (src & 3 > 0)], p[kn & (src & 3 > 0)]),
            **{q: subset(D, i, np.concatenate(v), days) for q, v in K.items()}}


def answers(R: list) -> dict:
    real, null = R[0], R[1:]
    gain = [r["keep_50"]["starts_kept"] - r["keep_50"]["starts_random"] for r in R]
    best = real["best_1.5_a_day"]
    money = [r["best_1.5_a_day"]["money"] for r in null]
    return {"Q1_gain_real": gain[0], "Q1_gain_shuffled": gain[1:], "Q1_auc": [r["auc"] for r in R],
            "Q1": beats(gain[0], gain[1:]) and beats(real["auc"], [r["auc"] for r in null]),
            "Q2": real["keep_50"]["false_removed"] >= 50 and real["keep_50"]["cycles_kept"] >= 95,
            "Q3_money_shuffled": money, "Q3": best["net"] > 0 and best["p_money"] >= LEVEL and beats(best["money"], money)}


# ------------------------------------------------------------------ exploratory, after the verdict
def ordinary_bars(n: int, busy, every: int = 11, gap: int = 6) -> np.ndarray:
    """Every `every`-th fill bar that is not within `gap` bars after a signal."""
    z = np.zeros(n + gap + 1, bool)
    for e in busy:
        z[e:e + gap + 1] = True
    k = np.arange(every, n, every)
    return k[~z[k]]


def _ordinary(a):
    import experiment_p6_newdata as E
    import gpt_models as G
    import p6_depth as D
    sym, world = a
    b, out = E.own_bars(sym), []
    if not len(b["t"]):
        return out
    k = (b["t"] >= ms(T.START)) & (b["t"] < ms(END))
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        if len(g["t"]) < 100 * P.BPD:
            continue
        s = P.prepare(G.shuffle(g, world))
        lab, d = P.labels(s), detect(s)
        for e in ordinary_bars(len(g["t"]), sorted(set(sum(d.values(), [])))).tolist():
            if s["low"][e - 1] < 0 or not np.isfinite(s["sd"][e - 1]) or g["t"][e] < ms(f"{YEARS[0]}-01-01"):
                continue
            r = D.exit_b(s, e)
            net = r["net"] if r["x"] > 0 else r["last"]
            y = P.grade(s, lab, e, {"x": r["x"], "net": net})
            out.append((int(g["t"][e]), 100 * net, 100. * y["early"] if y["known"] else np.nan))
    return out


def ordinary(world: int) -> dict:
    import experiment_p6_newdata as E
    with Pool(6) as p:
        B = np.array(sum(p.map(_ordinary, [(s, world) for s in E.own_pairs()], 4), []), float)
    with np.load(folder() / f"world{world}.npz") as z:
        D = {k: z[k] for k in ("t", "net", "src", "early", "known")}
    k = D["t"] >= ms(f"{YEARS[0]}-01-01")
    D = {q: v[k] for q, v in D.items()}
    mb, m = P.months(B[:, 0].astype(np.int64)), P.months(D["t"])
    net = {u: B[mb == u, 1].mean() for u in np.unique(mb)}
    ear = {u: np.nanmean(B[mb == u, 2]) if np.isfinite(B[mb == u, 2]).any() else np.nan for u in np.unique(mb)}
    x = D["net"] - np.array([net[u] for u in m])
    e = np.where(D["known"], 100. * D["early"], np.nan) - np.array([ear[u] for u in m])
    out = {"ordinary_net": float(B[:, 1].mean()), "ordinary_early": float(np.nanmean(B[:, 2]))}
    for q, v in (("all", 7), ("P6", 1), ("P6_and_A", 3), ("D", 4)):
        g = D["src"] & v > 0
        dr = T.draws(x[g], m[g])
        out[q] = {"money": float(x[g].mean()), "money_80": [float(w) for w in np.percentile(dr, [10, 90])], "early": float(np.nanmean(e[g])),
                  "by_year": {int(y): round(float(x[g & (m // 12 + 1970 == y)].mean()), 2) for y in YEARS}}
    return out


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 2 and a[0] == "build" and a[1].isdigit() and int(a[1]) < WORLDS:
        build(int(a[1]))
        return 0
    if a == ["ordinary"]:
        PV.require_clean()
        R = [ordinary(w) for w in range(WORLDS)]
        (E.RES / "ALERT_CASCADE_ORDINARY.json").write_text(json.dumps({"spec": "alert-cascade-1226-spec.md", "exploratory": True, "real": R[0], "shuffled": R[1:],
                                                                        "provenance": PV.block()}, indent=1), encoding="utf-8")
        for r in R:
            print(json.dumps(r))
        return 0
    if a != ["judge"]:
        print(__doc__)
        return 0
    PV.require_clean()
    R = [judge_world(w) for w in range(WORLDS)]
    out = {"spec": "alert-cascade-1226-spec.md", "answers": answers(R), "real": R[0], "shuffled": R[1:], "provenance": PV.block()}
    (E.RES / "ALERT_CASCADE.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"answers": out["answers"], "real": R[0]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
