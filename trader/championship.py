"""Every entry with every exit on one bench (championship-1228-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 championship.py world N      0 = the real history, 1001-1005 = fair ones
                                              championship.py judge
Writes trader/runtime/championship/ and docs/audit/results/CHAMPIONSHIP.json. Nothing after 2023 is read.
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

import task_ensemble as E         # noqa: E402

T, P, BPD, YEARS, WORLDS, LEVEL = E.T, E.P, E.BPD, E.YEARS, E.WORLDS, E.LEVEL
GPT = {"GB": "B", "GD": "D", "GD_QVK": "D+QVK", "GB_RV": "B via D+RV"}
ENTRIES = ("START", "BAG", "STRICT", "AGREE", "META", "MONEY", "BOTH", "P6", "P6C", "A", "D", "H20", "H48", "UNION", *GPT, "REL", "QUIET")
EXITS = ("B", "X4", "X6", "X8", "HALF", "TIGHT", "CUT3", "EARLY12", "MSELL", "H24", "T7", "T14")
DAYS, TRAIL = {"H24": 1, "T7": 7, "T14": 14}, {"X4": 4., "X6": 6., "X8": 8.}
LOST = ("STRICT", "P6", "REL", "MONEY")                             # already lost a look at later years
LEAST, SLOTS, DRAWS, WAIT, RANDOM = 25, 20, 20_000, 3, 20
LIVE = "START|B"


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "championship"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ entries the bench does not have yet
def confirmed(m, c, wait: int = WAIT) -> np.ndarray:
    """The signal of bar j moves to bar j + wait if that bar closed above the close of j."""
    out = np.zeros(m.shape, bool)
    with np.errstate(invalid="ignore"):
        out[wait:] = m[:-wait] & (np.asarray(c)[wait:] > np.asarray(c)[:-wait])
    return out


def quiet(D: dict) -> np.ndarray:
    """Fourth fifth by the last day and second fifth by 60 days, bought at the open of a day."""
    import quiet_riser as Q
    o, n, out = np.asarray(D["o"], float), len(D["o"]), np.zeros(D["ok"].shape, bool)
    for e in range(60 * BPD, n, BPD):
        c = np.flatnonzero(D["ok"][e - 1] & (D["last"][e - 1] > e))
        if len(c) < Q.MIN_COINS:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            same = lambda k: np.where(D["last"][e - k, c] == D["last"][e - 1, c], np.log(o[e, c] / o[e - k, c]), np.nan)      # noqa: E731
            g = [Q.fifth(np.zeros(len(c)), same(k * BPD)) for k in (1, 60)]
        out[e - 1, c[Q.rule(*g)]] = True
    return out


def crash(D: dict) -> np.ndarray:
    """All eligible coins of a 4h bar in which at least half of them (50 or more) lost 10%."""
    c, out = np.asarray(D["c"], float), np.zeros(D["ok"].shape, bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.log(c[1:] / c[:-1])
    k = np.isfinite(r) & D["ok"][1:]
    n = k.sum(1)
    hit = (n >= 50) & (2 * (np.where(k, r, 0) <= -.10).sum(1) >= n)
    out[1:][hit] = D["ok"][1:][hit]
    return out


def pieces(sym: str) -> list:
    """The stretches of one pair exactly as the bench cuts them, so that a fair history is the same one."""
    import experiment_p6_newdata as X
    b = X.own_bars(sym)
    if not len(b["t"]):
        return []
    k = (b["t"] >= T.ms(T.START)) & (b["t"] < T.ms(E.END))
    return [g for g in (T.mend({x: v[k] for x, v in b.items()}) if k.any() else []) if len(g["t"]) >= 100 * BPD]


def turnover(bars: dict, names) -> np.ndarray:
    q = np.full((E.N, len(names)), np.nan, np.float32)
    for c, s in enumerate(names):
        for g in bars.get(str(s), []):
            q[((g["t"] - T.ms(T.START)) // P.BAR_MS).astype(int), c] = g["q"]
    return q


def gpt(bars: dict, world: int) -> dict:
    """{entry: [(signal bar, pair)]} of GPT's four models."""
    import gpt_models as G
    import p6_depth as PD
    ck, X, _, opens = G.collect(bars, world)
    S, names, zero = G.streams(ck, X, opens, PD.Market(opens)), sorted(bars), T.ms(T.START)
    return {n: [(int((t - zero) // P.BAR_MS) - 1, names[c]) for t, c in zip(S[k]["t"].astype(np.int64).tolist(), S[k]["coin"].astype(int).tolist())] for n, k in GPT.items()}


def rel(D: dict, q) -> np.ndarray:
    """The ten best liquid coins of every day by the single coin model; a pair's stretches are separate columns."""
    import regime_cascade as R
    o, out = np.asarray(D["o"], float)[::BPD], np.zeros(D["ok"].shape, bool)
    last = D["last"][::BPD]
    turn = np.nansum(q.reshape(-1, BPD, q.shape[1]), 1)
    turn = np.vstack([np.full((1, q.shape[1]), np.nan), turn[:-1]])
    col = [(c, v) for c in range(o.shape[1]) for v in np.unique(last[last[:, c] > 0, c])]
    pad = np.full((R._day(T.START), len(col)), np.nan)
    p = np.vstack([pad, np.column_stack([np.where(last[:, c] == v, o[:, c], np.nan) for c, v in col])])
    t = np.vstack([pad, np.column_stack([np.where((last[:, c] == v) & (np.r_[0, last[:-1, c]] == v), turn[:, c], np.nan) for c, v in col])])
    Z = R.prepare(p, t)
    for d, k, _ in R.picks(Z, np.ones(len(col), bool), YEARS):
        j = (d - len(pad)) * BPD - 1
        out[j, [col[i][0] for i in k]] = True
    return out & D["ok"]


def entries(D: dict, more: dict, q) -> dict:
    span = (np.arange(E.N) >= E.at(f"{YEARS[0]}-01-01"))[:, None] & D["ok"]
    at = {n: i for i, n in enumerate(D["names"].tolist())}
    out = {k: E.mask(D, k) for k in ("START", "BAG", "MONEY", "BOTH", "P6", "A", "D", "H20", "H48", "UNION")}
    out["STRICT"] = E.mask(D, "START", .75)
    with np.errstate(invalid="ignore"):
        out["AGREE"], out["META"] = out["START"] & (D["S_AGREE"] >= 4), out["START"] & (D["S_META"] > 0)
    out["P6C"] = confirmed(out["P6"], D["c"]) & span
    for n in GPT:
        m = np.zeros(span.shape, bool)
        for j, s in more[n]:
            if 0 <= j < E.N and s in at:
                m[j, at[s]] = True
        out[n] = m & span
    out["REL"], out["QUIET"] = rel(D, q) & span, quiet(D) & span
    return {n: out[n] for n in ENTRIES}


# ------------------------------------------------------------------ one pair of rules
def sale(D: dict, j: int, c: int, name: str) -> list:
    if name in DAYS:
        return [min(j + 1 + DAYS[name] * BPD, int(D["last"][j, c]) - 1)]
    if name in TRAIL:
        return [E.trail(E.view(D, j + 1, c), j + 1, TRAIL[name])]
    return E.sale(D, j, c, name)


def ordinary(D: dict, e: int, x: int) -> float:
    """All eligible coins of the same bar bought at the open of e and sold at the open of x, same cost, %."""
    w = np.flatnonzero(D["ok"][e - 1])
    return 100 * float((D["px"][np.minimum(x, D["last"][e - 1, w] - 1), w] / D["px"][e, w]).mean() * P.KEEP - 1)


def play(D: dict, m, name: str, cache: dict) -> dict:
    """One line per leg; a coin held by this very pair of rules is not bought again."""
    free, out = np.zeros(m.shape[1], int), []
    for j, c in zip(*np.nonzero(m)):
        j, c = int(j), int(c)
        if j < free[c]:
            continue
        X = cache.get((name, j, c))
        if X is None:
            X = cache[name, j, c] = [max(x, j + 1) for x in sale(D, j, c, name)]
        free[c] = max(X)
        for x in X:
            b = cache.get((j, x))
            if b is None:
                b = cache[j, x] = ordinary(D, j + 1, x)
            net = 100 * (float(D["px"][x, c]) / float(D["px"][j + 1, c]) * P.KEEP - 1)
            out.append((j, c, j + 1, x, 1 / len(X), net, net - b))
    k = ("j", "c", "e", "x", "w", "net", "excess")
    return {q: np.array(v) for q, v in zip(k, zip(*out))} if out else {q: np.zeros(0) for q in k}


def without_best(v, share: float = .01) -> float:
    return float(np.sort(v)[:len(v) - max(1, round(share * len(v)))].mean())


def books(D: dict, t: dict) -> dict:
    rnd = (t["j"] * 1_000_003 + t["c"] * 7_919) % 99_991 + 1.
    out = {}
    for y in YEARS:
        k = D["year"][t["j"]] == y
        b = E.book(t["e"][k], t["c"][k], t["x"][k], rnd[k], D["px"], D["mlog"], E.at(f"{y}-01-01"), E.at(f"{y + 1}-01-01"), SLOTS, part=t["w"][k])
        out[y] = {q: round(v, 4) for q, v in b.items()}
    return out


def card(D: dict, t: dict, full: bool) -> dict:
    j = t["j"][np.r_[True, (np.diff(t["j"]) != 0) | (np.diff(t["c"]) != 0)]]
    c = t["c"][np.r_[True, (np.diff(t["j"]) != 0) | (np.diff(t["c"]) != 0)]]
    net, ex, y, m = E.whole(t, "net"), E.whole(t, "excess"), D["year"][j], D["month"][j] - (YEARS[0] - 1970) * 12
    B = books(D, t)
    adv = {v: b["growth"] - b["market"] for v, b in B.items()}
    out = {"n": len(j), "least": int(min((y == v).sum() for v in YEARS)), "net": float(net.mean()), "excess": float(ex.mean()), "cut": without_best(ex) if len(ex) > 1 else -99.,
           "sum": np.bincount(m, ex, 12 * len(YEARS)).tolist(), "count": np.bincount(m, minlength=12 * len(YEARS)).tolist(), "adv": adv}
    if full:
        e = D["early"][j, c]
        room = [100 * (float(np.max(D["c"][a + 1:max(a + 2, min(a + 1 + E.REACH, int(D["last"][a, b]))), b])) / float(D["px"][a + 1, b]) - 1) for a, b in zip(j, c)]
        out.update(a_day=len(j) / ((E.N - E.at(f"{YEARS[0]}-01-01")) / BPD), median=float(np.median(net)), won=100 * float((net > 0).mean()), early=100 * float(np.nanmean(e)),
                   kept=100 * float(net.sum() / np.sum(room)), days=float(((t["x"] - t["e"]) * t["w"]).sum() / t["w"].sum() / BPD), books=B,
                   net_years={v: float(net[y == v].mean()) for v in YEARS if (y == v).any()}, excess_years={v: float(ex[y == v].mean()) for v in YEARS if (y == v).any()})
    return out


def beside(D: dict, start: dict, cache: dict) -> dict:
    """Random coins at START's bars, and the crash basket."""
    rng, R = np.random.default_rng(1228), []
    j, n = np.unique(start["j"], return_counts=True)
    for _ in range(RANDOM):
        m = np.zeros(D["ok"].shape, bool)
        for a, k in zip(j, n):
            m[a, rng.choice(np.flatnonzero(D["ok"][a]), k, replace=False)] = True
        R.append(card(D, play(D, m, "B", cache), True))
    mean = lambda q: float(np.mean([r[q] for r in R]))             # noqa: E731
    out = {"RANDOM|B": {**{q: mean(q) for q in ("n", "net", "excess", "cut", "median", "won", "early", "kept", "days")}, "book": float(np.mean([list(r["adv"].values()) for r in R]))}}
    m = crash(D) & (np.arange(E.N) >= E.at(f"{YEARS[0]}-01-01"))[:, None]
    t = play(D, m, "H24", cache)
    if len(t["j"]):
        u = np.unique(t["j"])
        v = np.array([t["net"][t["j"] == a].mean() for a in u])
        out["CRASH|H24"] = {"events": len(u), "net": float(v.mean()), "median": float(np.median(v)), "won": 100 * float((v > 0).mean()), "worst": float(v.min()),
                            "years": {int(y): [int((D["year"][u] == y).sum()), float(v[D["year"][u] == y].mean())] for y in np.unique(D["year"][u])}}
    return out


def world(w: int) -> None:
    f = folder() / f"w{w}.json"
    if f.exists():
        return
    import experiment_p6_newdata as X
    t0, names = time.time(), sorted(X.own_pairs())
    bars = {s: g for s, g in ((s, pieces(s)) for s in names) if g}
    more = gpt(bars, w)
    print("world", w, "gpt models", {k: len(v) for k, v in more.items()}, round(time.time() - t0), "s", flush=True)
    core = json.loads((HERE.parent / "files/watchlist.json").read_text(encoding="utf-8"))
    order = core + sorted(set(names) - set(core))
    q = turnover(bars, order)
    del bars
    D = E.unpack(E.make(w))
    if D["names"].tolist() != order:
        raise SystemExit("the order of the pairs differs")
    M, out, cache = entries(D, more, q), {}, {}
    print("signals", {k: int(v.sum()) for k, v in M.items()}, round(time.time() - t0), "s", flush=True)
    for x in EXITS:
        for n, m in M.items():
            t = play(D, m, x, cache)
            if len(t["j"]):
                out[f"{n}|{x}"] = card(D, t, w == 0)
            if w == 0 and f"{n}|{x}" == LIVE:
                start = t
        cache = {k: v for k, v in cache.items() if len(k) == 2}     # the market of the same moments is shared, sales are not
        print(" ", x, round(time.time() - t0), "s", flush=True)
    f.write_text(json.dumps({"pairs": out, "beside": beside(D, start, cache) if w == 0 else {}}), encoding="utf-8")
    print("world", w, "done", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------ judgement
def draws(S, K, boot: int = DRAWS, seed: int = 1228) -> np.ndarray:
    """Mean of every pair in every draw of whole months: draws x pairs."""
    n = S.shape[1]
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), boot).astype(float)
    return w @ S.T / np.maximum(w @ K.T, 1e-9)


def best_share(S, K) -> np.ndarray:
    z = draws(np.asarray(S, float), np.asarray(K, float))
    return np.bincount(z.argmax(1), minlength=z.shape[1]) / len(z)


def zscores(S, K, live: int) -> tuple:
    z = draws(S, K)
    d = z - z[:, [live]]
    g = S.sum(1) / np.maximum(K.sum(1), 1e-9)
    return g - g[live], d.std(0), (d > 0).mean(0), np.percentile(d, [10, 90], axis=0).T


def left_out(S, K, year, live: int, ok) -> dict:
    """The best z of three years, judged on the fourth."""
    chosen, gain = {}, {}
    for y in np.unique(year):
        k = year != y
        g, sd, _, _ = zscores(S[:, k], K[:, k], live)
        z = np.where(ok & (sd > 0), g / np.where(sd > 0, sd, 1), -np.inf)
        i = int(z.argmax())
        m = lambda q: S[q, ~k].sum() / max(K[q, ~k].sum(), 1e-9)   # noqa: B023,E731
        chosen[int(y)], gain[int(y)] = i, float(m(i) - m(live))
    return {"chosen": chosen, "gain": gain, "mean": float(np.mean(list(gain.values())))}


def wins(r: dict, fair_best: list, left: float) -> bool:
    three = lambda v: sum(x > 0 for x in v.values()) >= 3          # noqa: E731
    return bool(r["eligible"] and r["p"] >= LEVEL and three(r["years"]) and r["net"] > 0 and r["cut"] >= r["cut_live"] and r["book"] > 0 and three(r["book_years"])
                and r["least"] >= LEAST and sum(r["z"] > v for v in fair_best) >= 4 and left > 0)


def table(R: dict) -> tuple:
    names = list(R)
    live = names.index(LIVE)
    S, K = (np.array([R[n][q] for n in names], float) for q in ("sum", "count"))
    g, sd, p, lim = zscores(S, K, live)
    year = np.repeat(YEARS, 12)
    by = np.array([[S[:, year == y].sum(1) / np.maximum(K[:, year == y].sum(1), 1e-9)] for y in YEARS])[:, 0]
    adv = lambda n: {int(y): v for y, v in R[n]["adv"].items()}    # noqa: E731
    base, out = adv(LIVE), {}
    for i, n in enumerate(names):
        d = {y: adv(n)[y] - base[y] for y in YEARS}
        out[n] = {"gain": float(g[i]), "p": float(p[i]), "80": lim[i].round(2).tolist(), "z": float(g[i] / sd[i]) if sd[i] > 0 else 0., "years": {y: round(float(by[a, i] - by[a, live]), 2) for a, y in enumerate(YEARS)},
                  "net": R[n]["net"], "cut": R[n]["cut"], "cut_live": R[LIVE]["cut"], "book": float(np.mean(list(d.values()))), "book_years": {y: round(v, 3) for y, v in d.items()},
                  "least": R[n]["least"], "eligible": n != LIVE and n.split("|")[0] not in LOST}
    return out, S, K, year, live


def judge() -> None:
    import provenance as PV
    Z = {w: json.loads((folder() / f"w{w}.json").read_text(encoding="utf-8")) for w in (0, *WORLDS)}
    A, S, K, year, live = table(Z[0]["pairs"])
    names = list(A)
    best = []
    for w in WORLDS:
        t = table(Z[w]["pairs"])[0]
        n = max((k for k in t if t[k]["eligible"] and t[k]["least"] >= LEAST), key=lambda k: t[k]["z"])
        best.append({"world": w, "pair": n, "z": t[n]["z"], "gain": t[n]["gain"]})
    ok = np.array([A[n]["eligible"] and A[n]["least"] >= LEAST for n in names])
    left = left_out(S, K, year, live, ok)
    left["chosen"] = {y: names[i] for y, i in left["chosen"].items()}
    for n in names:
        A[n]["above"], A[n]["wins"] = sum(A[n]["z"] > b["z"] for b in best), wins(A[n], [b["z"] for b in best], left["mean"])
    champ = max((n for n in names if A[n]["wins"]), key=lambda n: A[n]["z"], default=None)
    play_ = np.flatnonzero(ok | (np.arange(len(names)) == live))
    share = best_share(S[play_], K[play_])
    out = {"verdict": f"{champ} DETHRONES" if champ else "NOT_BEATEN", "pairs": len(names), "eligible": int(ok.sum()),
           "better_at_80": int(sum(A[n]["p"] >= LEVEL for n in names if n != LIVE)), "worse_at_80": int(sum(A[n]["p"] <= 1 - LEVEL for n in names if n != LIVE)),
           "chance_live_is_best": float(share[play_.tolist().index(live)]), "most_often_best": [[names[play_[i]], round(float(share[i]), 3)] for i in np.argsort(-share)[:8]],
           "fair_best": best, "left_one_out": left, "beside": Z[0]["beside"], "against_live": A,
           "cards": {n: {k: v for k, v in r.items() if k not in ("sum", "count")} for n, r in Z[0]["pairs"].items()}}
    (T.RES / "CHAMPIONSHIP.json").write_text(json.dumps({"spec": "championship-1228-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("against_live", "cards")}, indent=1))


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
