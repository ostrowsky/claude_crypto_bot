"""Market regime -> its own model of coin choice (regime-cascade-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 regime_cascade.py run | look
Reads the 15m archive; writes docs/audit/results/REGIME_CASCADE.json (run, nothing after 2023) and COIN_MODEL_LOOK.json (look, 2024-25, once).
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

import predict_map as M           # noqa: E402

HOLD, YEARS, WORLDS, SHIFTS, LEVEL = 7, (2020, 2021, 2022, 2023), 50, 100, .80
BREAK, CLIP, PENALTY, MIN_DAYS, COST, GROUPS = 3, 30., .01, 60, .30, 5
NAMES = {0: "calm fall", 1: "stormy fall", 2: "calm rise", 3: "stormy rise"}
D0 = M.ms(M.FIRST) // M.DAY


def _day(d: str) -> int:
    return M.ms(d) // M.DAY - D0


# ------------------------------------------------------------------ the archive
def joined(b: dict, world: int, end: str = M.END) -> tuple:
    """(price at the start of the day, turnover of the previous day) of one pair. Only a break longer than BREAK days starts a
    new column: a stop of the whole exchange cuts nothing. In a random history the jump over a break gets a random sign too."""
    import gpt_models as G
    days = M.ms(end) // M.DAY - D0
    parts = np.split(np.arange(len(b["t"])), np.flatnonzero(np.diff(b["t"]) > BREAK * M.DAY) + 1) if len(b["t"]) else []
    p, q = np.full((days, len(parts)), np.nan), np.full((days, len(parts)), np.nan)
    for i, k in enumerate(parts):
        x = G.shuffle({a: v[k] for a, v in b.items()}, world)
        d = (x["t"] // M.DAY - D0).astype(int)
        first = np.r_[True, np.diff(d) > 0]                        # on a day of a stop the first price is a few hours late
        p[d[first], i] = x["o"][first]
        u = d[first][d[first] + 1 < days]
        q[u + 1, i] = np.bincount(d, x["q"], days)[u]
    return p, q


def _bars(end: str = M.END) -> dict:
    """All 4h bars before 2024, also the short stretches between two stops, which gpt_models leaves out."""
    import pickle
    import experiment_p6_newdata as E
    f = E.DATA / "gpt_models" / f"bars_whole_before_{end[:4]}.pkl"
    if not f.exists():
        out = {}
        for s in E.own_pairs():
            b = E.own_bars(s)
            k = (b["t"] >= M.ms(M.FIRST)) & (b["t"] < M.ms(end))
            if k.sum() > 1:
                out[s] = {a: v[k] for a, v in b.items()}
        f.write_bytes(pickle.dumps(out))
    return pickle.loads(f.read_bytes())


# ------------------------------------------------------------------ regime
def regimes(p, q) -> np.ndarray:
    """0..3 for every day, -1 while unknown. Row d uses prices up to the open of day d."""
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = np.vstack([np.full((1, p.shape[1]), np.nan), np.diff(np.log(p), axis=0)])
        r[~(M._windows(q, 30, np.mean) >= M.TURNOVER)] = np.nan
        m = np.where(np.isfinite(r).sum(1) >= M.MIN_COINS, np.nanmean(r, 1), np.nan)
    up, sd = (M._windows(m[:, None], 30, f)[:, 0] for f in (np.sum, np.std))
    out = np.full(len(p), -1)
    for d in np.flatnonzero(np.isfinite(sd)):
        old = sd[:d][np.isfinite(sd[:d])]
        if len(old) >= 100:
            out[d] = 2 * (up[d] > 0) + (sd[d] > np.median(old))
    return out


# ------------------------------------------------------------------ models
def train_days(n: int, year: int) -> np.ndarray:
    d = np.arange(n)
    return (d >= _day(M.START)) & (d + HOLD < _day(f"{year}-01-01"))


def ranks(X, ok) -> np.ndarray:
    """Days x coins x 26: rank of the day in [-.5, .5] and its centred square; 0 without a value."""
    out = np.zeros(ok.shape + (2 * len(X),), np.float32)
    for j, x in enumerate(X):
        k = ok & np.isfinite(x)
        n = np.maximum(k.sum(1, keepdims=True), 1)
        r = (np.argsort(np.argsort(np.where(k, x, np.inf), 1, kind="stable"), 1) + .5) / n - .5
        out[:, :, j] = np.where(k, r, 0)
        out[:, :, len(X) + j] = np.where(k, r * r - 1 / 12, 0)
    return out


def moments(F, y, ok) -> tuple:
    """X'X and X'y of every day, so that any set of days is a sum."""
    k = F.shape[2]
    A, b = np.zeros((len(F), k, k)), np.zeros((len(F), k))
    for d in np.flatnonzero(ok.any(1)):
        x = F[d, ok[d]].astype(float) / ok[d].sum() ** .5
        A[d], b[d] = x.T @ x, x.T @ (y[d, ok[d]] / ok[d].sum() ** .5)
    return A, b


def solve(A, b, days):
    a = A[days].sum(0)
    return np.linalg.solve(a + PENALTY * np.trace(a) / len(a) * np.eye(len(a)), b[days].sum(0))


def chosen(models: dict, regime: int):
    return models.get(regime, models["all"])


def choose(D: dict, regime) -> np.ndarray:
    """Advantage over the coins of the day of the best fifth, for every test day."""
    out = []
    for y in YEARS:
        k = train_days(len(regime), y) & D["use"]
        w = {"all": solve(D["A"], D["b"], k)}
        for g in range(4):
            if (k & (regime == g)).sum() >= MIN_DAYS:
                w[g] = solve(D["A"], D["b"], k & (regime == g))
        for d in D["test"][D["year"] == y]:
            j = np.flatnonzero(D["ok"][d])
            s = D["F"][d, j] @ chosen(w, int(regime[d]))
            top = j[np.argsort(-s, kind="stable")[:len(j) // GROUPS]]
            out.append(D["y"][d, top].mean())
    return np.array(out)


def prepare(p, q) -> dict:
    X, y = M.features(p, q), M.forward(p, HOLD)
    ok = (X[M.NAMES.index("turn30")] >= M.TURNOVER) & np.isfinite(y)
    ok[:_day(M.START)] = False
    ok &= ok.sum(1, keepdims=True) >= M.MIN_COINS
    use = ok.any(1)
    mean = np.where(use, np.where(ok, y, 0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)
    e = np.where(ok, y - mean[:, None], 0)
    F = ranks(X, ok)
    A, b = moments(F, np.clip(e, -CLIP, CLIP), ok)
    test = np.flatnonzero(use & (np.arange(len(p)) >= _day(f"{YEARS[0]}-01-01")))
    yr = ((test + D0).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970)
    return {"F": F, "A": A, "b": b, "y": e, "ok": ok, "use": use, "mean": mean, "test": test, "year": yr, "X": X, "raw": y}


def history(p, q) -> dict:
    D, g = prepare(p, q), regimes(p, q)
    return {"D": D, "regime": g, "cascade": choose(D, g), "single": choose(D, np.full(len(g), -1))}


def shifted(z: dict, n: int) -> list:
    """Cascade minus single model with the calendar of regimes moved by a random number of days."""
    g, a = z["regime"], int(np.argmax(z["regime"] >= 0))
    out = []
    for s in np.random.default_rng(1230).choice(np.arange(60, len(g) - a - 60), n, replace=False):
        h = g.copy()
        h[a:] = np.roll(g[a:], int(s))
        out.append(float((choose(z["D"], h) - z["single"]).mean()))
    return out


# ------------------------------------------------------------------ does a strength of a regime repeat
def repeat(D: dict, g) -> dict:
    half, first, second, cells = _day("2021-01-01"), [], [], []
    for j, name in enumerate(M.NAMES):
        v = M.groups(D["X"][j], D["raw"], D["ok"])
        for r in range(4):
            k = (g == r) & np.isfinite(v[:, 0])
            d = np.arange(len(g))
            a, b = v[k & (d < half - HOLD)], v[k & (d >= half)]
            if min(len(a), len(b)) < MIN_DAYS:
                continue
            for c in range(GROUPS):
                first.append(a[:, c].mean()), second.append(b[:, c].mean()), cells.append((r, name, c + 1))
    a, b = np.array(first), np.array(second)
    rk = lambda x: np.argsort(np.argsort(x))                       # noqa: E731
    best = {}
    for r in sorted({c[0] for c in cells}):
        i = max((i for i, c in enumerate(cells) if c[0] == r), key=lambda i: a[i])
        best[NAMES[r]] = {"feature": cells[i][1], "group": cells[i][2], "in_2018_20": round(float(a[i]), 2), "in_2021_23": round(float(b[i]), 2)}
    return {"correlation": float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) else float("nan"), "best": best}


# ------------------------------------------------------------------ what a classifier would have to know
def break_even(y, cost: float = COST) -> float:
    """Share of right calls (the same for rises and falls) at which buying on "yes" earns zero after the cost."""
    v = np.asarray(y) - cost
    up, down = v[v > 0].sum(), -v[v <= 0].sum()
    return float(down / (up + down))


def market(D: dict, g) -> dict:
    t, yr = D["test"], D["year"]
    m, r = D["mean"][t], g[t]
    row = lambda k: {"days": int(k.sum()), "next_7_days": round(float(m[k].mean()), 2), "weeks_up": round(100 * float((m[k] > COST).mean())), "years": {y: round(float(m[k & (yr == y)].mean()), 2) for y in YEARS if (k & (yr == y)).any()}}      # noqa: E731
    return {"by_regime": {NAMES[x]: row(r == x) for x in range(4) if (r == x).any()}, "all": row(np.ones(len(m), bool)),
            "known_future_net": round(float(np.mean(m[m > COST] - COST)), 2), "break_even_share": round(break_even(m), 3),
            "same_regime_after_7_days": round(float((g[t][:-7] == g[t][7:]).mean()), 2)}


# ------------------------------------------------------------------ study
def _world(w: int) -> dict:
    z = [joined(v, w) for v in _bars().values()]
    h = history(np.column_stack([a for a, _ in z]), np.column_stack([b for _, b in z]))
    r = {"cascade": float(h["cascade"].mean()), "single": float(h["single"].mean()), "repeat": repeat(h["D"], h["regime"])["correlation"]}
    if w:
        return r
    D = h["D"]
    return {**r, "series": (h["cascade"], h["single"], D["mean"][D["test"]], D["test"] + D0, D["year"]), "shifted": shifted(h, SHIFTS), "repeat_full": repeat(D, h["regime"]), "market": market(D, h["regime"]),
            "regime_test": h["regime"][D["test"]]}


def decide(r: dict) -> dict:
    a = r["p_cascade"] >= LEVEL and r["above_fair"] >= LEVEL and r["years_up"] >= 3 and r["cascade"] > COST
    b = r["p_difference"] >= LEVEL and r["above_shifted"] >= LEVEL and r["difference"] > 0
    return {"A_cascade_chooses_coins": bool(a), "B_regimes_help": bool(b), "verdict": "ASK_FOR_THE_LOOK" if a and b else "SINGLE_MODEL" if a else "CLOSED"}


def study() -> dict:
    import p6_core as P
    import wide_hold as W
    _bars()
    with Pool(4) as p:
        z = p.apply(_world, (0,))
        print("real", z["cascade"], z["single"], z["repeat"], flush=True)
        fair = []
        for r in p.imap(_world, range(1001, 1001 + WORLDS)):
            fair.append(r)
            if len(fair) % 10 == 0:
                print(len(fair), flush=True)
    c, s, m, t, yr = z["series"]
    month = P.months(t * M.DAY)
    q = lambda v: (lambda d: ([round(float(x), 3) for x in np.percentile(d, [10, 90])], float((d > 0).mean())))(W.draws(v, month))      # noqa: E731
    g = z["regime_test"]
    years = lambda v: {y: round(float(v[yr == y].mean()), 2) for y in YEARS}      # noqa: E731
    r = {"test_days": len(c), "cascade": float(c.mean()), "cascade_80": q(c)[0], "p_cascade": q(c)[1], "years": years(c), "years_up": sum(v > 0 for v in years(c).values()),
         "single": float(s.mean()), "single_80": q(s)[0], "p_single": q(s)[1], "single_years": years(s), "difference": float((c - s).mean()), "difference_80": q(c - s)[0], "p_difference": q(c - s)[1], "difference_years": years(c - s),
         "above_fair": float(np.mean([c.mean() > f["cascade"] for f in fair])), "single_above_fair": float(np.mean([s.mean() > f["single"] for f in fair])),
         "above_shifted": float(np.mean((c - s).mean() > np.array(z["shifted"]))), "shifted_10_50_90": [float(v) for v in np.percentile(z["shifted"], [10, 50, 90])],
         "net": float((c + m).mean() - COST), "net_80": q(c + m - COST)[0], "net_all_coins": float(m.mean() - COST), "net_years": years(c + m - COST),
         "by_regime": {NAMES[x]: {"days": int((g == x).sum()), "cascade": round(float(c[g == x].mean()), 2), "single": round(float(s[g == x].mean()), 2)} for x in range(4) if (g == x).any()},
         "repeat": z["repeat_full"], "repeat_above_fair": float(np.mean([z["repeat"] > f["repeat"] for f in fair])), "market": z["market"], "fair": fair}
    return {**r, **decide(r)}


# ------------------------------------------------------------------ the look at 2024-25 (section 7)
LOOK_YEARS, LOOK_END, TOP = (2024, 2025), "2026-01-01", 10


def picks(D: dict, own, years=LOOK_YEARS, top: int = TOP) -> list:
    """(day, chosen columns, all columns of the list) for every day of the judged years."""
    out, n = [], len(D["use"])
    for y in years:
        w = solve(D["A"], D["b"], train_days(n, y) & D["use"])
        for d in range(_day(f"{y}-01-01"), min(_day(f"{y + 1}-01-01"), n)):
            j = np.flatnonzero(D["ok"][d] & own)
            if len(j) >= M.MIN_COINS:
                out.append((d, j[np.argsort(-(D["F"][d, j] @ w), kind="stable")[:top]], j))
    return out


def replaced(K: list) -> float:
    """Share of the chosen coins that are not among the chosen ones 7 days later."""
    s = {d: set(k.tolist()) for d, k, _ in K}
    return float(np.mean([1 - len(v & s[d + HOLD]) / len(v) for d, v in s.items() if d + HOLD in s]))


def _look_world(w: int):
    import trend_picker_2026 as Y
    names = set(Y.coins())
    z = [(s, joined(b, w, LOOK_END)) for s, b in _bars(LOOK_END).items()]
    p, q = (np.column_stack([a[i] for _, a in z]) for i in (0, 1))
    name = np.concatenate([[s] * a[0].shape[1] for s, a in z])
    D = prepare(p, q)
    K, raw = picks(D, np.isin(name, sorted(names))), D["raw"]
    adv = np.array([raw[d, k].mean() - raw[d, j].mean() for d, k, j in K])
    if w:
        return float(adv.mean())
    coin = {}
    for d, k, j in K:
        for c in k:
            coin[str(name[c])] = coin.get(str(name[c]), 0.) + (raw[d, c] - raw[d, j].mean()) / len(k) / len(K)
    return np.array([d + D0 for d, _, _ in K]), adv, np.array([raw[d, j].mean() for d, _, j in K]), replaced(K), coin, float(np.mean([len(j) for _, _, j in K]))


def judge_look(r: dict) -> dict:
    trial = r["p"] >= LEVEL and r["above_fair"] >= LEVEL and min(r["years"].values()) > 0 and r["net"] > 0 and r["without_5_coins"] > 0
    return {"TRIAL": bool(trial), "PAYS": bool(trial and r["after_replacement"] > 0)}


def look() -> dict:
    import p6_core as P
    import wide_hold as W
    _bars(LOOK_END)
    with Pool(4) as p:
        t, a, m, rep, coin, n = p.apply(_look_world, (0,))
        fair = p.map(_look_world, range(1001, 1001 + WORLDS))
    yr = t.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    month = P.months(t * M.DAY)
    z, zn = W.draws(a, month), W.draws(a + m - COST, month)
    years = lambda v: {int(y): float(v[yr == y].mean()) for y in LOOK_YEARS}      # noqa: E731
    o = sorted(coin.items(), key=lambda c: -c[1])
    r = {"days": len(a), "coins_a_day": n, "advantage": float(a.mean()), "advantage_80": [float(v) for v in np.percentile(z, [10, 90])], "p": float((z > 0).mean()), "years": years(a), "above_fair": float(np.mean(a.mean() > np.array(fair))),
         "net": float((a + m).mean() - COST), "net_80": [float(v) for v in np.percentile(zn, [10, 90])], "net_years": years(a + m - COST), "all_coins": float(m.mean()), "all_coins_years": years(m), "days_ahead": float((a > 0).mean()),
         "without_5_coins": float(a.mean() - sum(v for _, v in o[:5])), "best_coins": o[:5], "worst_coins": o[-5:], "replaced": rep, "after_replacement": float(a.mean() - COST * rep), "fair_10_50_90": [float(v) for v in np.percentile(fair, [10, 50, 90])]}
    return {**r, **judge_look(r)}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a == ["look"]:
        f = E.RES / "COIN_MODEL_LOOK.json"
        if f.exists():
            raise SystemExit("the look was already made: " + str(f))
        PV.require_clean()
        r = look()
        f.write_text(json.dumps({"spec": "regime-cascade-1227-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
        return 0
    if a != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    r = study()
    (E.RES / "REGIME_CASCADE.json").write_text(json.dumps({"spec": "regime-cascade-1227-spec.md", **r, "provenance": PV.block()}, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "fair"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
