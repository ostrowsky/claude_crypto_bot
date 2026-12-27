"""The two trend models trained on every coin of the archive (trend-wide-training-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 trend_wide.py build 0|1001..1005   rows of the coins outside the list
                                              trend_wide.py judge | fair
Writes trader/runtime/trend_wide/ and docs/audit/results/TREND_WIDE*.json.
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
import trend_picker_2026 as T26   # noqa: E402

P, YEARS, END, TURNOVER = T.P, tuple(range(2020, 2027)), "2026-12-26", 1e6
WORLDS = tuple(range(1001, 1006))


# ------------------------------------------------------------------ rows of the outside coins
def folder() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "trend_wide"
    d.mkdir(exist_ok=True)
    return d


def outside() -> list:
    import experiment_p6_newdata as E
    return sorted(set(E.own_pairs()) - set(T26.coins()))


def _rows(a):
    import experiment_p6_newdata as E
    sym, world = a
    b = E.own_bars(sym)
    if not len(b["t"]) or (sym.endswith("BUSDT") and b["t"][0] >= T.ms("2026-01-01")):
        return None
    parts, last = T26._coin((sym, END, world)), int(b["t"][-1])
    if not parts:
        return None
    turn = T._roll(b["q"], 20 * P.BPD, np.mean) * P.BPD
    out = []
    for i0, x, early, _, net, stop, _ in parts:
        k = np.flatnonzero(np.isfinite(net))
        at = np.searchsorted(b["t"], T.ms(T.START) + (i0 + k) * P.BAR_MS, side="right") - 1
        out.append(((i0 + k).astype(np.int32), x[k], early[k], net[k], stop[k], turn[at].astype(np.float32)))
    return [np.concatenate(v) for v in zip(*out)] + [last]


def build(world: int) -> None:
    names, got, last = outside(), [], []
    with Pool(4) as p:
        for c, r in enumerate(p.imap(_rows, [(s, world) for s in names], 4)):
            if r:
                got.append((np.full(len(r[0]), c, np.int16), *r[:-1]))
            last.append(r[-1] if r else 0)
            if c % 50 == 0:
                print(c, names[c], flush=True)
    coin, bar, X, early, net, stop, turn = (np.concatenate(v) for v in zip(*got))
    np.savez(folder() / f"rows{world}.npz", coin=coin, bar=bar, X=X, early=early, net=net, stop=stop, turn=turn, names=np.array(names), last=np.array(last))
    print("world", world, "coins", len(got), "rows", len(bar))


# ------------------------------------------------------------------ training rows
def market_lines(X: np.ndarray) -> dict:
    """Market features of every bar, read from any coin of the dense table that has them."""
    out = {}
    for k in ("breadth", "med1", "med7", "btc1", "btc7", "btc30"):
        out[k] = X[:, 0, len(T.OWN) + T.MARKET.index(k)]
    return out


def with_market(x: np.ndarray, bar: np.ndarray, m: dict) -> np.ndarray:
    d = {k: v[bar] for k, v in m.items()}
    d["rel1"], d["rel7"] = x[:, T.OWN.index("r1")] - d["med1"], x[:, T.OWN.index("r7")] - d["med7"]
    return np.column_stack([x, *[d[k] for k in T.MARKET]]).astype(np.float32)


def minus_bar(bar: np.ndarray, net: np.ndarray, n: int) -> np.ndarray:
    v = np.clip(net.astype(float), -T.CLIP, T.CLIP)
    k = np.isfinite(v)
    s, m = np.bincount(bar[k], v[k], n), np.bincount(bar[k], minlength=n)
    return v - (s / np.maximum(m, 1))[bar]


def train_rows(bar: np.ndarray, year: int) -> np.ndarray:
    return T.train_mask(T.ms(T.START) + bar.astype(np.int64) * P.BAR_MS, year) & (bar % 3 == 0)


def load(world: int):
    D = T.load("look2026" if not world else f"look2026_fair{world - 1001}")
    with np.load(folder() / f"rows{world}.npz") as z:
        O = {k: z[k] for k in z.files}
    k = O["bar"] < len(D["net"])
    O.update({q: O[q][k] for q in ("coin", "bar", "X", "early", "net", "stop", "turn")})
    O["X"] = with_market(O["X"], O["bar"], market_lines(D["X"]))
    b, c = np.nonzero(np.isfinite(D["net"]))
    k = b % 3 == 0
    b, c = b[k], c[k]
    return D, O, {"bar": b, "X": D["X"][b, c], "early": D["early"][b, c], "net": D["net"][b, c]}


def fit(arm: str, X, y):
    from catboost import CatBoostClassifier, CatBoostRegressor
    m = (CatBoostClassifier if arm == "START" else CatBoostRegressor)(iterations=300, depth=4, learning_rate=.05, random_seed=42,
                                                                   verbose=0, allow_writing_files=False, thread_count=6)
    return m.fit(X, y.astype(int) if arm == "START" else y)


def predict(arm: str, m, X) -> np.ndarray:
    return m.predict_proba(X)[:, 1] if arm == "START" else m.predict(X)


# ------------------------------------------------------------------ signals
def pick(S, floor, stop, a: int) -> list:
    T.CAP = 10 ** 9
    return [(j + a, c) for j, c in T.pick(S, floor, np.where(stop >= 0, stop - a, -1))]


def signals(world: int, arm: str, other: bool):
    """Signals of the narrow and the wide model on the 93 coins; with `other` also of the narrow model on the outside coins."""
    D, O, own = load(world)
    n = len(D["net"])
    k3 = O["bar"] % 3 == 0
    far = {q: O[q][k3] for q in ("bar", "X", "early", "net")}
    bar = np.r_[own["bar"], far["bar"]]
    if arm == "START":
        y_n, y_w = own["early"], np.r_[own["early"], far["early"]]
    else:
        y_n, y_w = minus_bar(own["bar"], own["net"], n), minus_bar(bar, np.r_[own["net"], far["net"]], n)
    X, m0 = np.concatenate([own["X"], far["X"]]), len(own["bar"])
    del far, own["X"]
    out, size = {"narrow": [], "wide": [], "outside": []}, {}
    if other:
        liquid = O["turn"] >= TURNOVER
        Z = {q: np.full((n, len(O["names"])), np.nan, np.float32) for q in ("net", "early")}
        Z["stop"] = np.full((n, len(O["names"])), -1, np.int32)
        for q in Z:
            Z[q][O["bar"][liquid], O["coin"][liquid]] = O[q][liquid]
    for y in YEARS:
        a, b = (min(int((T.ms(q) - T.ms(T.START)) // P.BAR_MS), n) for q in (f"{y}-01-01", f"{y + 1}-01-01"))
        a -= T.FLOOR_DAYS * P.BPD
        g = np.isfinite(D["net"][a:b])
        floor = {}
        for name, Y in (("narrow", y_n), ("wide", y_w)):
            k = train_rows(bar[:len(Y)], y) & np.isfinite(Y)
            size[f"{name} {y}"] = int(k.sum())
            m = fit(arm, X[:len(Y)][k], Y[k])
            S = np.full(g.shape, np.nan)
            S[g] = predict(arm, m, D["X"][a:b][g])
            floor[name] = T.floors(S)
            out[name] += pick(S, floor[name], D["stop"][a:b], a)
            if other and name == "narrow":
                r = np.flatnonzero(liquid & (O["bar"] >= a) & (O["bar"] < b))
                S = np.full((b - a, len(O["names"])), np.nan)
                S[O["bar"][r] - a, O["coin"][r]] = predict(arm, m, O["X"][r])
                out["outside"] += pick(S, floor[name], Z["stop"][a:b], a)
        print(world, arm, y, {q: len(v) for q, v in out.items()}, flush=True)
    return D, out, size, (Z, O["names"], O["last"]) if other else None


# ------------------------------------------------------------------ judgement
def months(j) -> np.ndarray:
    return (T.ms(T.START) + np.asarray(j, np.int64) * P.BAR_MS).astype("datetime64[ms]").astype("datetime64[M]").astype(int)


def pair_draws(d1, m1, d2, m2, boot: int = 20_000) -> np.ndarray:
    """Difference of the two means per trade over the same draws of months."""
    u = np.unique(np.r_[m1, m2])
    f = lambda d, m: (np.bincount(np.searchsorted(u, m), d, len(u)), np.bincount(np.searchsorted(u, m), minlength=len(u)))      # noqa: E731
    (s1, n1), (s2, n2) = f(d1, m1), f(d2, m2)
    w = np.random.default_rng(1227).integers(0, len(u), (boot, len(u)))
    return s1[w].sum(1) / np.maximum(n1[w].sum(1), 1) - s2[w].sum(1) / np.maximum(n2[w].sum(1), 1)


def summary(V: dict, picks: list) -> dict:
    j, c = np.array(picks).T
    net, d, mo = V["net"][j, c].astype(float), T.against(V["net"], picks).astype(float), months(j)
    early, y, z = V["early"][j, c], mo // 12 + 1970, T.draws(d, mo)
    cut = np.sort(d)[:len(d) - max(1, len(d) // 100)]
    return {"n": len(j), "net": float(net.mean()), "median": float(np.median(net)), "won": float((net > 0).mean()), "money": float(d.mean()),
            "money_80": np.percentile(z, [10, 90]).round(2).tolist(), "p": float((z > 0).mean()), "without_best_1pct": float(cut.mean()),
            "money_2024_26": float(d[y >= 2024].mean()), "p_2024_26": float((T.draws(d[y >= 2024], mo[y >= 2024]) > 0).mean()),
            "early": 100 * float(np.nanmean(early)), "years": {int(u): [int((y == u).sum()), round(float(net[y == u].mean()), 2), round(float(d[y == u].mean()), 2)] for u in np.unique(y)}}


def compare(D: dict, narrow: list, wide: list) -> dict:
    a, b = summary(D, wide), summary(D, narrow)
    d = [(T.against(D["net"], p).astype(float), months([q[0] for q in p])) for p in (wide, narrow)]
    z = pair_draws(*d[0], *d[1])
    return {"narrow": b, "wide": a, "diff": a["money"] - b["money"], "diff_80": np.percentile(z, [10, 90]).round(2).tolist(), "p_diff": float((z > 0).mean()),
            "p_wide": a["p"], "years_better": sum(a["years"].get(y, [0, 0, -99])[2] > b["years"].get(y, [0, 0, -99])[2] for y in YEARS),
            "net_diff": a["net"] - b["net"], "early_diff": a["early"] - b["early"], "common": len(set(narrow) & set(wide))}


def wide_wins(r: dict) -> bool:
    return r["p_diff"] >= T.LEVEL and r["p_wide"] >= T.LEVEL and r["years_better"] >= 4 and r["net_diff"] >= 0 and r["early_diff"] >= -2


def save(name: str, out: dict) -> None:
    import provenance as PV
    (T.RES / f"{name}.json").write_text(json.dumps({"spec": "trend-wide-training-1227-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def judge() -> None:
    out = {}
    for arm in T.ARMS:
        D, s, size, (Z, names, last) = signals(0, arm, True)
        r = compare(D, s["narrow"], s["wide"])
        o, dead = summary(Z, s["outside"]), last < T.ms("2026-11-01")
        parts = {k: [q for q in s["outside"] if dead[q[1]] == v] for k, v in (("delisted", True), ("traded", False))}
        o["parts"] = {k: {"n": len(v), "net": float(np.mean([Z["net"][q] for q in v])), "money": float(np.mean(T.against(Z["net"], v)))} for k, v in parts.items() if v}
        o["holds"] = o["p"] >= T.LEVEL and sum(v[2] > 0 for v in o["years"].values()) >= 4
        out[arm] = {**r, "next": "fair histories" if wide_wins(r) else "NARROW", "outside": o, "training_rows": size}
    save("TREND_WIDE", out)


def fair() -> None:
    real, out = json.loads((T.RES / "TREND_WIDE.json").read_text(encoding="utf-8")), {}
    for arm in T.ARMS:
        if real[arm]["next"] != "fair histories":
            continue
        d = []
        for w in WORLDS:
            D, s, _, _ = signals(w, arm, False)
            d.append(compare(D, s["narrow"], s["wide"])["diff"])
        above = sum(real[arm]["diff"] > x for x in d)
        out[arm] = {"real": real[arm]["diff"], "fair": d, "above": above, "verdict": "WIDE" if above >= 4 else "NARROW"}
    save("TREND_WIDE_FAIR", out)


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 2 and a[0] == "build" and int(a[1]) in (0, *WORLDS):
        build(int(a[1]))
    elif a in (["judge"], ["fair"]):
        PV.require_clean()
        judge() if a == ["judge"] else fair()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
