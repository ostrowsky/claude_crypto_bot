"""Short, usual or long exit, chosen after the purchase (exit-choice-1228-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 exit_choice.py table 0|1001..1005   checks of all signals of one history
                                              exit_choice.py limit                what a perfect and an imperfect choice could give
                                              exit_choice.py judge                models, fair histories, books
Writes trader/runtime/exit_choice/ and docs/audit/results/EXIT_CHOICE*.json. Nothing after 2023 is read.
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

P, YEARS, CHECKS, CLIP = T.P, (2021, 2022, 2023), (1, 2, 3, 6), 30.
STATE = ("hours", "profit", "fall", "worst", "score", "crowd")


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "exit_choice"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ the checks
def state(s: dict, e: int, h: int) -> tuple:
    """Profit, fall from the peak and lowest point after h closed bars, in daily volatilities of the purchase."""
    q, px, sd = np.asarray(s["c"][e:e + h], float), float(s["o"][e]), float(s["sd"][e - 1])
    return float(np.log(q[-1] / px) / sd), float(np.log(max(q.max(), px) / q[-1]) / sd), float(np.log(min(q.min(), px) / px) / sd)


def table(world: int) -> None:
    import p6_features as F
    from experiment_p6_newdata import DATA
    D = E.rows(world)
    Z = E.scores(D)
    X, bar, coin = D.pop("X"), D["bar"], D["coin"]
    where = E._fill(np.full((E.N, len(D["names"])), -1, np.int32), bar, coin, np.arange(len(bar)))
    D = E.unpack({**D, **{f"S_{k}": v for k, v in Z["S"].items()}, **{f"F_{k}_{f}": v for (k, f), v in Z["F"].items()}})
    loose = E.mask(D, "START", 6.)
    sig = np.argwhere(loose)
    taken = np.zeros(loose.shape, bool)
    for q in E.take(E.mask(D, "START"), D["stop"]):
        taken[q] = True
    crowd = np.convolve(loose.sum(1), np.ones(P.BPD), "full")[:E.N]
    n = len(sig)
    row, own, at = np.full((n, 4), -1, np.int32), [], []
    out = np.full((n, 6, 2), np.nan)                               # B, SELL at the four checks, LONG: net and money
    x = np.zeros((n, 6), np.int32)
    for i, (j, c) in enumerate(sig.tolist()):
        e, xb, s = j + 1, int(D["stop"][j, c]), E.view(D, j + 1, c)
        xl, px = E.trail(s, e, 8.), D["px"][e, c]
        x[i] = [xb, *[min(e + h, xb) for h in CHECKS], xl]
        for m, z in enumerate(x[i].tolist()):
            if m and m < 5 and z == xb:
                out[i, m] = out[i, 0]
                continue
            v = float(D["net"][j, c]) if m == 0 else 100 * (D["px"][z, c] / px * P.KEEP - 1)
            out[i, m] = v, v - E.held(D, e, z)
        for m, h in enumerate(CHECKS):
            if xb > e + h and where[e + h - 1, c] >= 0:
                row[i, m] = len(own)
                own.append((4 * h, *state(s, e, h), D["S_START"][j, c], crowd[j]))
                at.append((where[e + h - 1, c], e + h, c))
    at = np.array(at)
    demand, fut = np.full((len(at), 6), np.nan, np.float32), np.full((len(at), 6), np.nan, np.float32)
    t = T.ms(T.START) + at[:, 1].astype(np.int64) * P.BAR_MS
    lo, perp = E.at("2021-12-01"), F.perps()
    for c in np.unique(at[:, 2]):
        k, name = np.flatnonzero(at[:, 2] == c), str(D["names"][c])
        z = F._npz(F.OUT / "taker" / f"{name}.npz")
        if z is not None:
            demand[k] = F.taker(z, t[k])
        k = k[at[k, 1] >= lo]
        if not world and len(k) and name in perp:
            m = F._join(F._npz(DATA / "metrics_um" / f"{perp[name]}.npz"), F._npz(F.OUT / "metrics_um" / f"{perp[name]}.npz"), ("oi", "top_pos", "ls_all", "taker"))
            fut[k] = F.futures(m, F._npz(F.OUT / "funding" / f"{perp[name]}.npz"), t[k])
    np.savez(folder() / f"t{world}.npz", sig=sig, taken=taken[sig[:, 0], sig[:, 1]], row=row, X=np.column_stack([X[at[:, 0]], np.array(own, np.float32), demand, fut]).astype(np.float32),
             out=out, x=x, year=D["year"][sig[:, 0]], month=D["month"][sig[:, 0]], score=D["S_START"][sig[:, 0], sig[:, 1]])
    print("world", world, "signals", n, "taken", int(taken.sum()), "checks", len(at), "with demand", round(float(np.isfinite(demand[:, 1]).mean()), 3),
          "with futures", round(float(np.isfinite(fut[:, 0]).mean()), 3), flush=True)


def load(world: int) -> dict:
    with np.load(folder() / f"t{world}.npz") as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ step 1
def limit(sell, long, draws: int = 200) -> dict:
    """Gain over B when the best of (B, SELL, LONG) is known, and with forecasts of a given correlation (f is the honest expectation)."""
    d = np.column_stack([sell, long])
    m, sd, rng = d.mean(0), d.std(0), np.random.default_rng(1228)
    out = {"perfect": float(np.maximum(d.max(1), 0).mean())}
    for r in (0., .05, .1, .2):
        g = []
        for _ in range(draws):
            f = np.column_stack([np.zeros(len(d)), m + r * r * (d - m) + r * (1 - r * r) ** .5 * sd * rng.normal(size=d.shape)])
            g.append(np.column_stack([np.zeros(len(d)), d])[np.arange(len(d)), f.argmax(1)].mean())
        out[str(r)] = float(np.mean(g))
    return out


def ceiling() -> None:
    import provenance as PV
    Z = load(0)
    k = Z["taken"] & np.isin(Z["year"], YEARS)
    m = Z["out"][k][:, :, 1]
    h = Z["row"][k][:, 1] >= 0
    z = limit(m[h, 2] - m[h, 0], m[h, 5] - m[h, 0])
    out = {"trades": int(k.sum()), "money_B": float(m[:, 0].mean()), "best_of_B_and_LONG": float(np.maximum(m[:, 0], m[:, 5]).mean() - m[:, 0].mean()),
           "best_of_all": float(m.max(1).mean() - m[:, 0].mean()), "open_at_8h": float(h.mean()), "at_8h": {q: v * float(h.mean()) for q, v in z.items()}}
    out["go"] = out["at_8h"]["0.1"] >= .30
    (T.RES / "EXIT_CHOICE_LIMIT.json").write_text(json.dumps({"spec": "exit-choice-1228-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ step 2
def train(bar, year: int) -> np.ndarray:
    return np.asarray(bar) + 1 <= E.at(f"{year}-01-01") - T.PURGE * P.BPD


def follow(row, sell, long) -> np.ndarray:
    """0 = B, 1..4 = sold at that check, 5 = LONG."""
    out, open_ = np.zeros(len(row), int), np.ones(len(row), bool)
    for m in range(row.shape[1]):
        k = open_ & (row[:, m] >= 0)
        a, b = (np.nan_to_num(v[row[:, m]], nan=-1.) for v in (sell, long))
        s, g = k & (a > 0) & (a >= b), k & (b > 0) & (b > a)
        out[s], out[g] = m + 1, 5
        open_ &= ~(s | g)
    return out


def model(Z: dict, year: int, cols, first: int = 2020):
    """(taken signals of the year, choice, forecasts and truths of their checks)."""
    from catboost import CatBoostRegressor
    m = Z["out"][:, :, 1]
    s, h = np.nonzero(Z["row"] >= 0)
    r = Z["row"][s, h]
    k = train(Z["sig"][s, 0], year) & (Z["year"][s] >= first)
    y = {"SELL": m[s, h + 1] - m[s, 0], "LONG": m[s, 5] - m[s, 0]}
    i = np.flatnonzero(Z["taken"] & (Z["year"] == year))
    q = np.isin(s, i)
    f, truth = {}, {}
    for n, v in y.items():
        c = CatBoostRegressor(iterations=300, depth=4, learning_rate=.05, random_seed=42, verbose=0, allow_writing_files=False, thread_count=6)
        c.fit(Z["X"][r[k]][:, cols], np.clip(v[k], -CLIP, CLIP))
        f[n] = np.full(len(Z["X"]), np.nan)
        f[n][r[q]] = c.predict(Z["X"][r[q]][:, cols])
        truth[n] = (f[n][r[q]], v[q])
        f[n + "_top"] = np.argsort(-c.feature_importances_)[:6].tolist()
    return i, follow(Z["row"][i], f["SELL"], f["LONG"]), truth, {n: [NAMES[cols[z]] for z in f[n + "_top"]] for n in y}


NAMES = [*T.OWN, *T.MARKET, *STATE, "buy12h", "buy1d", "buy3d", "buy_dev", "buy_dev_down", "trades", "oi1", "oi3", "funding", "top_pos", "accounts", "taker_fut"]
MAIN = list(range(len(NAMES) - 6))


def world(w: int, years=YEARS, cols=None, first: int = 2020) -> dict:
    Z = load(w)
    R = [model(Z, y, MAIN if cols is None else cols, first) for y in years]
    i, c = np.concatenate([r[0] for r in R]), np.concatenate([r[1] for r in R])
    net, money = Z["out"][i, c, 0], Z["out"][i, c, 1]
    d = money - Z["out"][i, 0, 1]
    g = E.gain(d, Z["month"][i], Z["year"][i])
    corr = {n: round(float(np.corrcoef(*np.concatenate([np.array(r[2][n]) for r in R], 1))[0, 1]), 3) for n in ("SELL", "LONG")}
    cut = np.sort(d)
    return {**g, "net": float(net.mean()), "net_B": float(Z["out"][i, 0, 0].mean()), "money": float(money.mean()), "median": float(np.median(net)), "median_B": float(np.median(Z["out"][i, 0, 0])),
            "sold": 100 * float(np.isin(c, (1, 2, 3, 4)).mean()), "long": 100 * float((c == 5).mean()), "corr": corr, "without_best_1pct": float(cut[:-max(1, len(cut) // 100)].mean()),
            "gain_of_sold": float(d[(c > 0) & (c < 5)].mean()) if ((c > 0) & (c < 5)).any() else 0., "gain_of_long": float(d[c == 5].mean()) if (c == 5).any() else 0.,
            "top": {y: r[3] for y, r in zip(years, R)}, "_i": i, "_c": c}


def books(r: dict) -> dict:
    Z, D = load(0), E.load()
    i, c = r["_i"], r["_c"]
    out = {}
    for n, way in (("choice", c), ("B", np.zeros(len(c), int))):
        t = {"j": Z["sig"][i, 0], "c": Z["sig"][i, 1], "e": Z["sig"][i, 0] + 1, "x": Z["x"][i, way], "w": np.ones(len(i))}
        out[n] = E.books(D, t, "S20", YEARS)
    return out


def passes(r: dict, fair: list) -> bool:
    return (r["p"] >= T.LEVEL and sum(v > 0 for v in r["years"].values()) >= 2 and sum(r["gain"] > v for v in fair) >= 4 and r["net"] > 0
            and r["book"] >= r["book_b"])


def judge() -> None:
    import provenance as PV
    if not json.loads((T.RES / "EXIT_CHOICE_LIMIT.json").read_text(encoding="utf-8"))["go"]:
        sys.exit("STOP: the limit is too small")
    clean = lambda q: {k: v for k, v in q.items() if k[0] != "_"}  # noqa: E731
    r = world(0)
    B = books(r)
    r["book"], r["book_b"] = (float(sum(v["growth"] - v["market"] for v in B[n].values())) for n in ("choice", "B"))
    F = [clean(world(w)) for w in E.WORLDS]
    fair = [q["gain"] for q in F]
    extra = {"main_2022_only": clean(world(0, (2023,), None, 2022)), "with_futures": clean(world(0, (2023,), list(range(len(NAMES))), 2022))}
    out = {"verdict": "PASSED" if passes(r, fair) else "NOT_PASSED", "above": sum(r["gain"] > v for v in fair), "real": clean(r), "books": B, "fair": F, "futures_2023": extra}
    (T.RES / "EXIT_CHOICE.json").write_text(json.dumps({"spec": "exit-choice-1228-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 2 and a[0] == "table" and int(a[1]) in (0, *E.WORLDS):
        PV.require_clean()
        table(int(a[1]))
    elif a in (["limit"], ["judge"]):
        PV.require_clean()
        ceiling() if a == ["limit"] else judge()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
