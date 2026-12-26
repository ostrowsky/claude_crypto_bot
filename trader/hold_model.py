"""Hold or sell, decided every 4 hours by a model (hold-model-1226-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 hold_model.py run
Reads the 15m archive; writes docs/audit/results/HOLD_MODEL.json. Nothing after 2023.
"""
from __future__ import annotations

import gc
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
END, YEARS, WORLDS = "2024-01-01", (2019, 2020, 2021, 2022, 2023), 6
EVERY, WIDE, MAX_BARS, PURGE, ROWS, LEVEL = 33, 8., 540, 120, 600_000, .80
LO, HI = -30., 100.
MARKET_COLS = ("d25", "r1", "r7", "r30")


# ------------------------------------------------------------------ one trade
def path(s: dict, e: int):
    """(fill bar of the WIDE sale, rows of the closes e .. sale - 1): profit and fall from the peak in daily volatilities, bars since
    the peak, age, and the next open / entry price (the sale price of that row)."""
    c, o, n = s["c"], s["o"], len(s["c"])
    last = min(e + MAX_BARS, n - 1)
    q, px = c[e:last], float(o[e])
    pk = np.maximum(np.maximum.accumulate(q), px)
    hit = np.flatnonzero(q < pk - WIDE * s["atr"][e:last])
    x = e + int(hit[0]) + 1 if len(hit) else last
    m = x - e
    q, pk, i = q[:m], pk[:m], np.arange(m)
    sd = s["sd"][e:x]
    top = np.maximum.accumulate(np.where(q >= pk, i, -1))
    return x, np.column_stack([np.log(q / px) / sd, np.log(pk / q) / sd, np.log1p(i - top), np.log1p(i), o[e + 1:x + 1] / px]).astype(np.float32)


def left(ratio, off) -> np.ndarray:
    """% from the sale price of a row to the WIDE sale of its trade; off = first row of every trade, then the end."""
    n = np.diff(off)
    return 100 * (np.repeat(ratio[off[1:] - 1], n) / ratio - 1)


def sell(f, off) -> np.ndarray:
    """Row inside each trade at which it is sold: first forecast <= 0, otherwise the last row (WIDE)."""
    n = np.diff(off)
    i = np.arange(len(f)) - np.repeat(off[:-1], n)
    return np.minimum.reduceat(np.where(np.asarray(f) <= 0, i, len(f)), off[:-1]).clip(max=n - 1)


def _coin(a):
    import experiment_p6_newdata as E
    import gpt_models as G
    import p6_depth as D
    sym, world = a
    b, out = E.own_bars(sym), []
    if not len(b["t"]):
        return out
    k = (b["t"] >= ms(T.START)) & (b["t"] < ms(END))
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        n = len(g["t"])
        if n < 100 * P.BPD:
            continue
        s = P.prepare(G.shuffle(g, world))
        lab, x = P.labels(s), T.features(s)
        e = np.arange(1, n - 1)
        e = e[((g["t"][e] // P.BAR_MS + P._seed("hold", sym) % EVERY) % EVERY == 0) & np.isfinite(s["sd"][e - 1]) & (np.asarray(s["low"])[e - 1] >= 0)]
        tr, rows = [], []
        for i in e.tolist():
            w, r = path(s, i)
            q = D.exit_b(s, i)
            y = lab["look"].get(i, -1)
            tr.append((i, w, q["x"] if q["x"] > 0 else n - 1, 100 * (q["net"] if q["x"] > 0 else q["last"]), lab["rises"][y]["t1"] if y >= 0 else -10**6))
            rows.append(r)
        out.append((int((g["t"][0] - ms(T.START)) // P.BAR_MS), g["t"], s["o"], x, np.array(tr, float).reshape(-1, 5),
                    np.concatenate(rows) if rows else np.zeros((0, 5), np.float32)))
    return out


# ------------------------------------------------------------------ one history
def collect(world: int) -> dict:
    import warnings
    import experiment_p6_newdata as E
    import p6_depth as D
    syms = E.own_pairs()
    n = (ms(END) - ms(T.START)) // P.BAR_MS
    M = np.full((n, len(syms), len(MARKET_COLS)), np.nan, np.float32)
    opens, X, tr, R, bar, base = {}, [], [], [], [], 0
    with Pool(3) as p:
        for c, parts in enumerate(p.imap(_coin, [(s, world) for s in syms], 4)):
            for i0, t, o, x, q, r in parts:
                M[i0:i0 + len(x), c] = x[:, [T.OWN.index(k) for k in MARKET_COLS]]
                opens[len(opens)] = (t, o)
                X.append(x)
                bar.append(np.arange(i0, i0 + len(x)))
                if len(q):
                    tr.append(np.column_stack([q, np.full(len(q), i0), np.full(len(q), base)]))
                    R.append(r)
                base += len(x)
    btc = syms.index("BTCUSDT")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        have = np.isfinite(M[:, :, 0])
        W = np.column_stack([(have & (M[:, :, 0] > 0)).sum(1) / np.maximum(have.sum(1), 1), np.nanmedian(M[:, :, 1], 1), np.nanmedian(M[:, :, 2], 1),
                             M[:, btc, 1], M[:, btc, 2], M[:, btc, 3]]).astype(np.float32)
    tr = np.concatenate(tr)
    e, w, b, net_b, top, i0, first = tr.T
    m = (w - e).astype(int)
    return {"X": np.concatenate(X), "W": W, "bar": np.concatenate(bar), "R": np.concatenate(R), "off": np.r_[0, np.cumsum(m)], "row0": (first + e).astype(int),
            "t": ms(T.START) + ((i0 + e) * P.BAR_MS).astype(np.int64), "e": e.astype(int), "b": b.astype(int), "net_b": net_b, "top": top.astype(int),
            "market": D.Market(opens)}


def table(D: dict, rows) -> np.ndarray:
    """Features of the rows: own ones at that close, market ones, state of the trade."""
    k = np.searchsorted(D["off"], rows, side="right") - 1
    a = D["row0"][k] + rows - D["off"][k]
    x, w = D["X"][a], D["W"][D["bar"][a]]
    r1, r7 = x[:, T.OWN.index("r1")], x[:, T.OWN.index("r7")]
    return np.column_stack([x, w, r1 - w[:, 1], r7 - w[:, 2], D["R"][rows, :4]]).astype(np.float32)


def train_mask(t, year: int) -> np.ndarray:
    return np.asarray(t) < ms(f"{year}-01-01") - PURGE * DAY


def decide(D: dict, year: int):
    """(trades of the year, row of the sale inside each)."""
    from catboost import CatBoostRegressor
    off, n = D["off"], np.diff(D["off"])
    use = np.flatnonzero(np.repeat(train_mask(D["t"], year), n))
    rng = np.random.default_rng(year)
    if len(use) > ROWS:
        use = np.sort(rng.choice(use, ROWS, replace=False))
    y = np.clip(left(D["R"][:, 4], off)[use], LO, HI)
    m = CatBoostRegressor(iterations=300, depth=4, learning_rate=.05, random_seed=42, verbose=0, allow_writing_files=False, thread_count=6)
    m.fit(table(D, use), y)
    i = np.flatnonzero((D["t"] >= ms(f"{year}-01-01")) & (D["t"] < ms(f"{year + 1}-01-01")))
    out = []
    for q in np.array_split(i, max(1, len(i) // 1500)):
        rows = np.concatenate([np.arange(off[k], off[k + 1]) for k in q])
        out.append(sell(m.predict(table(D, rows)), np.r_[0, np.cumsum(n[q])]))
    top = sorted(zip(m.feature_importances_.round(1).tolist(), NAMES), reverse=True)[:6]
    return i, np.concatenate(out), top


NAMES = T.OWN + ("breadth", "med1", "med7", "btc1", "btc7", "btc30", "rel1", "rel7", "profit", "fall", "since_peak", "age")


# ------------------------------------------------------------------ judgement
def world(w: int) -> dict:
    D = collect(w)
    Z = [decide(D, y) for y in YEARS]
    i, s = np.concatenate([z[0] for z in Z]), np.concatenate([z[1] for z in Z])
    off, e = D["off"], D["e"][i]
    x = {"MODEL": e + s + 1, "WIDE": e + np.diff(off)[i], "B": D["b"][i]}
    ratio = D["R"][:, 4]
    net = {"MODEL": 100 * (ratio[off[i] + s] * P.KEEP - 1), "WIDE": 100 * (ratio[off[i + 1] - 1] * P.KEEP - 1), "B": D["net_b"][i]}
    mk, month = D["market"], P.months(D["t"][i])
    i0 = mk.bar(D["t"][i])
    money = {k: net[k] - 100 * mk.held(i0, np.minimum(i0 + x[k] - e, len(mk.level) - 1)) for k in x}
    yr = month // 12 + 1970
    out = {"trades": len(i), "top_features": {y: z[2] for y, z in zip(YEARS, Z)}, "exits": {}}
    for k in x:
        h = x[k] - e
        out["exits"][k] = {"net": float(net[k].mean()), "median": float(np.median(net[k])), "won": 100 * float((net[k] > 0).mean()), "money": float(money[k].mean()),
                           "days": float(h.mean() / P.BPD), "sold_within_a_day": 100 * float((h <= P.BPD).mean()),
                           "full_cycles": 100 * float(((D["top"][i] > 0) & (np.abs(x[k] - D["top"][i] - 1) <= P.BPD) & (net[k] > 0)).mean()),
                           "net_by_year": {int(y): round(float(net[k][yr == y].mean()), 2) for y in YEARS}}
    for k in ("B", "WIDE"):
        for n, v in (("money", money), ("net", net)):
            d = v["MODEL"] - v[k]
            q = T.draws(d, month)
            out[f"{n}_minus_{k}"] = {"mean": float(d.mean()), "80": [float(z) for z in np.percentile(q, [10, 90])], "p": float((q > 0).mean()),
                                     "by_year": {int(y): round(float(d[yr == y].mean()), 2) for y in YEARS}}
    d = money["MODEL"] - money["B"]
    best = max(YEARS, key=lambda y: d[yr == y].sum())
    out["without_best_year"] = {"year": int(best), "money": float(d[yr != best].mean())}
    del D
    gc.collect()
    return out


def passes(r: dict) -> bool:
    return min(r["p_money_B"], r["p_net_B"], r["p_money_WIDE"], r["rank_shuffled"]) >= LEVEL and r["without_best_year"] > 0


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    R = []
    for w in range(WORLDS):
        R.append(world(w))
        print(w, json.dumps({k: v for k, v in R[-1].items() if k != "top_features" or w == 0}), flush=True)
    r = R[0]
    a = {"p_money_B": r["money_minus_B"]["p"], "p_net_B": r["net_minus_B"]["p"], "p_money_WIDE": r["money_minus_WIDE"]["p"], "without_best_year": r["without_best_year"]["money"],
         "shuffled": [q["money_minus_B"]["mean"] for q in R[1:]]}
    a["rank_shuffled"] = float(np.mean(r["money_minus_B"]["mean"] > np.array(a["shuffled"])))
    a["verdict"] = "PASSED" if passes(a) else "NOT_PASSED"
    (E.RES / "HOLD_MODEL.json").write_text(json.dumps({"spec": "hold-model-1226-spec.md", "answers": a, "real": r, "shuffled": R[1:], "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
