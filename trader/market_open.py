"""On which days is an ordinary entry worth taking? A decision from the state of the whole market (market-open-1226-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -X utf8 market_open.py run
Reads the 15m archive; writes trader/runtime/market_open/ and docs/audit/results/MARKET_OPEN.json. Nothing after 2023.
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

import p6_core as P               # noqa: E402
import trend_picker as T          # noqa: E402

ms, DAY = T.ms, T.DAY
END, YEARS, WORLDS = "2024-01-01", (2019, 2020, 2021, 2022, 2023), 21
EVERY, PURGE, CLIP, PENALTY, MIN_ENTRIES, MIN_COINS = 11, 120, 30., .1, 5, 10
SHIFT, BLOCK, BOOT, LEVEL = 30, 3, 20_000, .80
STATE = ("above_25d", "volatility", "spread_7d", "btc_30d")


# ------------------------------------------------------------------ one coin
def own(s: dict) -> np.ndarray:
    """Per bar, from closed bars: distance to the 25-day average, volatility, 7- and 30-day log returns."""
    x = T.features(s)
    c = {k: x[:, T.OWN.index(k)] for k in ("d25", "sd", "r7", "r30")}
    return np.column_stack([c["d25"], c["sd"], c["r7"] * c["sd"], c["r30"] * c["sd"]])


def ordinary(sym: str, t, sd) -> np.ndarray:
    """Every EVERY-th fill bar of a pair; the first one depends on its name."""
    e = np.arange(1, len(t))
    return e[((t[e] // P.BAR_MS + P._seed("open", sym) % EVERY) % EVERY == 0) & np.isfinite(sd[e - 1])]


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
        e = ordinary(sym, g["t"], s["sd"])
        net = []
        for i in e.tolist():
            r = D.exit_b(s, i)
            net.append(100 * (r["net"] if r["x"] > 0 else r["last"]))
        out.append((int((g["t"][0] - ms(T.START)) // P.BAR_MS), own(s), g["t"][e] // DAY, np.array(net)))
    return out


# ------------------------------------------------------------------ days
def state(parts: list, btc: int, starts=None, bars: int | None = None, coin=None) -> np.ndarray:
    """Row d = the four features at the close of the last bar before day d (day 0 = first bar)."""
    starts = [0] * len(parts) if starts is None else starts
    coin = list(range(len(parts))) if coin is None else coin
    n = max(a + len(p) for a, p in zip(starts, parts)) if bars is None else bars
    days = (n + P.BPD - 1) // P.BPD
    M = np.full((days, max(coin) + 1, 4), np.nan)
    for a, p, c in zip(starts, parts, coin):
        full = np.full((n, 4), np.nan)
        full[a:a + len(p)] = p
        z = full[P.BPD - 1::P.BPD][:days - 1]
        ok = np.isfinite(z)
        M[1:len(z) + 1, c][ok] = z[ok]
    have = np.isfinite(M[:, :, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = np.nanpercentile(M[:, :, 2], [25, 75], axis=1)
        X = np.column_stack([np.where(have.any(1), (have & (M[:, :, 0] > 0)).sum(1) / np.maximum(have.sum(1), 1), np.nan),
                             np.nanmedian(M[:, :, 1], 1), q[1] - q[0], M[:, btc, 3]])
    X[have.sum(1) < min(MIN_COINS, M.shape[1])] = np.nan
    return X


def table(world: int, p) -> dict:
    import experiment_p6_newdata as E
    syms = E.own_pairs()
    first, n = ms(T.START) // DAY, (ms(END) - ms(T.START)) // P.BAR_MS
    S, K, C, d, v = [], [], [], [], []
    for c, parts in enumerate(p.imap(_coin, [(s, world) for s in syms], 4)):
        for i0, x, day, net in parts:
            S.append(i0), K.append(x), C.append(c), d.append(day), v.append(net)
    d, v = np.concatenate(d) - first, np.concatenate(v)
    days = n // P.BPD
    X = state(K, syms.index("BTCUSDT"), S, int(n), C)
    cnt = np.bincount(d, minlength=days)
    ok = np.isfinite(X).all(1) & (cnt >= MIN_ENTRIES)
    y, cut = (np.bincount(d, w, minlength=days) / np.maximum(cnt, 1) for w in (v, np.clip(v, -CLIP, CLIP)))
    return {"day": np.arange(days)[ok] + first, "X": X[ok], "y": y[ok], "cut": cut[ok], "n": cnt[ok]}


# ------------------------------------------------------------------ model
def train_days(day, year: int) -> np.ndarray:
    return np.asarray(day) * DAY < ms(f"{year}-01-01") - PURGE * DAY


def opened(day, X, y, year: int) -> np.ndarray:
    """Open or closed for every day of the year."""
    k = train_days(day, year)
    m, s = X[k].mean(0), X[k].std(0) + 1e-12
    Z = (X - m) / s
    A = Z[k]
    w = np.linalg.solve(A.T @ A + PENALTY * len(A) * np.eye(A.shape[1]), A.T @ (y[k] - y[k].mean()))
    f = Z @ w
    now = (day * DAY >= ms(f"{year}-01-01")) & (day * DAY < ms(f"{year + 1}-01-01"))
    return f[now] > np.median(f[k])


def calendar(D: dict):
    o = np.concatenate([opened(D["day"], D["X"], D["cut"], y) for y in YEARS])
    k = (D["day"] * DAY >= ms(f"{YEARS[0]}-01-01")) & (D["day"] * DAY < ms(f"{YEARS[-1] + 1}-01-01"))
    return D["day"][k], o, D["y"][k]


# ------------------------------------------------------------------ judgement
def diff(o, y) -> float:
    return float(y[o].mean() - y[~o].mean()) if o.any() and (~o).any() else float("nan")


def shifts(o, y) -> list:
    return [diff(np.roll(o, k), y) for k in range(SHIFT, len(o) - SHIFT + 1)]


def draws(day, o, y, block: int = BLOCK) -> np.ndarray:
    _, i = np.unique(P.months(day * DAY), return_inverse=True)
    n = i.max() + 1
    c = np.stack([np.bincount(i, w, n) for w in (o * y, o * 1., ~o * y, ~o * 1.)])
    a = np.random.default_rng(1226).integers(0, n, (BOOT, -(-n // block)))
    ix = ((a[:, :, None] + np.arange(block)) % n).reshape(BOOT, -1)[:, :n]
    s = c[:, ix].sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = s[0] / s[1] - s[2] / s[3]
    return q[np.isfinite(q)]


def passes(r: dict) -> bool:
    return r["p"] >= LEVEL and r["net_open"] > 0 and r["rank_shuffled"] >= LEVEL and r["rank_shifts"] >= LEVEL


def p6_split(day, o) -> dict:
    """P6 signals of the real history on open and closed days (table of alert_cascade.py)."""
    import alert_cascade as C
    f = C.folder() / "world0.npz"
    if not f.exists():
        return {}
    with np.load(f) as z:
        t, net = (z[k][z["src"] & 1 > 0] for k in ("t", "net"))
    d = dict(zip(day.tolist(), o.tolist()))
    g = np.array([d.get(int(x), -1) for x in t // DAY])
    return {k: {"n": int((g == v).sum()), "net": float(net[g == v].mean())} for k, v in (("open", 1), ("closed", 0))}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    with Pool(6) as p:
        W = [table(w, p) for w in range(WORLDS)]
    day, o, y = calendar(W[0])
    d, q = diff(o, y), draws(day, o, y)
    null = [diff(*calendar(w)[1:]) for w in W[1:]]
    sh = np.array(shifts(o, y))
    yr = (day * DAY).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    k = np.isin(W[0]["day"], day)
    r = {"days": len(day), "open_share": float(o.mean()), "switches": int((o[1:] != o[:-1]).sum()), "D": d, "D_80": [float(v) for v in np.percentile(q, [10, 90])],
         "D_95": [float(v) for v in np.percentile(q, [2.5, 97.5])], "p": float((q > 0).mean()), "p_single_months": float((draws(day, o, y, 1) > 0).mean()),
         "net_open": float(y[o].mean()), "net_closed": float(y[~o].mean()), "net_all": float(y.mean()), "median_day_open": float(np.median(y[o])),
         "shuffled": null, "rank_shuffled": float(np.mean(d > np.array(null))), "rank_shifts": float((d > sh).mean()),
         "smallest_visible": float((.8416 + .8416) * q.std()),
         "years": {int(u): {"open": float(o[yr == u].mean()), "D": diff(o[yr == u], y[yr == u]), "net_open": float(y[(yr == u) & o].mean()) if (o & (yr == u)).any() else None,
                            "net_all": float(y[yr == u].mean())} for u in YEARS},
         "feature_alone": {f: float(np.corrcoef(W[0]["X"][k][:, i], y)[0, 1]) for i, f in enumerate(STATE)}, "P6": p6_split(day, o)}
    r["verdict"] = "PASSED" if passes(r) else "NOT_PASSED"
    (E.RES / "MARKET_OPEN.json").write_text(json.dumps({"spec": "market-open-1226-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    np.savez(E.DATA / "market_open.npz", day=day, open=o, y=y, X=W[0]["X"][k])
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
