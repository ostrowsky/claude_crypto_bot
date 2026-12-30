"""An hourly impulse as a warning for START (impulse-warning-1230-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 impulse_warning.py fair N     1001-1005
                                              impulse_warning.py run       the real history and the verdict
Writes trader/runtime/impulse_warning/ and docs/audit/results/IMPULSE_WARNING.json. Nothing after 2023 is read.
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

import championship as C          # noqa: E402

E, T, P, BPD, YEARS, WORLDS, LEVEL = C.E, C.T, C.P, C.BPD, C.YEARS, C.WORLDS, C.LEVEL
HOUR, DAY, WEEK, RISE, AHEAD, TIMES, LATER = 3_600_000, 24, 168, .02, .02, 2., 18
USES, BOTH_LEVEL, DRAWS = ("WAIT", "DELAY"), .90, 2_000
roll = np.lib.stride_tricks.sliding_window_view


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "impulse_warning"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ the impulse
def impulse(c, low, q, btc) -> np.ndarray:
    """Hours at whose close all five conditions hold; NaN anywhere in a window = no impulse."""
    c, low, q, btc = (np.asarray(v, float) for v in (c, low, q, btc))
    n, out = len(c), np.zeros(len(c), bool)
    if n <= WEEK:
        return out
    j = np.arange(WEEK, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        r, b = c[j] / c[j - 3] - 1, btc[j] / btc[j - 3] - 1
        out[j] = ((c[j] > roll(c, DAY).max(1)[j - DAY]) & (r >= RISE - 1e-12) & (r - b >= AHEAD - 1e-12) & (q[j] >= TIMES * roll(q, WEEK).mean(1)[j - WEEK])
                  & (low[j] > low[j - 1]) & (low[j - 1] > low[j - 2]))
    return out


def warned(h) -> np.ndarray:
    """4h bars with an impulse in the 24 hours that end with their close."""
    b = np.asarray(h, bool).reshape(-1, 4).any(1)
    return roll(np.r_[np.zeros(BPD - 1, bool), b], BPD).any(1)


def turn(c, low, real, fair) -> tuple:
    """Hours of a stretch moved onto the fair closes of its 4h bars; real and fair start with the open of the first bar.
    The way inside a bar is turned over if the bar was."""
    c, low = np.asarray(c, float).reshape(-1, 4), np.asarray(low, float).reshape(-1, 4)
    lr, lf = np.log(np.asarray(real, float)), np.log(np.asarray(fair, float))
    r, x = np.diff(lr), np.diff(lf)
    s = np.where(r * x < 0, -1., 1.)[:, None]
    part = np.arange(1, 5) / 4
    way = np.log(c) - lr[:-1, None] - r[:, None] * part             # what the hours add to the straight line of the bar
    way[:, 3] = np.where(np.isfinite(way[:, 3]), 0., np.nan)
    g = lf[:-1, None] + x[:, None] * part + s * way
    wick = np.maximum(np.log(c) - np.log(low), 0)
    return np.exp(g).ravel(), np.exp(g - wick).ravel()


def hours(sym: str) -> dict:
    """Close, low and turnover of every hour of the bench, NaN without data."""
    import experiment_p6_newdata as X
    x, n = X.raw15(sym), 4 * E.N
    out = {k: np.full(n, np.nan) for k in ("c", "l", "q")}
    if not x:
        return out
    h = (x["t"] - T.ms(T.START)) // HOUR
    k = (h >= 0) & (h < n)
    h, x = h[k].astype(int), {a: np.asarray(v[k], float) for a, v in x.items()}
    if len(h):
        a = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
        out["c"][h[a]], out["l"][h[a]], out["q"][h[a]] = x["c"][np.r_[a[1:], len(h)] - 1], np.minimum.reduceat(x["l"], a), np.add.reduceat(x["c"] * x["v"], a)
    return out


def history(sym: str, world: int) -> dict:
    b = hours(sym)
    if world == 0:
        return b
    import fair_game as F
    out = {**b, "c": np.full(len(b["c"]), np.nan), "l": np.full(len(b["c"]), np.nan)}
    for g in C.pieces(sym):
        f, i = F.fair(g, world), int((g["t"][0] - T.ms(T.START)) // P.BAR_MS)
        k = slice(4 * i, 4 * (i + len(g["t"])))
        out["c"][k], out["l"][k] = turn(b["c"][k], b["l"][k], np.r_[g["o"][0], g["c"]], np.r_[f["o"][0], f["c"]])
    return out


def _coin(a):
    sym, world, btc = a
    b = history(sym, world)
    return impulse(b["c"], b["l"], b["q"], btc)


def impulses(names, world: int) -> np.ndarray:
    btc = history("BTCUSDT", world)["c"].astype(np.float32)
    with Pool(4) as p:
        return np.column_stack(p.map(_coin, [(str(s), world, btc) for s in names], 4))


# ------------------------------------------------------------------ the two uses
def use(D: dict, m, w, name: str) -> np.ndarray:
    """Bars at whose close the coin is bought (at the next open)."""
    if name == "WAIT":
        return m & ~w
    n, free, out = len(m), np.zeros(m.shape[1], int), np.zeros(m.shape, bool)
    for j, c in zip(*np.nonzero(m)):
        if j < free[c]:
            continue
        a = j + LATER if w[j, c] else j
        free[c] = a
        if a < n and D["ok"][a, c] and D["last"][a, c] == D["last"][j, c]:
            out[a, c], free[c] = True, max(int(D["stop"][a, c]), a + 1)
    return out if name == "DELAY" else m


def by_chance(v, bad, month, draws: int = DRAWS, seed: int = 1230) -> float:
    """Share of draws in which dropping as many random trades of the same months leaves a lower mean than dropping the bad ones."""
    rng, v, bad = np.random.default_rng(seed), np.asarray(v, float), np.asarray(bad, bool)
    s, n = np.zeros(draws), int((~bad).sum())
    for m in np.unique(month):
        k = np.flatnonzero(month == m)
        d = int(bad[k].sum())
        u = rng.random((draws, len(k))).argsort(1)[:, :d] if d else np.zeros((draws, 0), int)
        s += v[k].sum() - v[k][u].sum(1)
    real = v[~bad].sum()
    return float((s / max(n, 1) < real / max(n, 1) - 1e-12).mean())


def passed(r: dict, fair_best, chance: float) -> bool:
    three = lambda v: sum(x > 0 for x in v.values()) >= 3          # noqa: E731
    return bool(r["p"] >= BOTH_LEVEL and three(r["years"]) and r["without_best_year"] > 0 and r["net"] > 0 and r["cut"] >= r["cut_live"] and r["book"] > 0 and three(r["book_years"])
                and r["least"] >= C.LEAST and sum(r["z"] > v for v in fair_best) >= 4 and chance >= LEVEL)


def compare(D: dict, start, w, cache: dict, full: bool) -> tuple:
    R, trades = {}, {}
    for n in ("START", *USES):
        t = trades[n] = C.play(D, start if n == "START" else use(D, start, w, n), "B", cache)
        R[f"{n}|B"] = C.card(D, t, full)
    A, S, K, year, live = C.table(R)
    for i, n in enumerate(R):
        k = year != max(A[n]["years"], key=A[n]["years"].get)
        A[n]["without_best_year"] = float(S[i, k].sum() / K[i, k].sum() - S[live, k].sum() / K[live, k].sum())
    return {n: A[f"{n}|B"] for n in USES}, {n: {k: v for k, v in R[f"{n}|B"].items() if k not in ("sum", "count", "books")} for n in ("START", *USES)}, trades


# ------------------------------------------------------------------ beside the verdict
def month_ci(v, m) -> dict:
    n = 12 * len(YEARS)
    z = C.draws(np.bincount(m, v, n)[None], np.bincount(m, minlength=n)[None].astype(float))[:, 0]
    return {"mean": float(np.mean(v)), "80": np.percentile(z, [10, 90]).round(3).tolist(), "95": np.percentile(z, [2.5, 97.5]).round(3).tolist(), "n": len(v)}


def ordinary(D: dict, w) -> dict:
    """GPT's claim on our coins: a fresh impulse against the other eligible coins of the same bar."""
    new = w & ~np.vstack([np.zeros((1, w.shape[1]), bool), w[:-1]])
    new &= D["ok"] & np.isin(D["year"], YEARS)[:, None]
    out, later = {"72h": [], "B": []}, []
    for j in np.flatnonzero(new.any(1)):
        if j + 1 + LATER >= E.N:
            continue
        a, b = np.flatnonzero(new[j]), np.flatnonzero(D["ok"][j] & ~new[j])
        r = lambda k: 100 * (D["px"][np.minimum(j + 1 + LATER, D["last"][j, k] - 1), k] / D["px"][j + 1, k] - 1)      # noqa: B023,E731
        out["72h"] += (r(a) - r(b).mean()).tolist()
        out["B"] += (D["net"][j, a] - D["net"][j, b].mean()).tolist()
        later += [j] * len(a)
    m = D["month"][later] - (YEARS[0] - 1970) * 12
    y = D["year"][later]
    return {k: {**month_ci(np.array(v), m), "years": {q: round(float(np.array(v)[y == q].mean()), 2) for q in YEARS}} for k, v in out.items()}


def groups(D: dict, t: dict, w) -> dict:
    j, c, ex, net = t["j"], t["c"], t["excess"], t["net"]
    bad, y, m = w[j, c], D["year"][j], D["month"][j] - (YEARS[0] - 1970) * 12
    r = np.array([D["c"][a, b] / D["c"][max(a - BPD, 0), b] - 1 for a, b in zip(j, c)], float)
    hot = np.zeros(len(j), bool)
    for v in YEARS:
        k = np.flatnonzero(y == v)
        hot[k[np.argsort(-np.nan_to_num(r[k], nan=-9), kind="stable")[:int(bad[k].sum())]]] = True
    e = D["early"][j, c]
    one = lambda k: {"n": int(k.sum()), "excess": float(ex[k].mean()), "net": float(net[k].mean()), "won": 100 * float((net[k] > 0).mean()), "early": 100 * float(np.nanmean(e[k])),    # noqa: E731
                     "without_best": C.without_best(ex[k]), "years": {v: round(float(ex[k & (y == v)].mean()), 2) for v in YEARS if (k & (y == v)).any()}}
    return {"with": one(bad), "without": one(~bad), "chance": by_chance(ex, bad, m), "all_removed": 100 * float(bad.mean()), "false_removed": 100 * float(bad[e == 0].mean()),
            "same_number_by_24h_return": {"left": one(~hot), "chance": by_chance(ex, hot, m), "also_warned": 100 * float(bad[hot].mean())}}


# ------------------------------------------------------------------ steps
def fair(w: int) -> None:
    f = folder() / f"w{w}.json"
    if f.exists():
        return
    import start_partner as SP
    D, M = SP.history(w, ())
    h = impulses(D["names"], w)
    W = np.column_stack([warned(h[:, i]) for i in range(h.shape[1])])
    A = compare(D, M["START"], W, {}, False)[0]
    f.write_text(json.dumps({**A, "impulses": int(h.sum())}), encoding="utf-8")
    print("fair", w, "impulses", int(h.sum()), flush=True)          # no gain is shown before the run


def run() -> None:
    import provenance as PV
    F = [json.loads((folder() / f"w{w}.json").read_text(encoding="utf-8")) for w in WORLDS]
    D = E.load()
    h = impulses(D["names"], 0)
    W = np.column_stack([warned(h[:, i]) for i in range(h.shape[1])])
    A, R, t = compare(D, E.mask(D, "START"), W, {}, True)
    old = json.loads((T.RES / "CHAMPIONSHIP.json").read_text(encoding="utf-8"))["cards"][C.LIVE]
    if abs(old["excess"] - R["START"]["excess"]) > 1e-6 or old["n"] != R["START"]["n"]:
        raise SystemExit("START + B differs from the championship")
    g, best = groups(D, t["START"], W), [max(f[n]["z"] for n in USES) for f in F]
    out = {"verdict": {n: "PASSED" if passed(A[n], best, g["chance"]) else "NOT_PASSED" for n in USES}, "against_start": A, "fair_best_z": best, "fair_gain": {n: [f[n]["gain"] for f in F] for n in USES},
           "fair_impulses": [f["impulses"] for f in F], "impulses": int(h.sum()), "start_trades": g, "cards": R, "ordinary_coins": ordinary(D, W)}
    (T.RES / "IMPULSE_WARNING.json").write_text(json.dumps({"spec": "impulse-warning-1230-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 2 and a[0] == "fair":
        PV.require_clean()
        fair(int(a[1]))
    elif a == ["run"]:
        PV.require_clean()
        run()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
