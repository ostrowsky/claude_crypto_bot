"""A single coin that rises while the market is calm (lone-riser-1231-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 lone_riser.py data      turnover and buying of every bar, once
                                              lone_riser.py choose    2020-21 (futures rules: 2022), writes the choice and the anatomy
                                              lone_riser.py fair N    1001-1005, the chosen rules on a fair history
                                              lone_riser.py check     2022-23 (futures rules: 2023), once
                                              ... round2              the same steps for a coin that fell: 2020-22, then 2023
Writes trader/runtime/lone_riser/ and docs/audit/results/LONE_RISER.json. Nothing after 2023 is read.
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
import idea_round as I            # noqa: E402
import start_partner as SP        # noqa: E402

E, T, W, TC, BPD, WORLDS, LEVEL = C.E, C.T, C.E.W, SP.TC, C.BPD, C.WORLDS, C.LEVEL
FIT, WEEK, LEAST, DRAWS, HIGH, SEEDS = 180, 42, 25, 100, .8, (42, 1, 2)
BUYING, FUTURES = ("BUYERS", "STOCKING", "TOGETHER", "LEARNED"), ("NEWMONEY", "DOUBTED")
PRICE = ("LONE", "SMOOTH", "AGAINST", "UPTURN", "BUYERS", "STOCKING", "BASE", "TOGETHER", "LEARNED")
FALLEN = ("DIP", "DEEP", "TURN")
ROUNDS = {"2": {"fallen": (FALLEN, (2020, 2021, 2022), (2023,))}}
GROUPS = {"price": (PRICE, (2020, 2021), (2022, 2023)), "futures": (FUTURES, (2022,), (2023,))}
ROUNDS[""] = GROUPS
EXITS, LEARN = ("B", "X8"), ("z3", "smooth", "against", "upturn", "range", "buydev", "buy3d")


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "lone_riser"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ numbers known at the close of a bar
def _sum(x, n: int) -> np.ndarray:
    """Sum of the last n bars; NaN if one of them is unknown."""
    x = np.asarray(x, float)
    k, out = np.isfinite(x), np.full(x.shape, np.nan)
    s = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.where(k, x, 0), 0)])
    m = np.vstack([np.zeros((1, x.shape[1]), np.int32), np.cumsum(k, 0, dtype=np.int32)])
    out[n - 1:] = np.where(m[n:] - m[:-n] == n, s[n:] - s[:-n], np.nan)
    return out


def _before(x) -> np.ndarray:
    return np.vstack([np.full((1, x.shape[1]), np.nan), x[:-1]])


def own_returns(c, last, ok) -> tuple:
    """(own return without beta times the market, market return by bar, spread of the own return); beta and spread of the 180 bars before."""
    r = I.returns(c, last)
    m = I.common(r, ok)
    x = np.where(np.isfinite(r), m[:, None], np.nan)
    sr, sm, srr, srm, smm = (_before(_sum(v, FIT)) / FIT for v in (r, x, r * r, r * x, x * x))
    vm, cov, vr = smm - sm * sm, srm - sr * sm, srr - sr * sr
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(np.isfinite(sr), np.clip(np.where(vm > 1e-12, cov / np.maximum(vm, 1e-12), 1.), 0, 3), np.nan)
    s = np.sqrt(np.maximum(vr - 2 * beta * cov + beta * beta * vm, 1e-10))
    return r - beta * m[:, None], m, s


def descriptors(c, last, ok, q) -> dict:
    g, m, s = own_returns(c, last, ok)
    d, down = {}, np.where(np.isfinite(g), (m < 0)[:, None].astype(float), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        s3, n = _sum(g, 18), _sum(down, WEEK)
        d["z3"] = s3 / (s * np.sqrt(18))
        d["smooth"] = s3 / np.maximum(_sum(np.abs(g), 18), 1e-12)
        d["against"] = np.where(n >= 10, _sum(np.where(down == 1, g, np.where(np.isfinite(g), 0, np.nan)), WEEK) / (s * np.sqrt(np.maximum(n, 1))), np.nan)
        d["upturn"] = _sum(np.where(np.isfinite(g), np.where(g > 0, q, 0 * q), np.nan), WEEK) / _sum(np.where(np.isfinite(g), q, np.nan), WEEK)
        d["own14"] = _sum(g, 14 * BPD)
        d["z14"], d["z1"] = d["own14"] / (s * np.sqrt(14 * BPD)), _sum(g, BPD) / (s * np.sqrt(BPD))
        path, full = np.cumsum(np.nan_to_num(g), 0), np.isfinite(_sum(g, 121))
        hi, lo = np.full(g.shape, np.nan), np.full(g.shape, np.nan)
        for i in range(g.shape[1]):
            w = np.lib.stride_tricks.sliding_window_view(path[:, i], 120)[:-1]
            hi[120:, i], lo[120:, i] = w.max(1), w.min(1)
        d["new_high"] = full & (path > hi)
        d["range"] = np.where(full, (hi - lo) / (s * np.sqrt(120)), np.nan)
    return d


def places(v, ok) -> np.ndarray:
    """Place 0..1 among the eligible coins of the bar that have the number; NaN with fewer than ten of them."""
    v = np.where(ok & np.isfinite(v), v, np.nan)
    n = np.isfinite(v).sum(1, keepdims=True)
    o = np.where(np.isfinite(v), v, np.inf).argsort(1, kind="stable").argsort(1, kind="stable")
    return np.where(np.isfinite(v) & (n >= 10), (o + .5) / np.maximum(n, 1), np.nan)


def fresh(m) -> np.ndarray:
    """The bars at which the rule holds and did not hold at any of the 18 before."""
    s = np.vstack([np.zeros((1, m.shape[1]), np.int32), np.cumsum(m, 0, dtype=np.int32)])
    a = np.maximum(np.arange(len(m)) - 18, 0)
    return m & (s[:-1] == s[a])


def rules(d: dict, ok, quiet) -> dict:
    """{rule: signals}; rules whose data are absent are left out."""
    calm = ok & np.asarray(quiet)[:, None]
    p, z = {k: places(d[k], ok) for k in ("smooth", "against", "upturn", "buydev", "buy3d", "oi3", "accounts", "range") if k in d}, d["z3"]
    with np.errstate(invalid="ignore"):
        up, out = z >= 1, {"LONE": z >= 1.5, "SMOOTH": (z >= 1) & (p["smooth"] >= HIGH), "AGAINST": (z >= 1) & (p["against"] >= HIGH), "UPTURN": (z >= 1) & (p["upturn"] >= HIGH)}
        out["DIP"], out["DEEP"], out["TURN"] = z <= -1.5, d["z14"] <= -1.5, (d["z14"] <= -1.5) & (d["z1"] >= 1)
        first = d["new_high"] & ~np.vstack([np.zeros((1, z.shape[1]), bool), d["new_high"][:-1]])
        out["BASE"] = fresh(d["new_high"]) & first & (p["range"] <= 1 / 3)
        if "buydev" in d:
            out["BUYERS"] = up & (p["buydev"] >= HIGH)
            out["STOCKING"] = (np.abs(z) < 1) & (d["own14"] < 0) & (p["buy3d"] >= HIGH)
            out["TOGETHER"] = up & (places((p["smooth"] + p["against"] + p["upturn"] + p["buydev"]) / 4, ok) >= .9)
        if "oi3" in d:
            out["NEWMONEY"], out["DOUBTED"] = up & (p["oi3"] >= HIGH), up & (p["accounts"] <= 1 - HIGH)
    return {k: fresh(v & calm) for k, v in out.items()}


def moved(x, seed: int) -> np.ndarray:
    """The known rows of every coin moved in a circle by 180 days or more; the unknown stay unknown."""
    y, rng, gap = np.array(x), np.random.default_rng(seed), 180 * BPD
    for i in range(x.shape[1]):
        k = np.flatnonzero(np.isfinite(x[:, i]))
        n = len(k)
        if n > 1:
            y[k, i] = np.roll(x[k, i], int(rng.integers(gap, n - gap + 1)) if n >= 2 * gap else n // 2)
    return y


# ------------------------------------------------------------------ data
def data() -> None:
    import spot_demand as S
    names = E.load()["names"].tolist()
    q = C.turnover({s: C.pieces(s) for s in names}, names)
    buy = np.full((2, E.N, len(names)), np.nan, np.float32)
    for c, s in enumerate(names):
        z = S.F._npz(S.folder() / f"{s}.npz")
        if z is not None and len(z["t"]):
            v = S.of_coin(z, np.arange(E.N))
            buy[0, :, c], buy[1, :, c] = v[:, 2], v[:, 3]
    np.savez(folder() / "data.npz", q=q, buy3d=buy[0], buydev=buy[1], names=np.array(names))
    print("known", np.isfinite(q).mean().round(3), np.isfinite(buy).mean((1, 2)).round(3))


def outside(names) -> dict:
    """Turnover, buying and futures numbers, bars x coins."""
    import futures_start as FS
    with np.load(folder() / "data.npz") as z:
        assert z["names"].tolist() == names
        out = {k: z[k] for k in ("q", "buy3d", "buydev")}
    with np.load(FS.folder() / "table.npz") as z:
        assert z["names"].tolist() == names
        for k, i in (("oi3", 1), ("accounts", 4)):
            out[k] = np.full((E.N, len(names)), np.nan, np.float32)
            out[k][FS.FROM:] = z["Z"][:, :, i]
    return out


def learned(D: dict, d: dict, quiet, years) -> np.ndarray:
    """START's inputs and the new numbers, trained to find the first third of a rise of the own path."""
    bar, coin, nc = D["bar"].astype(np.int64), D["coin"].astype(np.int64), D["core"]
    lab, core = np.full(len(bar), np.nan), coin < nc
    lab[core] = I.own_labels(D["c"][:, :nc].astype(float), D["last"][:, :nc])[bar[core], coin[core]]
    X, out = np.column_stack([D["X"], *[d[k][bar, coin].astype(np.float32) for k in LEARN]]), np.zeros(D["o"].shape, bool)
    for y in years:
        a, lo, hi = E.at(f"{y}-01-01") - 90 * BPD, E.at(f"{y}-01-01"), E.at(f"{y + 1}-01-01")
        k, r = core & W.train_rows(bar, y) & np.isfinite(lab), np.flatnonzero((bar >= a) & (bar < hi))
        v = E._fill(np.full((hi - a, out.shape[1]), np.nan, np.float32), bar[r] - a, coin[r], np.mean([E.model(False, X[k], lab[k], s).predict_proba(X[r])[:, 1] for s in SEEDS], 0))
        with np.errstate(invalid="ignore"):
            out[lo:hi] = (v >= E.floors(v[:, :nc], 1.5)[:, None])[lo - a:]
        print("   learned", y, int(k.sum()), "rows", round(100 * float(lab[k].mean()), 1), "% positive", time.strftime("%H:%M"), flush=True)
    ok = np.zeros(out.shape, bool)
    ok[bar, coin] = True
    return fresh(out & ok & np.asarray(quiet)[:, None])


def history(w: int, need_rows: bool) -> tuple:
    """(bench with X if asked, START signals, silent bars)"""
    if w == 0:
        with np.load(SP.folder() / "masks0.npz") as z:
            s, q = np.unpackbits(z["START"], axis=0, count=E.N).astype(bool), np.unpackbits(z["SILENT"], axis=0, count=E.N).astype(bool)
        D = E.load()
        if need_rows:
            R = E.rows(0)
            if not (np.array_equal(R["bar"], D["bar"]) and np.array_equal(R["coin"], D["coin"])):
                raise SystemExit("the rows differ from the bench")
            D["X"] = R["X"]
        return D, s, q
    R = E.rows(w)
    m = (T.ms(T.START) + np.arange(E.N, dtype=np.int64) * E.P.BAR_MS).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    M = SP.signals({**R, "year_of": m}, ())
    if not need_rows:
        del R["X"]
    return E.unpack(R), M["START"], M["SILENT"]


def signals(D: dict, quiet, Q: dict, names, years, shift: int = 0) -> tuple:
    q = {k: moved(v, shift + i) if shift and k != "q" else v for i, (k, v) in enumerate(Q.items())}
    d = {**descriptors(D["c"], D["last"], D["ok"], q["q"]), **{k: v for k, v in q.items() if k != "q"}}
    S = rules(d, D["ok"], quiet)
    if "LEARNED" in names:
        S["LEARNED"] = learned(D, d, quiet, years)
    return {k: TC.inside(D, S[k], years) for k in names}, d


# ------------------------------------------------------------------ judgement
def against_random(m, ok, values, seed: int = 1231, draws: int = DRAWS) -> dict:
    """The mean of values(mask) against random eligible coins at the same bars, the same number at each."""
    rng, own = np.random.default_rng(seed), values(m)
    bars, n, V, cut = np.flatnonzero(m.any(1)), m.sum(1), [], []
    for _ in range(draws):
        x = np.zeros(m.shape, bool)
        for j in bars:
            w = np.flatnonzero(ok[j])
            x[j, rng.choice(w, min(n[j], len(w)), replace=False)] = True
        v = values(x)
        V.append(float(v.mean()))
        cut.append(C.without_best(v))
    mean, sd = float(np.mean(V)), float(np.std(V))
    return {"above": 100 * float(np.mean(own.mean() > np.array(V))), "random": mean, "random_sd": sd, "random_cut": float(np.mean(cut)), "edge": (float(own.mean()) - mean) / max(sd, 1e-9)}


def measure(D: dict, m, exit_: str, years, cache: dict, ok) -> tuple:
    t = C.play(D, m, exit_, cache)
    r = TC.stats(D, t, years)
    if r["n"] < 2 * LEAST or r["least"] < LEAST:
        return {**r, "above": 0., "random": 0., "random_cut": 0., "cut": -99., "edge": -99.}, t
    k = np.zeros(m.shape, bool)
    f = TC.firsts(t)
    k[t["j"][f].astype(int), t["c"][f].astype(int)] = True
    return {**r, **TC.more(D, t), **against_random(k, ok, lambda x: E.whole(C.play(D, x, exit_, cache), "excess"))}, t


def fine(r: dict, above: float) -> bool:
    return bool(r["net"] > 0 and min(r["years"].values()) > 0 and r["p"] >= LEVEL and r["above"] >= above and r["cut"] > r["random_cut"])


def choose(R: dict):
    ok = [n for n, r in R.items() if r["least"] >= LEAST and fine(r, 90)]
    return max(ok, key=lambda n: R[n]["edge"], default=None)


def passed(r: dict, fair, shift) -> bool:
    return bool(fine(r, 80) and sum(r["excess"] > v for v in fair) >= 4 and (shift is None or sum(r["excess"] > v for v in shift) >= 4) and r["book_both"] > r["book_start"])


def need(q: dict) -> dict:
    out = {g: n for g, n in q.items() if n}
    if not out:
        raise SystemExit("no rule was chosen: the check years stay closed")
    return out


def anatomy(D: dict, d: dict, quiet, years) -> dict:
    """Rank correlation of every number with the next days inside the bar; silent bars, one a day; mean of months and t."""
    from scipy.stats import rankdata
    j = np.flatnonzero(np.asarray(quiet) & np.isin(D["year"], years) & (np.arange(E.N) % BPD == BPD - 1))
    out = {}
    for k in ("z3", "smooth", "against", "upturn", "range", "buydev", "buy3d", *(("oi3", "accounts") if min(years) >= 2022 else ())):
        for days in (3, 7, 14):
            by = {}
            for a in j:
                b = a + 1 + days * BPD
                if b >= E.N:
                    continue
                with np.errstate(invalid="ignore"):
                    v = D["px"][b] / D["px"][a + 1]
                w = np.flatnonzero(D["ok"][a] & np.isfinite(d[k][a]) & np.isfinite(v))
                if len(w) >= 10:
                    by.setdefault(int(D["month"][a]), []).append(np.corrcoef(rankdata(d[k][a, w]), rankdata(v[w]))[0, 1])
            x = np.array([np.nanmean(v) for v in by.values()])
            out[f"{k} {days}d"] = [round(float(x.mean()), 4), round(float(x.mean() / x.std(ddof=1) * len(x) ** .5), 2)] if len(x) > 2 else None
    return out


# ------------------------------------------------------------------ steps
def eligible(D: dict, d: dict, name: str) -> np.ndarray:
    return D["ok"] & np.isfinite(d["oi3" if name == "NEWMONEY" else "accounts"]) if name in FUTURES else D["ok"]


def write(out: dict, part: str) -> None:
    import provenance as PV
    (T.RES / f"LONE_RISER{part and '_' + part}.json").write_text(json.dumps({"spec": "lone-riser-1231-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")


def first(part: str) -> None:
    import provenance as PV
    D, _, quiet = history(0, not part)
    Q, cache, R, best, look = outside(D["names"].tolist()), {}, {}, {}, {}
    for g, (names, years, _) in ROUNDS[part].items():
        S, d = signals(D, quiet, Q, names, years)
        look[g] = anatomy(D, d, quiet, years)
        print(g, json.dumps(look[g]), flush=True)
        R[g] = {}
        for n in names:
            for x in EXITS:
                r = R[g][f"{n}|{x}"] = measure(D, S[n], x, years, cache, eligible(D, d, n))[0]
                print(time.strftime("%H:%M"), f"{n}|{x}", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        best[g] = choose(R[g])
    q = {"chosen": best, "first": R, "anatomy": look, "provenance": PV.block()}
    (folder() / f"choice{part}.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
    if not any(best.values()):
        write({"verdict": "NO_RULE", "chosen": best, "first": R, "anatomy": look}, part)
    print("chosen", best)


def fair(w: int, q: dict, part: str) -> None:
    f, best = folder() / f"w{w}{part and '_' + part}.json", need(q["chosen"])
    if f.exists():
        return
    D, _, quiet = history(w, any(n.startswith("LEARNED") for n in best.values()))
    Q, out = outside(D["names"].tolist()), {}
    for g, b in best.items():
        n, x = b.split("|")
        years = ROUNDS[part][g][2]
        S, _ = signals(D, quiet, Q, (n,), years)
        out[g] = TC.stats(D, C.play(D, S[n], x, {}), years)
    f.write_text(json.dumps(out), encoding="utf-8")
    print("fair", w, "done", flush=True)                            # no number is shown before the check


def check(q: dict, part: str) -> None:
    best = need(q["chosen"])
    F = [json.loads((folder() / f"w{w}{part and '_' + part}.json").read_text(encoding="utf-8")) for w in WORLDS]
    D, start, quiet = history(0, any(n.startswith("LEARNED") for n in best.values()))
    Q, cache, out = outside(D["names"].tolist()), {}, {}
    for g, b in best.items():
        n, x = b.split("|")
        years = ROUNDS[part][g][2]
        S, d = signals(D, quiet, Q, (n,), years)
        r, t = measure(D, S[n], x, years, cache, eligible(D, d, n))
        s = C.play(D, TC.inside(D, start, years), "B", cache)
        one, two = SP.pool(D, [s], years), SP.pool(D, [s, t], years)
        r.update(book_start=sum(v["growth"] for v in one.values()), book_both=sum(v["growth"] for v in two.values()), books=[one, two])
        shift = [TC.stats(D, C.play(D, signals(D, quiet, Q, (n,), years, 100 * k)[0][n], x, cache), years)["excess"] for k in range(1, 6)] if n in BUYING + FUTURES else None
        fairs = [f[g]["excess"] for f in F]
        up, mid = SP.large(D, years)
        a, c = (SP.caught(up, mid, z["e"].astype(int), z["c"].astype(int)) for z in (s, t))
        out[b] = {"verdict": "PASSED" if passed(r, fairs, shift) else "NOT_PASSED", "check": r, "fair": fairs, "shifted": shift, "sees": 1.683 * (r["80"][1] - r["80"][0]) / 2.563,
                  "large_rises": len(up), "start_catches": 100 * float(a.mean()), "both_catch": 100 * float((a | c).mean()), "start": TC.stats(D, s, years)}
    write({"candidates": out, **{k: q[k] for k in ("chosen", "first", "anatomy")}}, part)
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = list(sys.argv[1:] if argv is None else argv)
    part = "2" if a[-1:] == ["round2"] else ""
    a = a[:-1] if part else a
    if a not in (["data"], ["choose"], ["check"]) and not (len(a) == 2 and a[0] == "fair"):
        print(__doc__)
        return 0
    PV.require_clean()
    if a[0] in ("data", "choose"):
        data() if a[0] == "data" else first(part)
        return 0
    q = json.loads((folder() / f"choice{part}.json").read_text(encoding="utf-8"))
    fair(int(a[1]), q, part) if a[0] == "fair" else check(q, part)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
