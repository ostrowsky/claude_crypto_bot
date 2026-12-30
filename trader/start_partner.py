"""A partner for START that works only while START is silent (start-partner-1230-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 start_partner.py choose     2020-21, writes the choice
                                              start_partner.py fair N     1001-1005, the chosen one trained on a fair history
                                              start_partner.py check      2022-23, once
Writes trader/runtime/start_partner/ and docs/audit/results/START_PARTNER.json. Nothing after 2023 is read.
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
import trend_continuation as TC   # noqa: E402

E, T, W, BPD, YEARS, WORLDS, LEVEL = C.E, C.T, C.E.W, C.BPD, C.YEARS, C.WORLDS, C.LEVEL
FIRST, SECOND, LEAST, SEEDS, RANDOM = (2020, 2021), (2022, 2023), 25, (42, 1, 2), 20
QUIET, DAYS, LEAST_DAYS, PER_DAY = 6, 90, 15, 1.5
UP, DOWN, REACH = 1.25, .90, 180
SOLO = ("SPECIAL", "OWN", "AHEAD")
ADDED = {"CASCADE|B": .90}                                          # section 8 of the spec, before 2022-23 was opened
PARTNERS = (*SOLO, "CASCADE", "STACK")
GRID = {f"{p}|{x}": (p, x) for p in PARTNERS for x in ("B", "X8")}


def folder() -> Path:
    import experiment_p6_newdata as X
    d = X.DATA / "start_partner"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ territory and floor
def silent(s, known=None) -> np.ndarray:
    """No signal of any coin in the last six bars, the present one included; bars without a floor are not silence."""
    bad = np.asarray(s).any(1)
    if known is not None:
        bad = bad | ~known
    n = np.r_[0, np.cumsum(bad)]
    out = np.zeros(len(bad), bool)
    out[QUIET - 1:] = n[QUIET:] == n[:-QUIET]
    return out


def floors(v, q) -> np.ndarray:
    """Per bar: the score that 1.5 coin-days a silent day reached over the silent days among the previous 90 days."""
    d = len(v) // BPD
    x = np.where(np.isfinite(v) & np.asarray(q)[:, None], v, -np.inf)[:d * BPD].reshape(d, BPD, -1).max(1)
    quiet, out = np.asarray(q)[:d * BPD].reshape(d, BPD).any(1), np.full(d, np.nan)
    for i in range(1, d):
        k = np.arange(max(0, i - DAYS), i)
        k = k[quiet[k]]
        if len(k) >= LEAST_DAYS:
            z, m = np.sort(x[k].ravel())[::-1], int(PER_DAY * len(k)) - 1
            if m < len(z) and np.isfinite(z[m]):
                out[i] = z[m]
    return np.r_[np.repeat(out, BPD), np.full(len(v) - d * BPD, np.nan)]


# ------------------------------------------------------------------ targets
def ahead(o, c, last) -> np.ndarray:
    """1 = after a purchase at the next open a close 25% higher comes within 30 days before a close 10% lower."""
    n, out = len(c), np.full(np.shape(c), np.nan, np.float32)
    px = np.full(np.shape(c), np.nan)
    px[:-1] = np.where(last[:-1] > np.arange(1, n)[:, None], np.asarray(o, float)[1:], np.nan)
    c, open_ = np.asarray(c, float), np.isfinite(px)
    for h in range(1, REACH + 1):
        x = np.full(c.shape, np.nan)
        x[:-h] = np.where(last[:-h] > np.arange(h, n)[:, None], c[h:], np.nan)
        with np.errstate(invalid="ignore"):
            hi, lo = open_ & (x >= UP * px), open_ & (x <= DOWN * px)
        out[hi], out[lo] = 1., 0.
        open_ &= ~(hi | lo) & np.isfinite(x)
    out[open_] = 0.
    return out


def crossfit(year, train, fit, late=None) -> np.ndarray:
    """Every year is scored by a model of the other years, the late rows by a model of all training rows."""
    late, out = ~train if late is None else late, np.full(len(year), np.nan)
    for z in np.unique(year[~late]):
        k, r = train & (year != z), ~late & (year == z)
        if k.any():
            out[r] = fit(k)(np.flatnonzero(r))
    if late.any():
        out[late] = fit(train)(np.flatnonzero(late))
    return out


# ------------------------------------------------------------------ models of one history
def auc(y, s) -> float:
    o = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.
    p = y == 1
    return float((o[p].sum() - p.sum() * (p.sum() + 1) / 2) / max(p.sum() * (~p).sum(), 1))


def signals(D: dict, names=PARTNERS, note: bool = False) -> dict:
    """{partner: signals, START: signals, SILENT: bars}; every number at bar j is known at its close."""
    bar, coin, X, nc, K = D["bar"].astype(np.int64), D["coin"].astype(np.int64), D["X"], D["core"], len(D["names"])
    core, year, ok = coin < nc, D["year_of"][bar], np.zeros((E.N, K), bool)
    ok[bar, coin] = True
    solo = [p for p in SOLO if p in names or "STACK" in names]
    lab = {"SPECIAL": D["early"].astype(float)}
    dense_lab = {}
    if "OWN" in solo:
        import idea_round as I
        dense_lab["OWN"] = I.own_labels(D["c"][:, :nc].astype(float), D["last"][:, :nc])
    if "AHEAD" in solo or "CASCADE" in names:
        dense_lab["AHEAD"] = ahead(D["o"][:, :nc], D["c"][:, :nc], D["last"][:, :nc])
    for k, v in dense_lab.items():
        lab[k] = np.full(len(bar), np.nan)
        lab[k][core] = v[bar[core], coin[core]]
    out = {p: np.zeros((E.N, K), bool) for p in (*names, "START")}
    quiet = np.zeros(E.N, bool)
    for y in YEARS:
        a, lo, hi, t0 = E.at(f"{y}-01-01") - DAYS * BPD, E.at(f"{y}-01-01"), E.at(f"{y + 1}-01-01"), time.time()
        base, late = core & W.train_rows(bar, y), bar >= lo - T.PURGE * BPD
        good = base & np.isfinite(D["early"])
        past, now = np.flatnonzero(bar < lo), np.flatnonzero((bar >= a) & (bar < hi))

        def dense(r, v, size=hi, start=0):
            return E._fill(np.full((size - start, K), np.nan, np.float32), bar[r] - start, coin[r], v)

        # START as it is live, and cross-fitted before the year
        def fit(k):
            m = E.model(False, X[past[k]], D["early"][past[k]])
            return lambda r: m.predict_proba(X[past[r]])[:, 1]
        cross = crossfit(year[past], good[past], fit, late[past])
        live = E.model(False, X[good], D["early"][good]).predict_proba(X[now])[:, 1]
        v = dense(now, live, hi, a)
        f = E.floors(v[:, :nc], 1.5)
        with np.errstate(invalid="ignore"):
            out["START"][lo:hi] = (v >= f[:, None])[lo - a:]
            before = dense(past, cross, lo)
            g = E.floors(before[:, :nc], 1.5)
            old = before >= g[:, None]
        q = silent(np.vstack([old, out["START"][lo:hi]]), np.r_[np.isfinite(g), np.isfinite(f[lo - a:])])
        quiet[lo:hi] = q[lo:hi]
        score = np.full(len(bar), np.nan, np.float32)               # START's score as an input of the cascade
        score[past] = cross
        score[now[bar[now] >= lo]] = live[bar[now] >= lo]
        r, tr = now[q[bar[now]]], base & np.r_[q, np.zeros(E.N - len(q), bool)][bar]
        V = {}
        for p in solo:
            k = tr & np.isfinite(lab[p])
            V[p] = dense(r, np.mean([E.model(False, X[k], lab[p][k], s).predict_proba(X[r])[:, 1] for s in SEEDS], 0), hi, a)
        if "CASCADE" in names:
            k, r2 = tr & np.isfinite(lab["AHEAD"]) & (D["src"] > 0), r[D["src"][r] > 0]
            x2 = lambda i: np.column_stack([X[i], score[i]])        # noqa: B023,E731
            V["CASCADE"] = dense(r2, np.mean([E.model(False, x2(k), lab["AHEAD"][k], s).predict_proba(x2(r2))[:, 1] for s in SEEDS], 0), hi, a)
        if "STACK" in names:
            V["STACK"] = np.mean([E.ranks(V[p]) for p in SOLO], 0)
        for p in names:
            with np.errstate(invalid="ignore"):
                out[p][lo:hi] = (V[p] >= floors(V[p][:, :nc], q[a:hi])[:, None])[lo - a:]
        print("  ", y, "silent", round(100 * q[lo:hi].mean()), "% of the bars, before", round(100 * q[:lo][np.isfinite(g)].mean()), "%, rows", int(tr.sum()), round(time.time() - t0), "s", flush=True)
        if note and y in FIRST:
            i = r[(bar[r] >= lo) & core[r]]
            for p in solo:
                z = i[np.isfinite(lab[p][i])]
                print("     AUC in silence", p, round(auc(lab[p][z], V[p][bar[z] - a, coin[z]]), 3), "base", round(100 * float(lab[p][z].mean()), 1), "%", flush=True)
    return {**{k: v & ok for k, v in out.items()}, "SILENT": quiet}


def history(w: int, names=PARTNERS, note: bool = False) -> tuple:
    D = E.rows(w)
    m = (T.ms(T.START) + np.arange(E.N, dtype=np.int64) * E.P.BAR_MS).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    M = signals({**D, "year_of": m}, names, note)
    del D["X"]
    return E.unpack(D), M


# ------------------------------------------------------------------ numbers
def beside(D: dict, t: dict, exit_: str, cache: dict, years, rises=None) -> tuple:
    """Random eligible coins at the same bars, same number, same exit."""
    rng, out, share = np.random.default_rng(1230), [], []
    j, n = np.unique(t["j"][TC.firsts(t)].astype(int), return_counts=True)
    for _ in range(RANDOM):
        m = np.zeros(D["ok"].shape, bool)
        for a, k in zip(j, n):
            w = np.flatnonzero(D["ok"][a])
            m[a, rng.choice(w, min(k, len(w)), replace=False)] = True
        r = C.play(D, m, exit_, cache)
        out.append(float(E.whole(r, "excess").mean()))
        if rises is not None:
            share.append(caught(*rises, r["e"].astype(int), r["c"].astype(int)))
    return float(np.mean(out)), share


def measure(D: dict, m, exit_: str, years, cache: dict) -> tuple:
    t = C.play(D, TC.inside(D, m, years), exit_, cache)
    r = TC.stats(D, t, years)
    if r["n"] < 2:
        return {**r, "random": 0., "cut": -99.}, t
    return {**r, **TC.more(D, t), "random": beside(D, t, exit_, cache, years)[0]}, t


def half(c, up) -> np.ndarray:
    out = []
    for i, a, _, b in up:
        g = np.log(np.asarray(c[a:b + 1, i], float) / float(c[a, i]))
        out.append(a + int(np.flatnonzero(g >= g[-1] / 2 - 1e-9)[0]))
    return np.array(out)


def caught(up, mid, e, c) -> np.ndarray:
    """Which rises were bought after their low and not later than the bar at which half of them (in logs) was done."""
    return np.array([bool(((c == u[0]) & (e > u[1]) & (e <= h)).any()) for u, h in zip(up, mid)])


def large(D: dict, years, size: float = 1.3) -> tuple:
    up = D["up"][np.isin(D["year"][D["up"][:, 1]], years)]
    up = up[[bool(D["ok"][a:b + 1, i].any()) and D["c"][z, i] >= size * D["c"][a, i] for i, a, b, z in up]]
    return up, half(D["c"], up)


def choose(R: dict):
    ok = [n for n, r in R.items() if r["least"] >= LEAST and r["net"] > 0 and r["p"] >= LEVEL and all(v > 0 for v in r["years"].values()) and r["excess"] > r["random"] and r["cut"] > 0]
    return max(ok, key=lambda n: R[n]["80"][0], default=None)


def passed(r: dict, fair, level: float = LEVEL) -> bool:
    return bool(r["p"] >= level and all(v > 0 for v in r["years"].values()) and r["net"] > 0 and r["excess"] > r["random"] and sum(r["excess"] > v for v in fair) >= 4)


def need(q: dict) -> str:
    if not q.get("chosen"):
        raise SystemExit("no partner was chosen on 2020-21: 2022-23 stays closed")
    return q["chosen"]


def pool(D: dict, parts, years) -> dict:
    """START's trades and the partner's in one book of 20 slots, by year."""
    k = {q: np.concatenate([p[q] for p in parts]) for q in ("e", "c", "x", "w")}
    e, c, x, out = k["e"].astype(int), k["c"].astype(int), k["x"].astype(int), {}
    rnd = (e * 1_000_003 + c * 7_919) % 99_991 + 1.
    for y in years:
        i = D["year"][e - 1] == y
        out[y] = E.book(e[i], c[i], x[i], rnd[i], D["px"], D["mlog"], E.at(f"{y}-01-01"), E.at(f"{y + 1}-01-01"), 20, part=k["w"][i])
    return out


# ------------------------------------------------------------------ steps
def write(out: dict) -> None:
    import provenance as PV
    (T.RES / "START_PARTNER.json").write_text(json.dumps({"spec": "start-partner-1230-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")


def together(D: dict, M: dict, name: str, years, cache: dict) -> dict:
    p, x = GRID[name]
    s, t = C.play(D, TC.inside(D, M["START"], years), "B", cache), C.play(D, TC.inside(D, M[p], years), x, cache)
    up, mid = large(D, years)
    of = lambda z: caught(up, mid, z["e"].astype(int), z["c"].astype(int))                                # noqa: E731
    a, b = of(s), of(t)
    rnd = beside(D, t, x, cache, years, (up, mid))[1]
    return {"START|B": TC.stats(D, s, years), "book_start": pool(D, [s], years), "book_both": pool(D, [s, t], years), "large_rises": len(up), "start_catches": 100 * float(a.mean()),
            "both_catch": 100 * float((a | b).mean()), "start_and_random_catch": 100 * float(np.mean([(a | r).mean() for r in rnd]))}


def first() -> None:
    import provenance as PV
    D, M = history(0, note=True)
    if not np.array_equal(M["START"], E.mask(E.load(), "START")):
        raise SystemExit("START differs from the bench")
    np.savez_compressed(folder() / "masks0.npz", **{k: np.packbits(v, axis=0) for k, v in M.items()})
    y = np.isin(D["year"], FIRST)
    print("signals 2020-21", {k: int(v[y].sum()) for k, v in M.items()}, flush=True)
    R, cache = {}, {}
    for n, (p, x) in GRID.items():
        R[n] = measure(D, M[p], x, FIRST, cache)[0]
        print(n, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in R[n].items()}, flush=True)
    best = choose(R)
    more = together(D, M, best, FIRST, cache) if best else {}
    (folder() / "choice.json").write_text(json.dumps({"chosen": best, "first": R, "together": more, "provenance": PV.block()}, indent=1), encoding="utf-8")
    if best is None:
        write({"verdict": "NO_PARTNER", "chosen": None, "first": R})
    print("chosen", best, json.dumps(more))


def fair(w: int, q: dict) -> None:
    names, f = [need(q), *ADDED], folder() / f"w{w}.json"
    if f.exists():
        return
    D, M = history(w, tuple(dict.fromkeys(GRID[n][0] for n in names)))
    f.write_text(json.dumps({n: {str(y): TC.stats(D, C.play(D, TC.inside(D, M[GRID[n][0]], y), GRID[n][1], {}), y) for y in (FIRST, SECOND)} for n in names}), encoding="utf-8")
    print("fair", w, "done", flush=True)                            # no number is shown before the check


def check(q: dict) -> None:
    levels = {need(q): LEVEL, **ADDED}
    F = [json.loads((folder() / f"w{w}.json").read_text(encoding="utf-8")) for w in WORLDS]
    D, cache, out = E.load(), {}, {}
    with np.load(folder() / "masks0.npz") as z:
        M = {k: np.unpackbits(z[k], axis=0, count=E.N).astype(bool) for k in z.files}
    for n, level in levels.items():
        r = measure(D, M[GRID[n][0]], GRID[n][1], SECOND, cache)[0]
        fairs = [f[n][str(SECOND)]["excess"] for f in F]
        out[n] = {"verdict": "PASSED" if passed(r, fairs, level) else "NOT_PASSED", "level": level, "check": r, "fair": fairs, "fair_first": [f[n][str(FIRST)]["excess"] for f in F],
                  "together": together(D, M, n, SECOND, cache)}
    more = {n: together(D, M, n, FIRST, cache) for n in ADDED}
    write({"candidates": out, "first": q["first"], "together_first": {q["chosen"]: q["together"], **more}})
    print(json.dumps({**out, "together_first": more}, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a == ["choose"]:
        PV.require_clean()
        first()
    elif len(a) == 2 and a[0] == "fair" or a == ["check"]:
        PV.require_clean()
        q = json.loads((folder() / "choice.json").read_text(encoding="utf-8"))
        fair(int(a[1]), q) if a[0] == "fair" else check(q)
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
