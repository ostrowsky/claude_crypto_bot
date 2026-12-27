"""P6 on data it has not seen (p6-new-data-1218-spec.md): stage 0 on the own archive, stage 3 on new information.

  (from trader/) ../pyembed/python.exe -u experiment_p6_newdata.py stage0
  (from trader/) ../pyembed/python.exe -u experiment_p6_newdata.py S1 | S2 | S3 [--recheck]      one look each
Data are read from the main checkout's trader/runtime (a worktree has none). Research only: no order, no key.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

DATA = Path("D:/Projects/claude_crypto_bot/trader/runtime")
OUT = DATA / "p6"
RES = HERE.parent / "docs" / "audit" / "results"
STORES = ("history_bh", "history")


def ordinary(sym: str, bases: set) -> bool:
    import archive_bh as A
    import trading_universe as TU
    b = sym[:-4]
    return A.keep_symbol(sym) and b not in P.NOT_COINS and not TU.is_leveraged(b, bases)


def own_pairs() -> list:
    names = {q.name[:-8] for d in STORES for q in (DATA / d).glob("*USDT_15m.npz")}
    bases = {s[:-4] for s in names}
    return sorted(s for s in names if ordinary(s, bases))


def raw15(sym: str) -> dict:
    """15m bars of both stores, t o h l c v; empty dict without data."""
    parts = []
    for d in STORES:
        f = DATA / d / f"{sym}_15m.npz"
        if f.exists():
            with np.load(f) as z:
                x = {k: z[k] for k in ("t", "o", "h", "l", "c", "v")}
            k = x["t"] > (parts[-1]["t"][-1] if parts and len(parts[-1]["t"]) else -1)
            if k.any():
                parts.append({a: v[k] for a, v in x.items()})
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def own_bars(sym: str) -> dict:
    """4h bars of both 15m stores; q = close x base volume, an approximation of the quote turnover."""
    x = raw15(sym)
    if not x:
        return {"t": np.zeros(0, np.int64)}
    return P.to_4h(x["t"], x["o"], x["h"], x["l"], x["c"], x["c"] * x["v"])


def _last(sym):
    b = own_bars(sym)
    return int(b["t"][-1]) if len(b["t"]) else 0


def _one(a):
    sym, end = a
    b = own_bars(sym)
    return P.table(sym, b, end) if len(b["t"]) else []


def _pool(a):
    sym, end = a
    b = own_bars(sym)
    return P.pool_rows(sym, b, end) if len(b["t"]) else []


def save_rows(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.array([r[k] for r in rows]) for k in rows[0]})


def load_rows(path: Path) -> list:
    with np.load(path) as z:
        a = {k: z[k].tolist() for k in z.files}
    return [dict(zip(a, v)) for v in zip(*a.values())]


def stage0(log=print) -> dict:
    import provenance as PV
    PV.require_clean()
    t0 = time.time()
    syms = own_pairs()
    with Pool(6) as p:
        end = max(p.map(_last, syms, 8))
        rows = [r for x in p.map(_one, [(s, end) for s in syms], 8) for r in x]
        pool = P.make_pool([r for x in p.map(_pool, [(s, end) for s in syms], 8) for r in x])
    P.add_month_control(rows, pool)
    save_rows(OUT / "signals_own.npz", rows)
    np.savez_compressed(OUT / "pool_own.npz", **pool)
    year = np.array([int(str(np.datetime64(r["t"], "ms"))[:4]) for r in rows])
    r = {"spec": "p6-new-data-1218-spec.md", "stage": 0, "pairs": len(syms), "pairs_with_signals": len({x["coin"] for x in rows}),
         "end": str(np.datetime64(end, "ms")), "all": P.summary(rows), "from_2024": P.summary([x for x, y in zip(rows, year) if y >= 2024]),
         "month_control": P.summary(rows, control="m"),
         "month_control_from_2024": P.summary([x for x, y in zip(rows, year) if y >= 2024], control="m"),
         "by_year": {}, "why": {w: sum(x["why"] == w for x in rows) for w in ("trail", "zone", "cut", "open")}}
    for y in sorted(set(year)):
        z = [x for x, k in zip(rows, year) if k == y]
        if len(z) >= 30:
            s = P.summary(z)
            r["by_year"][int(y)] = {k: s[k] for k in ("n", "early", "c_early", "c_net", "median", "win")} | {"net": s["net"]["mean"]}
    r["gate"] = "PASS" if (r["all"]["early_diff"]["lo"] or 0) > 0 else "STOP"
    r["seconds"] = round(time.time() - t0)
    r["provenance"] = PV.block()
    (RES / "P6_STAGE0.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in r.items() if k != "provenance"}, indent=1))
    return r


# ------------------------------------------------------------------ stage 3: one ridge per source, one look
SPLIT, TEST_END, DAY = "2024-01-01", "2026-01-01", 86_400_000
MIN_TRAIN, MIN_TEST, LAMBDA, ALPHA = 500, 1000, 100., .05 / 3


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


def _score(X, f):
    return np.clip((np.where(np.isfinite(X), X, f["mu"]) - f["mu"]) / f["sd"], -5, 5) @ f["w"] + f["b"]


def fit(X, rows) -> dict:
    """Ridge on the net return of trades closed before 2024; the top-third cut and the sd terciles come from there too."""
    net = np.array([r["net"] for r in rows], float)
    end = np.array([r["t"] + r["days"] * DAY for r in rows])
    k = np.isfinite(X).any(1) & np.isfinite(net) & (end < ms(SPLIT))
    f = {"n": int(k.sum())}
    if f["n"] < MIN_TRAIN:
        return f
    x, y = X[k], np.clip(net[k], *np.percentile(net[k], [1, 99]))
    with np.errstate(invalid="ignore"):
        f["mu"] = np.array([c[np.isfinite(c)].mean() if np.isfinite(c).any() else 0. for c in x.T])
        f["sd"] = np.array([c[np.isfinite(c)].std() if np.isfinite(c).any() else 1. for c in x.T])
    f["sd"][~(f["sd"] > 1e-12)] = 1.
    z = np.clip((np.where(np.isfinite(x), x, f["mu"]) - f["mu"]) / f["sd"], -5, 5)
    f["b"], m = float(y.mean()), z.mean(0)
    f["w"] = np.linalg.solve(z.T @ z + LAMBDA * np.eye(z.shape[1]), z.T @ (y - f["b"]))
    f["b"] -= float(m @ f["w"])
    f["cut"] = float(np.quantile(_score(x, f), 2 / 3))
    f["sd_cuts"] = np.quantile([r["sd"] for r, q in zip(rows, k) if q], [1 / 3, 2 / 3])
    return f


def _diff_ci(v, a, b, month, alpha, boot, seed=29):
    """Mean of v over mask a minus over mask b, whole months resampled."""
    u, i = np.unique(month, return_inverse=True)
    S = [np.bincount(i, np.where(m, v, 0.), len(u)) for m in (a, b)]
    C = [np.bincount(i, m.astype(float), len(u)) for m in (a, b)]
    w = np.random.default_rng(seed).integers(0, len(u), (boot, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = S[0][w].sum(1) / C[0][w].sum(1) - S[1][w].sum(1) / C[1][w].sum(1)
    lo, hi = np.nanpercentile(d, [100 * alpha / 2, 100 - 100 * alpha / 2])
    return {"mean": float(v[a].mean() - v[b].mean()), "lo": float(lo), "hi": float(hi), "ci_level": round(1 - alpha, 4)}


def judge(X, rows, boot: int = 20_000) -> dict:
    import n_common as N
    f = fit(X, rows)
    t = np.array([r["t"] for r in rows])
    net = np.array([r["net"] for r in rows], float)
    k = np.isfinite(X).any(1) & np.isfinite(net) & (t >= ms(SPLIT)) & (t < ms(TEST_END))
    out = {"n_train": f["n"], "n_test": int(k.sum())}
    if f["n"] < MIN_TRAIN or k.sum() < MIN_TEST:
        return {**out, "verdict": "TOO_FEW"}
    q = [r for r, u in zip(rows, k) if u]
    net, month, year = net[k], P.months(t[k]), t[k].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    sel = _score(X[k], f) >= f["cut"]
    out.update(weights=f["w"].tolist(), n_selected=int(sel.sum()), filled=np.isfinite(X[k]).mean(0).round(3).tolist())
    if not 50 <= sel.sum() <= k.sum() - 50:
        return {**out, "verdict": "NOT_PASSED", "checks": {"selected_a_usable_share": False}}
    cell = month * 3 + np.searchsorted(f["sd_cuts"], [r["sd"] for r in q])
    _, ci_ = np.unique(cell, return_inverse=True)
    expect = (np.bincount(ci_, net) / np.bincount(ci_))[ci_]
    rest = _diff_ci(net, sel, ~sel, month, ALPHA, boot)
    rnd = N.cluster_ci((net - expect)[sel], month[sel], boot=boot)
    by = {int(y): {"selected": float(net[sel & (year == y)].mean()) if (sel & (year == y)).any() else float("nan"),
                   "all": float(net[year == y].mean())} for y in (2024, 2025)}
    known = np.array([r["known"] for r in q], bool)
    big = np.array([r["ahead"] >= np.log(1.3) for r in q])
    early = np.array([r["early"] for r in q], bool)
    share = {n: [float(x[known & sel].mean()), float(x[known].mean())] for n, x in (("big", big), ("early", early))}
    checks = {"selected_vs_rest": rest["lo"] > 0, "vs_random_same_month_and_volatility": rnd["lo"] is not None and rnd["lo"] > 0,
              "positive_and_better_each_year": bool(net[sel].mean() > 0 and all(v["selected"] > v["all"] for v in by.values())),
              "big_rises_kept": share["big"][0] >= share["big"][1]}
    return {**out, "verdict": "PASSED" if all(checks.values()) else "NOT_PASSED", "checks": checks, "net_selected": float(net[sel].mean()),
            "net_selected_ci": N.cluster_ci(net[sel], month[sel], boot=boot), "net_all": float(net.mean()), "selected_minus_rest": rest,
            "selected_minus_random": rnd, "by_year": by, "big_share_selected_all": share["big"], "early_share_selected_all": share["early"]}


def stage3(source: str, log=print) -> dict:
    import p6_features as F
    import provenance as PV
    PV.require_clean()
    g, mark = RES / f"P6_{source}.json", DATA / "experiments" / f"P6_{source}_OPENED.json"
    again = sys.argv[2:] == ["--recheck"]
    if mark.exists() and not again:
        sys.exit("the look was already taken")
    rows = [r for r in load_rows(OUT / "signals_own.npz") if r["t"] < ms(TEST_END)]
    cache = {}

    def bars(s):
        if s != "BTCUSDT":
            return own_bars(s)
        return cache.setdefault(s, own_bars(s))
    X = F.matrix(source, rows, bars)
    if not again:
        mark.write_text(json.dumps({"opened": str(np.datetime64("now"))}), encoding="utf-8")
    r = {"spec": "p6-new-data-1218-spec.md", "stage": 3, "source": source, "features": F.NAMES[source], "signals": len(rows), **judge(X, rows)}
    r = json.loads(json.dumps(r))
    if again:
        old = json.loads(g.read_text(encoding="utf-8"))
        old.pop("provenance")
        log("reproduced" if r == old else "DIFFERENT FROM THE FIRST RUN")
        return r
    g.write_text(json.dumps({**r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    log(json.dumps(r, indent=1))
    return r


if __name__ == "__main__":
    stage0() if sys.argv[1] == "stage0" else stage3(sys.argv[1])
