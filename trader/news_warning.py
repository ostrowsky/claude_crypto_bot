"""Is a burst of news a reason to leave a trend trade or to skip it? (news-warning-1225-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 news_warning.py opens | choose | look
Reads trader/runtime/outside/{news,cause}, the price tables of rule_mix and the 15m archive; writes docs/audit/results/NEWS_WARNING_*.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import outside as O               # noqa: E402
import p6_core as P               # noqa: E402
import rule_mix as R              # noqa: E402
import trend_picker as T          # noqa: E402

BPD, KEEP = P.BPD, P.KEEP
guard = R.blocked


def trades(D: dict):
    """Entry bars and coins: first HIGH5 bar, one position per coin until exit B."""
    S = R.first(np.asarray(D["HIGH5"], bool)) & np.isfinite(D["net_B"])
    J, C = [], []
    for c in range(S.shape[1]):
        free = 0
        for j in np.flatnonzero(S[:, c]).tolist():
            if j >= free and D["x_B"][j, c] > j:
                J.append(j)
                C.append(c)
                free = D["x_B"][j, c]
    return np.array(J, int), np.array(C, int)


def bursts(z: np.ndarray, thr: float) -> np.ndarray:
    return R.first(np.where(np.isfinite(z), z, -np.inf) >= thr)


def leave(D: dict, z: np.ndarray, thr: float, profit) -> dict:
    """Trades with an earlier sale: decision bar k (a day's last bar), filled at open k + 1, against exit B."""
    J, C = trades(D)
    B, o = bursts(z, thr), D["o"]
    out = {k: [] for k in ("i", "k", "diff", "near")}
    for i, (j, c) in enumerate(zip(J.tolist(), C.tolist())):
        x = int(D["x_B"][j, c])
        for d in range(j // BPD, len(z)):
            k = d * BPD + BPD - 1
            if k + 1 >= x:
                break
            if k <= j or not B[d, c] or not np.isfinite(o[k + 1, c]):
                continue
            gain = o[k + 1, c] / o[j + 1, c]
            if profit is not None and 100 * (gain - 1) < profit:
                continue
            top = j + 1 + int(np.nanargmax(o[j + 1:x + 1, c]))
            for name, v in (("i", i), ("k", k), ("diff", 100 * (gain * KEEP - 1) - D["net_B"][j, c]), ("near", abs(k + 1 - top) <= BPD)):
                out[name].append(v)
            break
    return {k: np.array(v) for k, v in out.items()} | {"J": J, "C": C}


def known(z: np.ndarray, j: np.ndarray, c: np.ndarray) -> np.ndarray:
    """News z of the last UTC day that is over when bar j closes."""
    d = (j + 1) // BPD - 1
    return np.where(d >= 0, z[np.maximum(d, 0), c], np.nan)


def gap(d: np.ndarray, on: np.ndarray, month: np.ndarray) -> dict:
    """Mean of the kept entries minus mean of the skipped ones, months resampled together."""
    ok = np.isfinite(d)
    d, on = d[ok], on[ok]
    u, i = np.unique(month[ok], return_inverse=True)
    S = [np.bincount(i, np.where(m, d, 0), len(u)) for m in (~on, on)]
    N = [np.bincount(i, m, len(u)) for m in (~on, on)]
    w = np.random.default_rng(1225).integers(0, len(u), (10_000, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = S[0][w].sum(1) / N[0][w].sum(1) - S[1][w].sum(1) / N[1][w].sum(1)
    b = b[np.isfinite(b)]
    return {"value": d[~on].mean() - d[on].mean(), "p": (b > 0).mean(), "z": (d[~on].mean() - d[on].mean()) / max(b.std(), 1e-9), "range_80": np.percentile(b, [10, 90]).round(2).tolist()}


def judge(D: dict, z: np.ndarray, kind: str, thr: float, profit):
    net, mo, yr = D["net_B"], D["month"], D["year"]
    if kind == "LEAVE":
        r = leave(D, z, thr, profit)
        J, C, i = r["J"], r["C"], r["i"]
        if len(i) < 20:
            return None
        v, m, y = r["diff"], mo[J[i]], yr[J[i]]
        b = T.draws(v, m, 10_000)
        base = net[J, C]
        new = base.copy()
        new[i] += v
        big = base[i] > 20
        out = {"n": len(i), "trades": len(J), "value": v.mean(), "p": (b > 0).mean(), "z": R.zscore(v, m), "range_80": np.percentile(b, [10, 90]).round(2).tolist(), "median": np.median(v),
               "near_top": r["near"].mean(), "all_before": base.mean(), "all_after": new.mean(), "big": int(big.sum()), "big_change": v[big].mean() if big.any() else 0.,
               "by_year": {int(a): [int((y == a).sum()), round(float(v[y == a].mean()), 2)] for a in np.unique(y)}}
    else:
        J, C = trades(D)
        cover = np.isfinite(z)
        F = np.vstack([np.zeros((BPD - 1, z.shape[1]), bool), np.repeat(cover, BPD, 0)])[:len(net)]
        m = R.bar_mean(np.where(F, net, np.nan))
        kz = known(z, J, C)
        k = np.isfinite(kz)
        J, C, on = J[k], C[k], kz[k] >= thr
        if on.sum() < 20:
            return None
        d = net[J, C] - m[J]
        y = yr[J]
        with np.errstate(invalid="ignore"):
            by = {int(a): [int((on & (y == a)).sum()), round(float(d[(y == a) & ~on].mean() - d[(y == a) & on].mean()), 2)] for a in np.unique(y[on])}
        out = {"n": int(on.sum()), "trades": len(J), **gap(d, on, mo[J]), "all_before": net[J, C].mean(), "all_after": net[J, C][~on].mean(), "by_year": by}
    out["good_years"] = float(np.mean([a[1] > 0 for a in out["by_year"].values()]))
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in out.items()}


def passes(r, bad: list, min_n: int, years: float) -> bool:
    return bool(r and r["n"] >= min_n and r["value"] > 0 and r["p"] >= R.LEVEL and r["good_years"] >= years and sum(b is None or r["value"] > b["value"] for b in bad) >= 4)


def names() -> list:
    return [f"LEAVE|{s}|{t}|{p}" for s in ("NEWS", "CAUSE") for t in (1.5, 3) for p in ("any", "5")] + [f"SKIP|{s}|{t}" for s in ("NEWS", "CAUSE") for t in (1.5, 3)]


# ------------------------------------------------------------------ files
def opens() -> None:
    """Open prices on the grid of the rule_mix tables."""
    import experiment_p6_newdata as E
    with np.load(R.folder() / "look_0.npz") as z:
        coins, n = z["coins"].tolist(), len(z["net_B"])
    out, t0 = np.full((n, len(coins)), np.nan), R.ms(R.START)
    for c, s in enumerate(coins):
        b = E.own_bars(s)
        if len(b["t"]):
            for g in T.mend(b):
                i = (g["t"] - t0) // P.BAR_MS
                k = (i >= 0) & (i < n)
                out[i[k], c] = g["o"][k]
    np.savez(R.folder() / "opens.npz", o=out, coins=np.array(coins))
    print(out.shape, int(np.isfinite(out).any(0).sum()))


class Window(O.Tables):
    def __init__(self, w: str):
        super().__init__(w)
        n = len(self.D["net_B"])
        with np.load(R.folder() / f"{w}_0.npz") as z:
            self.D["HIGH5"] = z["HIGH5"][self.a:self.a + n]
        with np.load(R.folder() / "opens.npz") as z:
            assert z["coins"].tolist() == self.coins
            self.D["o"] = z["o"][self.a:self.a + n]

    def run(self, name: str, world: int = 0):
        kind, src, thr, *p = name.split("|")
        return judge(self.D, self.form(f"{src}|RAW", world), kind, float(thr), None if p in ([], ["any"]) else float(p[0]))


def study(w: str, which: list, worlds: range, min_n: int, years: float) -> dict:
    W, rows = Window(w), {}
    for x in which:
        r, bad = W.run(x), [W.run(x, k) for k in worlds]
        rows[x] = {"real": r, "false": [b and [b["n"], round(b["value"], 2)] for b in bad], "passed": passes(r, bad, min_n, years)}
    return rows


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a == ["opens"]:
        opens()
        return 0
    if a not in (["choose"], ["look"]):
        print(__doc__)
        return 1
    PV.require_clean()
    f = {k: R.RES / f"NEWS_WARNING_{k.upper()}.json" for k in ("choose", "look")}
    if a[0] == "choose":
        rows = study("choose", names(), range(1, 6), 100, .6)
        fin = []
        for kind in ("LEAVE", "SKIP"):
            good = {x: v["real"]["z"] for x, v in rows.items() if v["passed"] and x.startswith(kind)}
            fin += sorted(good, key=good.get, reverse=True)[:1]
        out = {"finalists": fin, "rows": rows}
    else:
        ch = json.loads(f["choose"].read_text(encoding="utf-8")) if f["choose"].exists() else None
        why = guard(ch, f["look"].exists())
        if why:
            sys.exit(why)
        out = {"rows": study("look", ch["finalists"], range(6, 11), 40, 0)}
    f[a[0]].write_text(json.dumps({"spec": "news-warning-1225-spec.md", **out, "provenance": PV.block()}, indent=1, default=float), encoding="utf-8")
    print(out.get("finalists"))
    for x, v in out["rows"].items():
        print(x, v["passed"], {k: round(b, 2) if isinstance(b, float) else b for k, b in (v["real"] or {}).items()}, v["false"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
