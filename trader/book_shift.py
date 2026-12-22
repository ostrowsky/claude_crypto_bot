"""Own-coin order book shifted towards bids over a day: money against same-position bars (book-shift-1222-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -u book_shift.py run [--recheck]
Reads bars before 2026 and the depth files on disk. No network, no order.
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

import p6_core as P               # noqa: E402
import p6_null as U               # noqa: E402

DAY = 86_400_000
LO, HI, END = "2023-02-01", "2025-11-01", "2026-01-01"
BACK, NEED, NET1D, ALPHA = 180 * DAY, 200, 2, .025


def selected(t, x):
    """(selected, usable): x at or above the 2/3 quantile of the values of the previous 180 days, strictly earlier than t."""
    out, ok, has = np.zeros(len(t), bool), np.zeros(len(t), bool), np.isfinite(x)
    o = np.flatnonzero(has)[np.argsort(t[has], kind="stable")]
    ts, v = t[o], x[o]
    a, b = np.searchsorted(ts, ts - BACK), np.searchsorted(ts, ts)
    for i, j in enumerate(o):
        if b[i] - a[i] >= NEED:
            ok[j], out[j] = True, v[i] >= np.quantile(v[a[i]:b[i]], 2 / 3)
    return out, ok


def last_day(t, c, at) -> np.ndarray:
    """Log return of the six 4h bars closed before each fill; nan when a bar is missing."""
    out = np.full(len(at), np.nan)
    i = np.searchsorted(t, at)
    k = np.flatnonzero(i >= 7)
    k = k[at[k] - t[i[k] - 7] == 7 * P.BAR_MS]
    out[k] = np.log(c[i[k] - 1] / c[i[k] - 7])
    return out


def general(r: dict, coins: set) -> dict:
    """Ordinary bars of the coins as the judged group, all ordinary bars as controls."""
    c = np.flatnonzero(~r["src"])
    g = c[np.isin(r["coin"][c], sorted(coins)) & np.isfinite(r["x"][c])]
    k = np.r_[g, c]
    return {**{f: v[k] for f, v in r.items()}, "src": np.arange(len(k)) < len(g)}


def judge(r: dict, boot: int = 20_000) -> dict:
    import n_common as C
    from experiment_p6_newdata import _diff_ci
    sel, ok = np.zeros(len(r["t"]), bool), ~r["src"]
    s = np.flatnonzero(r["src"])
    sel[s], ok[s] = selected(r["t"][s], r["x"][s])
    if ok[s].sum() < NEED:
        raise ValueError(f"only {int(ok[s].sum())} usable entries: a data fault, not a result")
    r = {f: v[ok] for f, v in r.items()}
    sel, mon = sel[ok], P.months(r["t"])
    i, nb = U.neighbours(r)
    a = sel[i]

    def excess(f, i, nb):
        return r[f][i] - np.nanmean(r[f][nb], 1)

    def ci(v, m, alpha=ALPHA):
        return {k: v for k, v in C.cluster_ci(v, m, alpha=alpha, boot=boot).items() if k in ("mean", "lo", "hi", "n", "n_clusters")}
    d = excess("held", i, nb)
    y = r["t"][i].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    out = {"entries": int(r["src"].sum()), "matched": int(len(i)), "share_selected": float(a.mean()), "balance_sd": U.balance(r, i[a], nb[a]),
           "selected": ci(d[a], mon[i][a]), "rest": ci(d[~a], mon[i][~a]), "selected_minus_rest": _diff_ci(d, a, ~a, mon[i], ALPHA, boot),
           "selected_rebalanced": ci(excess("reb", i, nb)[a], mon[i][a]), "net_selected": ci(r["net"][i][a], mon[i][a]),
           "net_rest": float(r["net"][i][~a].mean()), "minus_market_selected": ci(r["held"][i][a], mon[i][a]),
           "early_selected": float(np.nanmean(r["early"][i][a])), "early_rest": float(np.nanmean(r["early"][i][~a])),
           "by_year": {int(u): [int((a & (y == u)).sum()), round(float(d[a & (y == u)].mean()), 2), round(float(d[~a & (y == u)].mean()), 2)] for u in np.unique(y)}}
    e = {**r, "extra": np.nan_to_num(r["r24"]) / r["sd"]}
    i2, nb2 = U.neighbours(e)
    a2 = sel[i2]
    out["r24_in_sd"] = [round(float(e["extra"][i][a].mean()), 3), round(float(e["extra"][i][~a].mean()), 3)]
    out["selected_matched_on_last_day_too"] = ci(excess("held", i2, nb2)[a2], mon[i2][a2])
    c, q = out["selected"], out["selected_minus_rest"]
    gap = [abs(v) for k in (out["balance_sd"], U.balance(r, i[~a], nb[~a])) for v in k.values()]
    out["worst_balance_sd"] = max(gap)
    out["detectable_pp"] = None if c["lo"] is None else round((2.241 + .842) * (c["hi"] - c["lo"]) / (2 * 2.241), 2)
    out["checks"] = {"above_same_position": c["lo"] is not None and c["lo"] > 0, "above_rest": q["lo"] > 0,
                     "not_the_last_day_return": out["selected_matched_on_last_day_too"]["mean"] > 0,
                     "balanced": max(gap) <= .10}
    out["advances"] = all(out["checks"].values())
    return out


# ------------------------------------------------------------------ data
def stores() -> tuple:
    """(continuous record of 30 perps, days around P6 signals); a worktree has no runtime of its own."""
    import experiment_p6_newdata as E
    return E.DATA / "bookdepth", E.DATA / "p6_depth" / "book"


def _coin(sym):
    import bookdepth as B
    import experiment_p6_newdata as E
    import p6_depth as D
    pm = json.loads((E.DATA / "p6" / "perps.json").read_text(encoding="utf-8"))
    lo, hi, end = (E.ms(d) for d in (LO, HI, END))
    b = E.own_bars(sym)
    if len(b["t"]):
        k = b["t"] < end
        b = {x: y[k] for x, y in b.items()}
    if not len(b["t"]):
        return b["t"], np.zeros(0), None, False
    seg = [g for g in P.split(b) if g["t"][-1] >= lo and len(g["t"]) >= P.SD_DAYS * P.BPD + P.BPD]
    z = [q for q in (U.rows(sym, g, lo, hi, live=False) for g in seg) if len(q["t"])]
    if not z:
        return b["t"], b["o"], None, False
    r = U.join(z)
    r["r24"], r["x"] = last_day(b["t"], b["c"], r["t"]), np.full(len(r["t"]), np.nan)
    full, near = (B.load(pm[sym], d) if sym in pm else None for d in stores())
    for i, t in enumerate(r["t"]):
        book = (near if near is not None else full) if r["src"][i] else full
        if book is not None:
            r["x"][i] = D.features(book, int(t))[NET1D]
    return b["t"], b["o"], r, full is not None


def study() -> dict:
    import experiment_p6_newdata as E
    import p6_depth as D
    s = E.own_pairs()
    with Pool(8) as p:
        z = p.map(_coin, s, 4)
    r = U.join([q[2] for q in z if q[2] is not None])
    m = D.Market({i: (q[0], q[1]) for i, q in enumerate(z) if len(q[0])})
    i0 = m.bar(r["t"])
    i1 = np.minimum(i0 + r["h"].astype(int), len(m.level) - 1)
    r["held"], r["reb"] = r["net"] - 100 * m.held(i0, i1), r["net"] - 100 * m.rebalanced(i0, i1)
    out = {"window": [LO, HI], "P": judge(r), "G": judge(general(r, {c for c, q in zip(s, z) if q[3]}))}
    return {**out, "verdict": "ADVANCE" if out["P"]["advances"] or out["G"]["advances"] else "CLOSED"}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a[:1] != ["run"]:
        print(__doc__)
        return 0
    f = E.RES / "BOOK_SHIFT.json"
    if "--recheck" not in a:
        PV.require_clean()
        if f.exists():
            sys.exit("already run")
    r = json.loads(json.dumps(study()))
    if "--recheck" in a:
        bad = U.differences(r, json.loads(f.read_text(encoding="utf-8")))
        print(f"DIFFERENT FROM THE FIRST RUN: {bad}" if bad else f"reproduced, {len(r)} fields")
        return 0
    f.write_text(json.dumps({"spec": "book-shift-1222-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
