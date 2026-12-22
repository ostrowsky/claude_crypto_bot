"""Growth of protocol fees as published that day: money against same-position bars (fees-as-published-1222-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -u fees_published.py run [--recheck]
Reads runtime/protocol_fees/ and bars before 2026 on disk. No network, no order.
"""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402
import p6_null as U               # noqa: E402
import protocol_fees as F         # noqa: E402

DAY, HOLD, BESIDE, WEEK = F.DAY, 7, 14, 42
MIN_ENTRIES, MIN_MONTHS = 1000, 12


def assign(coin, t, snaps, hold: int = HOLD):
    """(day of the snapshot a bar belongs to or -1, selected): the latest snapshot, from the next UTC day on, for `hold` days."""
    w, s = np.full(len(t), -1), np.zeros(len(t), bool)
    for day, z in sorted(snaps, key=lambda q: q[0]):
        k = (t >= (day + 1) * DAY) & (t < (day + 1 + hold) * DAY)
        w[k], s[k] = -1, False
        c = sorted(x for x, (a, b) in z.items() if a > 0 and b > 0)
        if not c:
            continue
        top = F._top(np.array([math.log(z[x][0] / 7 / (z[x][1] / 30)) for x in c]))
        w[k & np.isin(coin, c)] = day
        s[k & np.isin(coin, [x for x, u in zip(c, top) if u])] = True
    return w, s


def past_week(t, c, at) -> np.ndarray:
    """Log return of the 42 4h bars closed before each fill; nan when a bar is missing."""
    out = np.full(len(at), np.nan)
    i = np.searchsorted(t, at)
    k = np.flatnonzero(i >= WEEK + 1)
    k = k[at[k] - t[i[k] - WEEK - 1] == (WEEK + 1) * P.BAR_MS]
    out[k] = np.log(c[i[k] - 1] / c[i[k] - WEEK - 1])
    return out


def judge(r: dict, snaps: list, hold: int = HOLD, boot: int = 20_000) -> dict:
    import n_common as C
    from experiment_p6_newdata import _diff_ci
    w, s = assign(r["coin"], r["t"], snaps, hold)
    k = np.flatnonzero(w >= 0)
    if len(k) < MIN_ENTRIES or len(np.unique(P.months(r["t"][k]))) < MIN_MONTHS:
        raise ValueError(f"only {len(k)} entries: a data fault, not a result")
    q = {f: np.concatenate([v[k], v]) for f, v in r.items()}
    q["src"] = np.arange(len(q["t"])) < len(k)
    sel, mon = np.r_[s[k], np.zeros(len(r["t"]), bool)], P.months(q["t"])
    i, nb = U.neighbours(q)
    a, m = sel[i], mon[i]
    d = q["held"][i] - np.nanmean(q["held"][nb], 1)

    def ci(v, g):
        return {x: y for x, y in C.cluster_ci(v, g, boot=boot).items() if x in ("mean", "lo", "hi", "n", "n_clusters")}

    def trimmed(v):
        return float(np.sort(v)[:len(v) - max(1, len(v) // 100)].mean())
    y = q["t"][i].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    bal = [U.balance(q, i[x], nb[x]) for x in (a, ~a)]
    out = {"hold_days": hold, "entries": int(len(k)), "matched": int(len(i)), "snapshots": int(len(np.unique(w[k]))),
           "coins": int(len(np.unique(r["coin"][k]))), "share_selected": float(a.mean()), "balance_selected": bal[0], "balance_rest": bal[1],
           "selected": ci(d[a], m[a]), "rest": ci(d[~a], m[~a]), "selected_minus_rest": _diff_ci(d, a, ~a, m, .05, boot),
           "minus_market_selected": ci(q["held"][i][a], m[a]), "net_selected": ci(q["net"][i][a], m[a]), "net_rest": float(q["net"][i][~a].mean()),
           "without_best_1pct": [trimmed(d[a]), trimmed(d[~a])],
           "by_year": {int(u): [int((a & (y == u)).sum()), round(float(d[a & (y == u)].mean()), 2), round(float(d[~a & (y == u)].mean()), 2)] for u in np.unique(y)}}
    e = {**q, "extra": np.nan_to_num(q["r7"]) / q["sd"]}
    i2, nb2 = U.neighbours(e)
    a2, d2 = sel[i2], q["held"][i2] - np.nanmean(q["held"][nb2], 1)
    out["r7_in_sd"] = [round(float(e["extra"][i][x].mean()), 3) for x in (a, ~a)]
    out["selected_matched_on_last_week_too"] = ci(d2[a2], mon[i2][a2])
    c, z = out["selected"], out["selected_minus_rest"]
    out["worst_balance_sd"] = max(abs(v) for b in bal for v in b.values())
    out["detectable_pp"] = [round(2.8 * (x["hi"] - x["lo"]) / 3.92, 2) for x in (c, z)]
    out["checks"] = {"above_same_position": c["lo"] > 0, "above_rest": z["lo"] > 0,
                     "not_the_last_week_return": out["selected_matched_on_last_week_too"]["mean"] > 0, "balanced": out["worst_balance_sd"] <= .10}
    return {**out, "verdict": "PASSED" if all(out["checks"].values()) else "NOT_PASSED"}


# ------------------------------------------------------------------ data
def _week(a):
    import experiment_p6_newdata as E
    b = E.own_bars(a[0])
    k = b["t"] < E.ms(F.END)
    return past_week(b["t"][k], b["c"][k], a[1])


def study() -> dict:
    d, r = F.store(), F.bars()
    snaps = F.snapshots(d, F.coins(d))
    o = np.argsort(r["coin"], kind="stable")
    u, n = np.unique(r["coin"][o], return_counts=True)
    parts = np.split(o, np.cumsum(n)[:-1])
    r["r7"] = np.full(len(r["t"]), np.nan)
    with Pool(8) as p:
        for k, v in zip(parts, p.map(_week, [(str(c), r["t"][k]) for c, k in zip(u, parts)], 4)):
            r["r7"][k] = v
    if np.isfinite(r["r7"]).mean() < .9:
        raise ValueError("last-week return missing: a data fault")
    out = judge(r, snaps)
    return {**out, "beside_14_days": judge(r, snaps, BESIDE)}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a[:1] != ["run"]:
        print(__doc__)
        return 0
    f = E.RES / "FEES_AS_PUBLISHED.json"
    if "--recheck" not in a:
        PV.require_clean()
        if f.exists():
            sys.exit("already run")
    r = json.loads(json.dumps(study()))
    if "--recheck" in a:
        bad = U.differences(r, json.loads(f.read_text(encoding="utf-8")))
        print(f"DIFFERENT FROM THE FIRST RUN: {bad}" if bad else f"reproduced, {len(r)} fields")
        return 0
    f.write_text(json.dumps({"spec": "fees-as-published-1222-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
