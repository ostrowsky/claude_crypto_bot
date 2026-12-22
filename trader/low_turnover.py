"""Do multi-day trades in low-turnover coins beat the rest? (low-turnover-coins-1222-spec.md). Research only, no order.

Entries are every 11th 4h bar of every pair (no entry rule), exit B, costs by the coin's own turnover, half of the value lost at a delisting.
  (from trader/) ../pyembed/python.exe -u low_turnover.py before | look [--recheck]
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

EVERY, DAYS, LOW, FEE, HIT = 11, 30, .4, .001, .5
CURVE, MARGIN = (8.567, -.457), 1.4                     # bp a side for 1 000 USDT against daily turnover, live book 2026-10..12
DEAD = 3 * 86_400_000
WINDOWS = {"before": ("2018-01-01", "2023-11-01", "2024-01-01"), "look": ("2024-01-01", "2026-01-01", "2027-01-01")}
FIELDS = ("coin", "t", "x", "turn", "net", "raw", "known", "full", "big")


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


def side_cost(turnover):
    """Fee plus half spread and impact of one side, as a fraction."""
    v = np.maximum(np.nan_to_num(np.asarray(turnover, float), nan=0.), 1.)
    return FEE + np.minimum(MARGIN * np.exp(CURVE[0]) * v ** CURVE[1], 200.) / 1e4


def net_of(ratio, c_in, c_out):
    return ratio * (1 - c_out) / (1 + c_in) - 1


def trailing(q) -> np.ndarray:
    """USDT a day over the DAYS before each bar; the bar itself is not used."""
    n, out, c = DAYS * P.BPD, np.full(len(q), np.nan), np.r_[0., np.cumsum(q)]
    if len(q) > n:
        out[n:] = (c[n:-1] - c[:-n - 1]) / DAYS
    return out


def trades(coin: str, b: dict, lo: int, hi: int, delisted: bool) -> dict:
    import p6_depth as D
    out, last = [], int(b["t"][-1])
    for g in P.split(b):
        n = len(g["t"])
        if n < DAYS * P.BPD + 2:
            continue
        s, w = P.prepare(g), trailing(g["q"])
        lab = P.labels(s)
        for e in range(DAYS * P.BPD, n - 1):
            if (int(g["t"][e]) // P.BAR_MS + P._seed("low", coin) % EVERY) % EVERY or not lo <= g["t"][e] < hi:
                continue
            if not (np.isfinite(s["sd"][e - 1]) and np.isfinite(s["atr"][e - 1])):
                continue
            r = D.exit_b(s, e)
            x = r["x"] if r["x"] > 0 else n - 1
            ratio = (1 + (r["net"] if r["x"] > 0 else r["last"])) / P.KEEP
            if r["x"] < 0 and delisted and int(g["t"][-1]) == last:
                ratio *= HIT
            net = 100 * float(net_of(ratio, side_cost(w[e]), side_cost(w[x])))
            d = P.grade(s, lab, e, {"x": r["x"], "net": net / 100})
            k = d["known"]
            out.append((coin, int(g["t"][e]), int(g["t"][x]), float(w[e]), net, 100 * (ratio - 1), k, 100. * d["full"] if k else np.nan,
                        100. * (d["ahead"] >= np.log(1.3)) if k else np.nan))
    return {f: np.array([r[i] for r in out], dtype=bool if f == "known" else None) for i, f in enumerate(FIELDS)}


class Board:
    """Trailing turnover of all pairs on one 4h grid: {pair: (t, turnover)}."""

    def __init__(self, z: dict):
        z = [(t[np.isfinite(v)], v[np.isfinite(v)]) for t, v in z.values()]
        z = [q for q in z if len(q[0])]
        self.t0 = min(int(t[0]) for t, _ in z)
        self.m = np.full((int(max(t[-1] for t, _ in z) - self.t0) // P.BAR_MS + 1, len(z)), np.nan)
        for i, (t, v) in enumerate(z):
            self.m[((t - self.t0) // P.BAR_MS).astype(int), i] = v

    def rank(self, t, v) -> np.ndarray:
        """Share of the pairs live at that bar whose trailing turnover is lower."""
        r = self.m[((np.asarray(t) - self.t0) // P.BAR_MS).astype(int)]
        with np.errstate(invalid="ignore"):
            return (r < np.asarray(v)[:, None]).sum(1) / np.maximum(np.isfinite(r).sum(1), 1)


def _trim(x):
    return float(x[x < np.quantile(x, .99)].mean())


def judge(r: dict, boot: int = 20_000) -> dict:
    import experiment_p6_newdata as E
    import n_common as N
    low, m = r["rank"] < LOW, P.months(r["t"])
    y = r["t"].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    v = r["held"]
    d = E._diff_ci(v, low, ~low, m, .05, boot)
    by = {int(u): float(v[low & (y == u)].mean() - v[~low & (y == u)].mean()) for u in np.unique(y)}
    c = {"low_minus_rest_lower_bound": d["lo"] > 0, "every_year": all(x > 0 for x in by.values()),
         "low_positive_against_market": float(v[low].mean()) > 0, "low_positive_without_best_1pct": _trim(v[low]) > 0}

    def ci(x, k):
        q = N.cluster_ci(x[k], m[k], boot=boot)
        return {a: q[a] for a in ("mean", "lo", "hi", "n", "n_clusters")}
    return {"verdict": "PASSED" if all(c.values()) else "NOT_PASSED", "checks": c, "low_minus_rest": d, "by_year": by,
            "low_minus_market": ci(v, low), "rest_minus_market": ci(v, ~low), "low_net": ci(r["net"], low), "rest_net": ci(r["net"], ~low),
            "without_best_1pct": {"low": _trim(v[low]), "rest": _trim(v[~low])}, "median": {"low": float(np.median(v[low])), "rest": float(np.median(v[~low]))}}


# ------------------------------------------------------------------ study
def _coin(a):
    import experiment_p6_newdata as E
    sym, w, last = a
    lo, hi, end = (ms(d) for d in WINDOWS[w])
    b = E.own_bars(sym)
    if not len(b["t"]):
        return None
    gone = int(b["t"][-1]) < min(last - DEAD, end)
    k = b["t"] < end
    if not k.any():
        return None
    b = {x: v[k] for x, v in b.items()}
    seg = P.split(b)
    return b["t"], b["o"], np.concatenate([trailing(g["q"]) for g in seg]), trades(sym, b, lo, hi, gone)


def study(w: str) -> dict:
    import experiment_p6_newdata as E
    import p6_depth as D
    import p6_null as U
    names = E.own_pairs()
    with Pool(8) as p:
        last = max(p.map(E._last, names, 16))
        z = [q for q in p.map(_coin, [(s, w, last) for s in names], 4) if q]
    r = U.join([q[3] for q in z])
    m = D.Market({i: q[:2] for i, q in enumerate(z)})
    r["rank"] = Board({i: (q[0], q[2]) for i, q in enumerate(z)}).rank(r["t"], r["turn"])
    i0, i1 = m.bar(r["t"]), m.bar(r["x"])
    r["held"] = r["net"] - 100 * m.held(i0, i1)
    low, k = r["rank"] < LOW, r["known"]
    fifth = np.minimum((r["rank"] * 5).astype(int), 4)
    out = {"window": WINDOWS[w][:2], "trades": len(low), "low_trades": int(low.sum()), "pairs": len(z), **judge(r),
           "fifths_minus_market": [float(r["held"][fifth == i].mean()) for i in range(5)],
           "turnover_musd": [float(np.median(r["turn"][fifth == i]) / 1e6) for i in range(5)],
           "round_trip_cost_pp": {n: float((r["raw"] - r["net"])[u].mean()) for n, u in (("low", low), ("rest", ~low))},
           "hold_days": {n: float(np.median((r["x"] - r["t"])[u]) / 86_400_000) for n, u in (("low", low), ("rest", ~low))},
           "full_cycles_pct": {n: float(r["full"][u & k].mean()) for n, u in (("low", low), ("rest", ~low))},
           "rise_30pct_ahead_pct": {n: float(r["big"][u & k].mean()) for n, u in (("low", low), ("rest", ~low))}}
    if w == "before":
        months, g = P.months(r["t"]), []
        for u in np.unique(months[r["t"] >= ms("2021-01-01")]):
            q = months == u
            g.append(r["held"][q & low].mean() - r["held"][q & ~low].mean())
        se = float(np.std(g, ddof=1)) / 24 ** .5
        out["power"] = {"monthly_sd_2021_23": float(np.std(g, ddof=1)), "detectable_80pct_24_months": 2.8 * se}
    return out


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import p6_null as U
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a[:1] not in (["before"], ["look"]):
        print(__doc__)
        return 0
    f = E.RES / f"LOW_TURNOVER_{a[0].upper()}.json"
    if a[0] == "look":
        PV.require_clean()
        if f.exists() and "--recheck" not in a:
            sys.exit("the look was already taken")
    r = json.loads(json.dumps(study(a[0])))
    if "--recheck" in a:
        bad = U.differences(r, json.loads(f.read_text(encoding="utf-8")))
        print(f"DIFFERENT FROM THE FIRST RUN: {bad}" if bad else f"reproduced, {len(r)} fields")
        return 0
    f.write_text(json.dumps({"spec": "low-turnover-coins-1222-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
