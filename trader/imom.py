"""IMOM: intraday momentum on BTCUSDT / ETHUSDT USD-M perps (imom-intraday-momentum-1210-spec.md).

The sign of an early part of the UTC day (or of the 22 h before entry) sets the direction of a perp position held
only on a fixed later segment H of the same day. Price at time X = close of the 15m bar opened at X - 15 min.
The loader drops every bar and funding row with t >= 2026-01-01: the test windows stay closed.
"""
from __future__ import annotations

import sys
from collections import namedtuple
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HOUR_MS = 3_600_000
BAR_MS = 900_000
DAY_MS = 86_400_000
T_TEST = 1_767_225_600_000          # 2026-01-01 00:00 UTC: nothing at or after this is ever read
SYMS = ("BTCUSDT", "ETHUSDT")
TRAIN = ("2023-03-01", "2025-12-31")
THR_WINDOW = 60
OOS_MIN_TRAIN = 250
MM = 0.004                          # maintenance margin for the isolated leverage-1 liquidation check

Cost = namedtuple("Cost", "name fee slip")
TAKER = Cost("taker", 0.0005, 0.000001)          # 0.05% + 0.01 bp (B1)
MAKER = Cost("maker", 0.0002, 0.0)
STRESS = Cost("taker_slip2bp", 0.0005, 0.0002)

Cand = namedtuple("Cand", "name s h thr")


def candidates() -> list:
    return [Cand("O30_LAST1", (0, 0.5), (23, 24), False), Cand("HALF_LAST1", (0, 12), (23, 24), False),
            Cand("L22_LAST1", (1, 23), (23, 24), False), Cand("O30_PM", (0, 0.5), (12, 24), False),
            Cand("HALF_PM", (0, 12), (12, 24), False), Cand("L22_PM", (-10, 12), (12, 24), False),
            Cand("L22_LAST1_T", (1, 23), (23, 24), True), Cand("O30_PM_T", (0, 0.5), (12, 24), True)]


class Bars:
    def __init__(self, t, o, h, l, c):
        self.t = np.asarray(t, dtype=np.int64)
        self.o, self.h, self.l, self.c = (np.asarray(x, dtype=float) for x in (o, h, l, c))
        self.idx = {int(x): i for i, x in enumerate(self.t)}

    def hi_lo(self, t_from: int, t_to: int):
        i0 = np.searchsorted(self.t, t_from)
        i1 = np.searchsorted(self.t, t_to)
        if i1 <= i0:
            return None, None
        return float(self.h[i0:i1].max()), float(self.l[i0:i1].min())


def bars_from(z) -> Bars:
    t = np.asarray(z["t"], dtype=np.int64)
    m = t < T_TEST
    return Bars(t[m], np.asarray(z["o"])[m], np.asarray(z["h"])[m], np.asarray(z["l"])[m], np.asarray(z["c"])[m])


def funding_from(z) -> dict:
    t = np.asarray(z["t"], dtype=np.int64)
    m = t < T_TEST
    return {"t": t[m], "rate": np.asarray(z["rate"], dtype=float)[m], "mark": np.asarray(z["mark"], dtype=float)[m]}


def load(sym: str):
    import trader_config as TC
    with np.load(TC.RUNTIME / "perp_history" / f"{sym}_15m.npz") as z:
        b = bars_from(z)
    with np.load(TC.RUNTIME / "funding" / f"{sym}_funding.npz") as z:
        f = funding_from(z)
    return b, f


def price_at(b: Bars, ts: int):
    i = b.idx.get(int(ts) - BAR_MS)
    return None if i is None else float(b.c[i])


def _ts(day_ms: int, hour) -> int:
    return int(day_ms + round(hour * HOUR_MS))


def signal(b: Bars, day_ms: int, s):
    p0, p1 = price_at(b, _ts(day_ms, s[0])), price_at(b, _ts(day_ms, s[1]))
    if p0 is None or p1 is None or p0 <= 0:
        return None
    return p1 / p0 - 1


def direction(s) -> int:
    if s is None or s == 0:
        return 0
    return 1 if s > 0 else -1


def thresholds(svals, window: int = THR_WINDOW) -> list:
    """Per day: median |s| over the previous `window` days with a defined s; None with less history."""
    out, hist = [], []
    for s in svals:
        out.append(float(np.median(np.abs(hist[-window:]))) if len(hist) >= window else None)
        if s is not None:
            hist.append(float(s))
    return out


def funding_pnl(d: int, f: dict, t_in: int, t_out: int, p_in: float) -> float:
    m = (f["t"] > t_in) & (f["t"] < t_out)
    if not m.any():
        return 0.0
    scale = np.where(np.isfinite(f["mark"][m]), f["mark"][m] / p_in, 1.0)   # mark NaN before 2023-10-30: entry notional
    return float(-d * (f["rate"][m] * scale).sum())


def liquidated(d: int, p_in: float, hi, lo, mm: float = MM) -> bool:
    if d > 0:
        return lo is not None and lo <= p_in * mm
    return hi is not None and hi >= p_in * (2 - mm)


def _outcome(d, b, f, t_in, t_out, p_in, p_out, cost):
    hi, lo = b.hi_lo(t_in, t_out)
    gross = d * (p_out / p_in - 1)
    if liquidated(d, p_in, hi, lo):
        return gross, -1.0 - (cost.fee + cost.slip), True
    return gross, gross - 2 * (cost.fee + cost.slip) + funding_pnl(d, f, t_in, t_out, p_in), False


def leg_trade(b: Bars, f: dict, day_ms: int, cand: Cand, thr, cost: Cost):
    s = signal(b, day_ms, cand.s)
    d = direction(s)
    if cand.thr and (thr is None or s is None or abs(s) <= thr):
        d = 0
    t_in, t_out = _ts(day_ms, cand.h[0]), _ts(day_ms, cand.h[1])
    p_in, p_out = price_at(b, t_in), price_at(b, t_out)
    if d == 0 or p_in is None or p_out is None:
        return None
    gross, net, liq = _outcome(d, b, f, t_in, t_out, p_in, p_out, cost)
    return {"dir": d, "s": s, "gross": gross, "net": net, "liq": liq}


def leg_series(b: Bars, f: dict, cand: Cand, days, cost: Cost, warm_days=()) -> dict:
    """Arrays over `days` (UTC midnights, ms). `warm_days` precede `days` and feed only the threshold."""
    all_days = list(warm_days) + list(days)
    svals = [signal(b, d, cand.s) for d in all_days]
    thr = thresholds(svals) if cand.thr else [None] * len(all_days)
    off = len(warm_days)
    n = len(days)
    out = {k: np.zeros(n) for k in ("dir", "gross", "net", "net_long", "net_short", "long_gross", "s", "r_h")}
    out["traded"] = np.zeros(n, dtype=bool)
    out["s"][:] = np.nan
    out["r_h"][:] = np.nan
    out["liq"] = 0
    for j, day in enumerate(days):
        s = svals[off + j]
        t_in, t_out = _ts(day, cand.h[0]), _ts(day, cand.h[1])
        p_in, p_out = price_at(b, t_in), price_at(b, t_out)
        if s is not None and p_in is not None and p_out is not None:
            out["s"][j] = s
            out["r_h"][j] = p_out / p_in - 1
        tr = leg_trade(b, f, day, cand, thr[off + j], cost)
        if tr is None:
            continue
        out["traded"][j] = True
        out["dir"][j] = tr["dir"]
        out["gross"][j] = tr["gross"]
        out["net"][j] = tr["net"]
        out["liq"] += int(tr["liq"])
        out["long_gross"][j], out["net_long"][j], _ = _outcome(1, b, f, t_in, t_out, p_in, p_out, cost)
        _, out["net_short"][j], _ = _outcome(-1, b, f, t_in, t_out, p_in, p_out, cost)
    return out


def portfolio(legs) -> np.ndarray:
    return np.mean(np.vstack(legs), axis=0)


def random_sign_daily(legs, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for leg in legs:
        flip = rng.random(len(leg["traded"])) < 0.5
        parts.append(np.where(leg["traded"], np.where(flip, leg["net_short"], leg["net_long"]), 0.0))
    return portfolio(parts)


def random_sign_means(legs, seeds: int = 500) -> np.ndarray:
    return np.array([random_sign_daily(legs, s).mean() for s in range(seeds)])


def oos_predictions(x, y, min_train: int = OOS_MIN_TRAIN) -> np.ndarray:
    """Expanding OLS y = a + b x, fitted on days < i only."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    p = np.full(len(x), np.nan)
    for i in range(min_train, len(x)):
        xs, ys = x[:i], y[:i]
        m = np.isfinite(xs) & np.isfinite(ys)
        if m.sum() < 2 or not np.isfinite(x[i]):
            continue
        bx, by = xs[m], ys[m]
        v = bx.var()
        b1 = ((bx - bx.mean()) * (by - by.mean())).mean() / v if v > 0 else 0.0
        p[i] = by.mean() + b1 * (x[i] - bx.mean())
    return p


def oos_r2(x, y, min_train: int = OOS_MIN_TRAIN) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    p = oos_predictions(x, y, min_train)
    bench = np.full(len(y), np.nan)
    for i in range(min_train, len(y)):
        ys = y[:i]
        ys = ys[np.isfinite(ys)]
        if len(ys):
            bench[i] = ys.mean()
    m = np.isfinite(p) & np.isfinite(y) & np.isfinite(bench)
    den = ((y[m] - bench[m]) ** 2).sum()
    return float(1 - ((y[m] - p[m]) ** 2).sum() / den) if den > 0 else float("nan")


def verdict(st: dict) -> dict:
    fails = []
    if not (st["lo_adj"] is not None and st["lo_adj"] > 0):
        fails.append("ci_lower_adj_not_above_0")
    if not st["R"] > st["rand_p95"]:
        fails.append("not_above_random_sign_p95")
    if not st["pbo"] < 0.5:
        fails.append("pbo_not_below_0.5")
    if not st["years_pos"] >= 2:
        fails.append("fewer_than_2_of_3_years_positive")
    return {"verdict": "STOP" if fails else "PASS", "fails": fails}
