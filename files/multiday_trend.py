"""Multi-day uptrend signals: bars, hindsight labels, causal rules, simulator (multiday-trend-signals-1216-spec.md).

Research only: nothing in the bot imports this module. Every rule reads closes up to the decision bar; the fill is the
next 4h bar's open. The trend labels use hindsight and serve for scoring only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BAR_MS = 4 * 3600 * 1000
DAY_MS = 86_400_000
BPD = 6
QUARTER_MS = 900_000
MIN_QUARTERS = 12

SIG_DAYS, SIG_MIN, SIG_LO, SIG_HI = 60, 30, 0.01, 0.12
REV_SIG, GAIN_MIN, GAIN_SIG, MIN_DAYS = 2.5, 0.08, 4.0, 4
DELAY_DAYS = (7, 60)
ENTRY_NAMES = ("DON5", "DON10", "DON20", "MA7_25", "MA3_10", "TURN2", "TURN3", "GRIND4", "GRIND6")
FILTER_NAMES = ("F0", "F1", "F2")
EXIT_NAMES = ("TR2", "TR3", "MA10", "DL5")


@dataclass
class Panel:
    ts: np.ndarray      # bar open, ms
    O: np.ndarray       # [T, S]
    C: np.ndarray       # [T, S], NaN = missing bar
    syms: list


@dataclass
class Sim:
    hold: np.ndarray    # [V, T, S]: in position over close t -> close t+1
    trades: dict


# ------------------------------------------------------------------ bars
def to_4h(t, o, c):
    """15m bars -> 4h bars (UTC); a bar needs MIN_QUARTERS of its 16 quarters."""
    t = np.asarray(t, dtype=np.int64)
    if not len(t):
        return t, np.zeros(0), np.zeros(0)
    k = t // BAR_MS
    a = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    b = np.r_[a[1:], len(t)]
    ok = (b - a) >= MIN_QUARTERS
    return k[a][ok] * BAR_MS, np.asarray(o, float)[a][ok], np.asarray(c, float)[b - 1][ok]


def build(series: dict, t_from: int, t_to: int) -> Panel:
    ts = np.arange(t_from, t_to, BAR_MS, dtype=np.int64)
    syms = sorted(series)
    O, C = (np.full((len(ts), len(syms)), np.nan) for _ in range(2))
    for j, s in enumerate(syms):
        t, o, c = series[s]
        r = (np.asarray(t, dtype=np.int64) - t_from) // BAR_MS
        m = (r >= 0) & (r < len(ts))
        O[r[m], j], C[r[m], j] = np.asarray(o, float)[m], np.asarray(c, float)[m]
    return Panel(ts, O, C, syms)


def ffill(C: np.ndarray) -> np.ndarray:
    ok = np.isfinite(C)
    idx = np.where(ok, np.arange(len(C))[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(C, idx, axis=0)


def last_of_day(ts) -> np.ndarray:
    return (np.asarray(ts) % DAY_MS) == DAY_MS - BAR_MS


def _roll(x: np.ndarray, w: int, fn) -> np.ndarray:
    """fn over the last w values, row t included; NaN while the window is incomplete."""
    out = np.full(x.shape, np.nan)
    if len(x) >= w:
        for j in range(x.shape[1]):
            out[w - 1:, j] = fn(sliding_window_view(x[:, j], w), axis=1)
    return out


def _mean(x: np.ndarray, w: int) -> np.ndarray:
    ok = np.isfinite(x)
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.where(ok, x, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(ok, axis=0)])
    out = np.full(x.shape, np.nan)
    if len(x) >= w:
        full = (cn[w:] - cn[:-w]) == w
        out[w - 1:] = np.where(full, (cs[w:] - cs[:-w]) / w, np.nan)
    return out


def _shift(x: np.ndarray, k: int, fill):
    out = np.full(x.shape, fill, dtype=x.dtype)
    if k < len(x):
        out[k:] = x[:-k]
    return out


def sigma_daily(p: Panel) -> np.ndarray:
    """Std of daily log returns over the last 60 completed days (>= 30), clipped; a day counts from its last 4h bar."""
    F = ffill(p.C)
    rows = np.flatnonzero(last_of_day(p.ts))
    out = np.full(p.C.shape, np.nan)
    if len(rows) < 2:
        return out
    d = np.diff(np.log(F[rows]), axis=0)
    sd = np.full(d.shape, np.nan)
    for i in range(SIG_MIN - 1, len(d)):
        w = d[max(0, i - SIG_DAYS + 1):i + 1]
        n = np.isfinite(w).sum(axis=0)
        m = n >= SIG_MIN
        if m.any():
            sd[i, m] = np.nanstd(w[:, m], axis=0, ddof=1)
    k = np.searchsorted(rows, np.arange(len(p.ts)), side="right") - 2      # returns completed by bar t
    m = k >= 0
    out[m] = np.clip(sd[k[m]], SIG_LO, SIG_HI)
    return out


# ------------------------------------------------------------------ hindsight labels (scoring only)
def label_trends(c, sig) -> list:
    """Finished up-legs: trough -> highest close before a fall of 2.5 sigma from it; gain >= max(8%, 4 sigma), >= 4 days."""
    c, sig = np.asarray(c, float), np.asarray(sig, float)
    lg = np.log(c)
    out, tr, pk = [], None, None
    for t in range(len(c)):
        x = lg[t]
        if not math.isfinite(x):
            continue
        if tr is None or not math.isfinite(sig[tr]):
            tr = pk = t
            continue
        if x > lg[pk]:
            pk = t
        elif pk > tr and lg[pk] - x >= REV_SIG * sig[tr]:      # before the new-low check: one bar can do both
            g = lg[pk] - lg[tr]
            if g >= max(math.log1p(GAIN_MIN), GAIN_SIG * sig[tr]) - 1e-9 and pk - tr >= MIN_DAYS * BPD:
                w = lg[tr:pk + 1] - lg[tr]
                out.append({"t0": tr, "t1": pk, "third": tr + int(np.flatnonzero(w >= g / 3 - 1e-12)[0]), "g": g})
            tr = pk = t
        elif x <= lg[tr]:
            tr = pk = t
    return out


# ------------------------------------------------------------------ causal rules
def _edge(cond: np.ndarray, step: int) -> np.ndarray:
    return cond & ~_shift(cond, step, False)


def _regression(F: np.ndarray, w: int):
    """Fitted rise over the window and R^2 of log price on time, window of w bars ending at t."""
    y = np.log(F)
    y = y - np.nanmean(y, axis=0)
    n = float(w)
    sx, sxx = n * (n - 1) / 2, (n - 1) * n * (2 * n - 1) / 6
    i = np.arange(len(y))[:, None]
    sy, syy, siy = _mean(y, w) * n, _mean(y * y, w) * n, _mean(i * y, w) * n
    sxy = siy - (i - w + 1) * sy
    cxy, cxx, cyy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return cxy / cxx * (n - 1), np.where(cyy > 1e-10, cxy * cxy / (cxx * cyy), 0.0)


def entries(p: Panel, sig: np.ndarray, step: int) -> dict:
    """Entry signals at the close of every bar. step = bars between two decisions (1 or 6): the rising edge looks one
    decision back."""
    F, ok = ffill(p.C), np.isfinite(p.C) & np.isfinite(sig)
    lf = np.log(F)
    out = {}
    with np.errstate(invalid="ignore"):
        for n in (5, 10, 20):
            out["DON%d" % n] = ok & (F > _shift(_roll(F, n * BPD, np.max), 1, np.nan))
        for a, b in ((7, 25), (3, 10)):
            fast = _mean(F, a * BPD)
            out["MA%d_%d" % (a, b)] = ok & _edge((fast > _mean(F, b * BPD)) & (F > fast), step)
        low = _roll(lf, 20 * BPD, np.min)
        for m in (2, 3):
            out["TURN%d" % m] = ok & _edge(lf - low >= m * sig - 1e-9, step)
        for n in (4, 6):
            rise, r2 = _regression(F, n * BPD)
            out["GRIND%d" % n] = ok & _edge((r2 >= 0.7) & (rise >= 0.5 * sig * math.sqrt(n)), step)
    return out


def filters(p: Panel) -> dict:
    F, ok = ffill(p.C), np.isfinite(p.C)
    sma = _mean(F, 25 * BPD)
    have = ok & np.isfinite(sma)
    n = have.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        breadth = np.where(n >= 10, (have & (F > sma)).sum(axis=1) / np.maximum(n, 1), np.nan)
        r7 = np.where(ok, F / _shift(F, 7 * BPD, np.nan) - 1, np.nan)
        med = np.full(len(F), np.nan)
        m = np.isfinite(r7).sum(axis=1) >= 10
        med[m] = np.nanmedian(r7[m], axis=1)
        return {"F0": np.ones(p.C.shape, dtype=bool),
                "F1": np.broadcast_to((breadth >= 0.5)[:, None], p.C.shape).copy(),
                "F2": r7 > med[:, None]}


def exit_flags(p: Panel) -> dict:
    F, ok = ffill(p.C), np.isfinite(p.C)
    with np.errstate(invalid="ignore"):
        return {"MA10": ok & (F < _mean(F, 10 * BPD)), "DL5": ok & (F < _shift(_roll(F, 5 * BPD, np.min), 1, np.nan))}


# ------------------------------------------------------------------ simulator
def simulate(p: Panel, sig, E, eidx, exits, flags, daily: bool, cost: float) -> Sim:
    """One position per coin and variant. Variant v enters on E[eidx[v]] and leaves by exits[v]; every exit carries a
    trailing stop from the highest close since entry (2 sigma for TR2, else 3), sigma fixed at the entry."""
    T, S = p.C.shape
    eidx = np.asarray(eidx)
    V = len(eidx)
    mult = np.array([2.0 if x == "TR2" else 3.0 for x in exits])[:, None]
    by_flag = {k: np.array([i for i, x in enumerate(exits) if x == k], dtype=int) for k in flags}
    decide = last_of_day(p.ts) if daily else np.ones(T, dtype=bool)
    inpos, pin, pout = (np.zeros((V, S), dtype=bool) for _ in range(3))
    e_bar, x_bar = np.full((V, S), -1), np.full((V, S), -1)
    px, peak, stopf = np.full((V, S), np.nan), np.full((V, S), np.nan), np.full((V, S), np.nan)
    hold = np.zeros((V, T, S), dtype=bool)
    rec = []

    def record(mask, out_px, x, cens):
        v, s = np.nonzero(mask)
        rec.append((v, s, e_bar[v, s].copy(), x[v, s].copy(), px[v, s].copy(), out_px[s].copy(), np.full(len(v), cens)))

    for t in range(T):
        c, o = p.C[t], p.O[t]
        ok = np.isfinite(c) & np.isfinite(o)
        if ok.any():
            f = pout & ok
            if f.any():
                record(f, o, x_bar, False)
                inpos &= ~f
                pout &= ~f
            g = pin & ok
            if g.any():
                px = np.where(g, o, px)
                inpos |= g
                pin &= ~g
            act = inpos & ok
            peak = np.where(act & (c > peak), c, peak)
            if decide[t]:
                with np.errstate(invalid="ignore"):
                    x = act & (c < peak * stopf)
                for k, rows in by_flag.items():
                    if len(rows):
                        x[rows] |= act[rows] & flags[k][t]
                x &= ~pout
                x_bar = np.where(x, t, x_bar)
                pout |= x
                n = E[:, t][eidx] & ok & ~inpos & ~pin & np.isfinite(sig[t])
                if n.any():
                    pin |= n
                    e_bar = np.where(n, t, e_bar)
                    peak = np.where(n, c, peak)
                    stopf = np.where(n, np.exp(-mult * sig[t]), stopf)
        hold[:, t] = (inpos | pin) & ~pout
    F = ffill(p.C)
    lastbar = np.array([np.flatnonzero(np.isfinite(p.C[:, s]))[-1] if np.isfinite(p.C[:, s]).any() else -1 for s in range(S)])
    if inpos.any():
        record(inpos, F[-1], np.broadcast_to(lastbar, (V, S)), True)
    keys = ("v", "s", "e", "x", "px_in", "px_out", "censored")
    tr = {k: np.concatenate([r[i] for r in rec]) if rec else np.zeros(0, dtype=int) for i, k in enumerate(keys)}
    tr["net"] = tr["px_out"] / np.where(tr["px_in"] > 0, tr["px_in"], np.nan) * (1 - cost) - 1 if rec else np.zeros(0)
    order = np.lexsort((tr["e"], tr["s"], tr["v"]))
    return Sim(hold, {k: v[order] for k, v in tr.items()})


# ------------------------------------------------------------------ scoring
def log_steps(p: Panel) -> np.ndarray:
    """Log return of close t -> close t+1 on forward-filled closes, 0 where undefined. [T-1, S]"""
    d = np.diff(np.log(ffill(p.C)), axis=0)
    return np.where(np.isfinite(d), d, 0.0)


def trend_metrics(hold, p: Panel, trends: list) -> dict:
    """trends: label_trends rows with the column index under "s"."""
    V = hold.shape[0]
    d = log_steps(p)
    valid = np.isfinite(p.C[:-1])
    early, got, total = np.zeros(V), np.zeros(V), 0.0
    for x in trends:
        s = x["s"]
        early += hold[:, x["third"], s]
        got += hold[:, x["t0"]:x["t1"], s] @ d[x["t0"]:x["t1"], s]
        total += x["g"]
    n = max(len(trends), 1)
    expo = np.array([(hold[v, :-1] & valid).sum() for v in range(V)]) / max(int(valid.sum()), 1)
    return {"early": early / n, "captured": got / total if total else got, "exposure": expo}


def delayed(entry_bars, T: int, S: int, seed: int) -> np.ndarray:
    """The delay control: every entry (bar, coin) moved 7-60 days LATER, whole days. Never earlier: that would use the future."""
    rng = np.random.default_rng(seed)
    a = np.asarray(entry_bars, dtype=int).reshape(-1, 2)
    E = np.zeros((T, S), dtype=bool)
    t = a[:, 0] + rng.integers(DELAY_DAYS[0], DELAY_DAYS[1] + 1, len(a)) * BPD
    m = t < T
    E[t[m], a[m, 1]] = True
    return E


def month_of(ts_ms) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000, timezone.utc).strftime("%Y-%m")
