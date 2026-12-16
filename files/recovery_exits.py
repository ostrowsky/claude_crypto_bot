"""Quiet-recovery detector and its exits (recovery-exits-1217-spec.md). Research only: nothing in the bot imports it.

Decisions read closes up to the decision bar; the fill is the next 4h bar's open. P is a dict of [T, S] arrays
(o, c, h, l, sd, atr) with NaN where a bar is missing, plus the clock t.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win

BAR_MS = 4 * 3600 * 1000
BPD = 6
COST = 0.0015
MAX_BARS = 60 * BPD
SD_MAX = 0.03
RULES = {"PATIENT": ("atr", 4.0), "A3": ("atr", 3.0), "A6": ("atr", 6.0), "A8": ("atr", 8.0),
         "S2": ("sig", 2.0), "S3": ("sig", 3.0), "S4": ("sig", 4.0), "S5": ("sig", 5.0),
         "T5": ("time", 5), "T10": ("time", 10), "T20": ("time", 20), "DL5": ("low", 5), "CLX": ("sig", 3.0)}


def indicators(t, c, h, l):
    """Daily sigma (60 daily returns) and Wilder ATR-14 of one continuous segment."""
    n = len(c)
    sd, atr = np.full(n, np.nan), np.full(n, np.nan)
    if n < 366:                                              # the detector's own minimum segment
        if n >= 1:
            atr[:] = _wilder(c, h, l)
        return sd, atr
    end = np.flatnonzero((np.asarray(t) // BAR_MS) % BPD == BPD - 1)
    end = end[end >= BPD - 1]
    if len(end) >= 61:
        s = win(np.diff(np.log(c[end])), 60).std(axis=1, ddof=1)
        sd[end[60]:] = np.clip(np.repeat(s, BPD)[:n - end[60]], 0.01, 0.12)
    atr[:] = _wilder(c, h, l)
    return sd, atr


def _wilder(c, h, l):
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h, prev) - np.minimum(l, prev)
    a = np.empty(len(c))
    a[0] = tr[0]
    for i in range(1, len(c)):
        a[i] = a[i - 1] + (tr[i] - a[i - 1]) / 14
    return a


def _lag(x, k):
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    return out


def _prior(x, w, fn):
    """fn over the w values before row t."""
    out = np.full_like(x, np.nan)
    if len(x) > w:
        out[w:] = fn(win(x[:-1], w, axis=0), axis=-1)
    return out


def up_bar(P):
    with np.errstate(invalid="ignore"):
        return (P["l"] > _lag(P["l"], 1)) & (P["c"] > _lag(P["c"], 1))


def signals(P):
    c, sd = P["c"], P["sd"]
    with np.errstate(invalid="ignore"):
        bottom = np.full_like(c, np.nan)
        bottom[11:] = win(c, 12, axis=0).min(axis=-1)
        drop = np.log(_lag(_prior(c, 42, np.max), 11) / bottom)
        bounce = np.log(c / bottom)
        early = ((sd <= SD_MAX) & (drop >= 3 * sd) & (bounce >= .25 * sd) & (bounce <= 1.5 * sd)
                 & (c > _prior(c, 3, np.max)) & (P["l"] > _lag(P["l"], 1)))
    early[1:] = early[1:] & ~early[:-1]
    out = np.zeros_like(early)
    out[1:] = early[:-1] & up_bar(P)[1:] & np.isfinite(sd[1:])
    return out


def thin(flags, gap=BPD):
    out, last = [], {}
    for i, s in np.argwhere(flags):
        if i - last.get(s, -gap) >= gap:
            out.append((int(i), int(s)))
            last[s] = i
    return out


def run_exits(P, bars, coins):
    """Every rule on the same entries. bars = fill bars (entry at the open). -> {rule: (exit fill bar or -1, net)}"""
    O, C, A = P["o"], P["c"], P["atr"]
    T, N = len(C), len(bars)
    low5 = _prior(C, 5 * BPD, np.min)
    px, sd = O[bars, coins], P["sd"][bars - 1, coins]
    atr0 = A[bars - 1, coins]
    stop3 = px * np.exp(-3 * sd)
    floor = {}
    for k, (kind, m) in RULES.items():
        floor[k] = px - m * atr0 if kind == "atr" else px * np.exp(-m * sd) if kind == "sig" else stop3.copy()
    xb = {k: np.full(N, -2) for k in RULES}
    out = {k: np.full(N, np.nan) for k in RULES}
    peak, last = px.copy(), px.copy()
    arm = px * np.maximum(1.08, np.exp(4 * sd))
    alive = np.ones(N, bool)
    for j in range(MAX_BARS + 1):
        i = np.minimum(bars + j, T - 1)
        c, o = C[i, coins], O[i, coins]
        here = alive & (bars + j < T) & np.isfinite(c) & np.isfinite(o)
        for k in RULES:                                      # fills decided at the previous close, then segment ends
            f = (xb[k] == -3)
            g = f & here
            out[k][g], xb[k][g] = o[g], (bars + j)[g]
            g = alive & ~here & (xb[k] < -1)
            out[k][g], xb[k][g] = last[g], -1
        alive = here
        if j == MAX_BARS or not alive.any():
            break
        last = np.where(alive, c, last)
        peak = np.where(alive & (c > peak), c, peak)
        atr, day = A[i, coins], C[np.maximum(i - BPD, 0), coins]
        for k, (kind, m) in RULES.items():
            w = alive & (xb[k] == -2)
            if not w.any():
                continue
            fl = floor[k]
            with np.errstate(invalid="ignore", divide="ignore"):
                if kind == "atr":
                    tr = peak - m * atr
                    if k == "PATIENT":
                        tr = np.where(peak >= arm, np.maximum(tr, px + .85 * (peak - px)), tr)
                    fl = floor[k] = np.fmax(fl, tr)
                elif kind == "sig":
                    fl = floor[k] = np.fmax(fl, peak * np.exp(-m * sd))
                x = c < fl
                if kind == "time":
                    x |= j + 1 >= m * BPD
                elif kind == "low":
                    x |= c < low5[i, coins]
                if k == "CLX":
                    x |= (np.log(c / px) >= 4 * sd) & (np.log(c / day) >= 2 * sd)
            x |= j + 1 >= MAX_BARS
            xb[k][w & x] = -3
    k_ = (1 - COST) / (1 + COST)
    return {k: (xb[k], out[k] / px * k_ - 1) for k in RULES}


def excess(net, month, cnet, cmonth):
    mean = {m: cnet[cmonth == m].mean() for m in np.unique(cmonth)}
    return net - np.array([mean.get(m, np.nan) for m in month])


def pick(table):
    good = {k: v for k, v in table.items() if k != "PATIENT" and v["net"] > 0 and v["excess"] > 0}
    if not good:
        return None
    best = max(good, key=lambda k: good[k]["excess"])
    return best if good[best]["excess"] > table["PATIENT"]["excess"] else None


def verdict(excess_lo, net_lo):
    return "NOT_SHOWN" if not excess_lo > 0 else "ACCEPT" if net_lo > 0 else "EDGE_ONLY"
