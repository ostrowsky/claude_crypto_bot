"""4h bars, features, exit and hindsight labels of the trend signals. No network, no order.

A copy of the research rule (trader/p6_core.py, p6_depth.exit_b, trend_picker.features / market / floors): the two applications do
not import each other. Any change here must be made there first and judged there. Spec: docs/specs/features/trend-signals-1227-spec.md.
Decisions read closed bars only.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win

BAR_MS = 4 * 3600 * 1000
BPD = 6
KEEP = (1 - 0.0015) / (1 + 0.0015)          # both sides of a trade
SD_LO, SD_HI, SD_DAYS = 0.01, 0.12, 60
REV, MIN_BARS, GAIN, GAIN_SD = 2.5, 24, math.log(1.08), 4.0
MAX_GAP, PER_DAY, FLOOR_DAYS = 12, 1.5, 90
OWN = ("pos", "age", "dd20", "dd60", "r1", "r3", "r7", "r14", "r30", "sd", "atr", "v1", "v3", "d7", "d25", "d99", "squeeze", "up")
MARKET = ("breadth", "med1", "med7", "rel1", "rel7", "btc1", "btc7", "btc30")


def sigma(t, c) -> np.ndarray:
    sd = np.full(len(c), np.nan)
    end = np.flatnonzero((np.asarray(t) // BAR_MS) % BPD == BPD - 1)
    if len(end) > SD_DAYS:
        s = win(np.diff(np.log(c[end])), SD_DAYS).std(axis=1, ddof=1)
        for k, i in enumerate(end[SD_DAYS:]):
            sd[i:i + BPD] = min(max(s[k], SD_LO), SD_HI)
    return sd


def wilder(h, l, c) -> np.ndarray:
    tr = h - l
    tr[1:] = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])
    a = np.empty(len(c))
    x = a[0] = tr[0]
    for i in range(1, len(c)):
        x += (tr[i] - x) / 14
        a[i] = x
    return a


def swing(c, sd) -> dict:
    """Causal swing after every close: index of the running low and of the highest close since; and the resets."""
    lg = np.log(c).tolist()
    s = np.asarray(sd, float).tolist()
    n = len(lg)
    low, high, resets = np.full(n, -1), np.full(n, -1), []
    tr = pk = -1
    for j in range(n):
        x = lg[j]
        if tr < 0 or s[tr] != s[tr]:
            tr = pk = j
        elif x > lg[pk]:
            pk = j
        elif pk > tr and lg[pk] - x >= REV * s[tr]:
            resets.append((tr, pk))
            tr = pk = j
        elif x <= lg[tr]:
            tr = pk = j
        if s[tr] == s[tr]:
            low[j], high[j] = tr, pk
    return {"low": low, "high": high, "resets": resets}


def prepare(b: dict) -> dict:
    s = dict(b)
    s["sd"] = sigma(b["t"], b["c"])
    s["atr"] = wilder(b["h"], b["l"], b["c"])
    s.update(swing(b["c"], s["sd"]))
    return s


def mend(b: dict) -> list:
    """Contiguous series; gaps of up to MAX_GAP bars become flat bars, longer ones cut."""
    out = []
    cuts = np.flatnonzero(np.diff(b["t"]) > (MAX_GAP + 1) * BAR_MS) + 1
    for k in np.split(np.arange(len(b["t"])), cuts):
        if not len(k):
            continue
        g = {x: v[k] for x, v in b.items()}
        t = np.arange(g["t"][0], g["t"][-1] + BAR_MS, BAR_MS, dtype=np.int64)
        i = np.searchsorted(g["t"], t, side="right") - 1
        miss = g["t"][i] != t
        out.append({"t": t, "q": np.where(miss, 0., g["q"][i]), **{x: np.where(miss, g["c"][i], g[x][i]) for x in "ohlc"}})
    return out


def _roll(x, n, fn) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(win(x, n), axis=1)
    return out


def features(s: dict) -> np.ndarray:
    c, lg, sd, n = s["c"], np.log(s["c"]), s["sd"], len(s["c"])
    low, i = np.asarray(s["low"]), np.arange(n)
    ok = low >= 0
    d = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        d["pos"] = np.where(ok, lg - lg[np.maximum(low, 0)], np.nan) / sd
        d["age"] = np.where(ok, np.log1p(i - low), np.nan)
        for k in (20, 60):
            d[f"dd{k}"] = (_roll(lg, k * BPD, np.max) - lg) / sd
        for k in (1, 3, 7, 14, 30):
            r = np.full(n, np.nan)
            r[k * BPD:] = lg[k * BPD:] - lg[:-k * BPD]
            d[f"r{k}"] = r / sd
        d["sd"], d["atr"] = sd, s["atr"] / c / sd
        v20 = _roll(s["q"], 20 * BPD, np.mean)
        for k in (1, 3):
            d[f"v{k}"] = np.log((_roll(s["q"], k * BPD, np.mean) + 1e-9) / (v20 + 1e-9))
        for k in (7, 25, 99):
            d[f"d{k}"] = np.log(c / _roll(c, k * BPD, np.mean)) / sd
        d["squeeze"] = (_roll(lg, 5 * BPD, np.max) - _roll(lg, 5 * BPD, np.min)) / (_roll(lg, 20 * BPD, np.max) - _roll(lg, 20 * BPD, np.min) + 1e-9)
        d["up"] = _roll(np.r_[0., (c[1:] > c[:-1]).astype(float)], 12, np.mean)
    x = np.column_stack([d[k] for k in OWN]).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return x


def market(X: np.ndarray, btc: int) -> np.ndarray:
    import warnings
    col = {k: X[:, :, i] for i, k in enumerate(OWN)}
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore")
        have = np.isfinite(col["d25"])
        one = {"breadth": (have & (col["d25"] > 0)).sum(1) / np.maximum(have.sum(1), 1),
               "med1": np.nanmedian(col["r1"], 1), "med7": np.nanmedian(col["r7"], 1),
               "btc1": col["r1"][:, btc], "btc7": col["r7"][:, btc], "btc30": col["r30"][:, btc]}
    wide = {k: np.broadcast_to(v[:, None], X.shape[:2]) for k, v in one.items()}
    wide["rel1"], wide["rel7"] = col["r1"] - wide["med1"], col["r7"] - wide["med7"]
    return np.concatenate([X, np.stack([wide[k] for k in MARKET], 2).astype(np.float32)], 2)


def floors(S: np.ndarray) -> np.ndarray:
    """Per day: the score that 1.5 coin-days a day reached over the previous 90 days."""
    d = len(S) // BPD
    best = np.where(np.isfinite(S), S, -np.inf)[:d * BPD].reshape(d, BPD, -1).max(1)
    k, out = int(PER_DAY * FLOOR_DAYS) - 1, np.full(d, np.nan)
    for i in range(FLOOR_DAYS, d):
        v = np.sort(best[i - FLOOR_DAYS:i].ravel())[::-1]
        if len(v) > k and np.isfinite(v[k]):
            out[i] = v[k]
    return out


def exit_b(s: dict, e: int) -> dict:
    """p6_core.exit_from with the trail widened to 6 ATR after three rising closes and +2 ATR (spec section 1)."""
    c, atr, sd, o, n = s["c"], s["atr"], s["sd"], s["o"], len(s["c"])
    px, a0, k = float(o[e]), float(atr[e - 1]), 4
    pk, fl = px, px - 4 * a0
    arm, be = px * max(1.08, math.exp(4 * float(sd[e - 1]))), px / KEEP
    for j in range(e, n - 1):
        x = float(c[j])
        pk = max(pk, x)
        if k == 4 and j >= e + 2 and c[j] > c[j - 1] > c[j - 2] and x >= px + 2 * a0:
            k = 6
        fl = max(fl, pk - k * float(atr[j]))
        if pk >= arm:
            fl = max(fl, px + .85 * (pk - px))
        why = "trail" if x < fl else None
        if why is None and x > be:
            a = int(s["low"][j])
            if 0 <= a < e and j - a >= MIN_BARS:
                lo, hi = float(c[a]), float(c[s["high"][j]])
                g = math.log(hi / lo)
                if g >= max(GAIN, GAIN_SD * float(sd[a])) and lo <= px <= lo * math.exp(g / 3) and x >= lo + .8 * (hi - lo):
                    why = "zone"
        if why:
            return {"x": j + 1, "why": why, "net": float(o[j + 1]) / px * KEEP - 1}
    return {"x": -1, "why": "end", "net": float("nan"), "last": float(c[-1]) / px * KEEP - 1, "level": fl}


def rises(s: dict) -> list:
    out, lg = [], np.log(s["c"])
    for a, b in s["resets"]:
        g = lg[b] - lg[a]
        if b - a >= MIN_BARS and g >= max(GAIN, GAIN_SD * s["sd"][a]) - 1e-9:
            third = a + int(np.flatnonzero(lg[a:b + 1] - lg[a] >= g / 3 - 1e-12)[0])
            out.append({"t0": a, "t1": b, "third": third, "g": float(g)})
    return out


def labels(s: dict) -> dict:
    look, R = {}, rises(s)
    for k, r in enumerate(R):
        for i in range(r["t0"] + 1, r["third"] + 1):
            look[i] = k
    ok = np.flatnonzero(s["low"] >= 0)
    return {"look": look, "rises": R, "known": s["resets"][-1][1] if s["resets"] else -1,
            "first": int(ok[0]) if len(ok) else len(s["c"])}


def is_early(s: dict, lab: dict, e: int):
    """1.0 / 0.0 = the purchase at the open of bar e lies in the first third of a multi-day rise or not; nan while unknown."""
    if not lab["first"] < e <= lab["known"]:
        return float("nan")
    k = lab["look"].get(e)
    if k is None:
        return 0.0
    r, c, px = lab["rises"][k], s["c"], float(s["o"][e])
    lo, hi = float(c[r["t0"]]), float(c[r["t1"]])
    return float(lo <= px <= lo * (hi / lo) ** (1 / 3))
