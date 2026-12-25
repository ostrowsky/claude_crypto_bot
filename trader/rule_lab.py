"""One ruler for every price rule that marks the start of a trend, ours and GPT's, and their combinations (rule-revision-1225-spec.md).
Research only: public 4h klines on disk, no order, no key, nothing in the bot imports it. Needs numba.

  python rule_lab.py run BARS.npz OUT_DIR [worlds] [procs]    world 0 is real, the others are shuffled histories
  python rule_lab.py check BARS.npz SEEN.npz                 section 8: the frozen rule on coins that are not in SEEN
  python rule_lab.py judge OUT_DIR                            writes docs/audit/results/RULE_REVISION.json
A trigger or a state is a flag at the close of bar j; the fill is the open of j + 1.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

BAR, BPD, BLOCK, GAP, CAP, KEEP = P.BAR_MS, 6, 360, 12, 2, P.KEEP
EXITS = ("TR2", "TR3", "EXB", "CLX", "DL5", "MA10", "LOCK")
TRIGGERS = ("DON5", "DON10", "DON20", "MA7_25", "MA3_10", "TURN2", "TURN3", "GRIND4", "GRIND6", "P6", "QUIET", "SURGE", "DIP", "VOLUP",
            "XSMOM", "XSREV", "G_B", "G_HI24", "G_RECOV", "G_INDEP", "G_CAPIT", "G_CONT", "G_RANGE", "G_REG")
STATES = ("BREADTH50", "BREADTH_UP", "RS7", "BEATS_BTC", "BTC_MA56", "BTC_UP3", "SD3", "SD4", "LOWTURN", "TAKER52", "VOL_UP", "QUIET24", "SMOOTH",
          "MA99", "NOT_FAR")
WINDOWS = (("2018-03-01", "2022-12-01"), ("2023-01-01", "2026-01-01"), ("2026-01-01", "2027-01-01"))
MIN_N, MIN_CHOICE, SHARE, Z80 = 60, 120, .80, .8416


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


# ------------------------------------------------------------------ bars
def panel(raw: dict) -> dict:
    """{symbol: rows [t, o, h, l, c, quote, trades, taker quote]} -> dense [T, columns]; a column is one unbroken run of a coin."""
    cols, t0 = [], min(int(a[0, 0]) for a in raw.values() if len(a))
    n = (max(int(a[-1, 0]) for a in raw.values() if len(a)) - t0) // BAR + 1
    for s in sorted(raw):
        a = raw[s]
        if not len(a):
            continue
        k = ((a[:, 0].astype(np.int64) - t0) // BAR).astype(int)
        for g in np.split(np.arange(len(k)), np.flatnonzero(np.diff(k) > GAP + 1) + 1):
            if len(g) < 90 * BPD:
                continue
            x = np.full((n, 6), np.nan)
            r = np.arange(k[g[0]], k[g[-1]] + 1)
            i = g[np.searchsorted(k[g], r, side="right") - 1]
            miss = k[i] != r
            x[r] = a[i][:, [1, 2, 3, 4, 5, 7]]
            x[r[miss], 0:3] = x[r[miss], 3:4]
            x[r[miss], 4:] = 0.
            cols.append((s, x))
    names = [s for s, _ in cols]
    return {"t": t0 + BAR * np.arange(n, dtype=np.int64), "coin": np.unique(names, return_inverse=True)[1], "sym": names,
            **{f: np.stack([x[:, j] for _, x in cols], 1) for j, f in enumerate(("o", "h", "l", "c", "q", "tb"))}}


def shuffle(p: dict, world: int) -> dict:
    """Bars permuted inside 60-day calendar blocks, the same order for every coin (as gpt_models.shuffle); world 0 is real."""
    if world == 0:
        return p
    slot = p["t"] // BAR
    blk, key = slot // BLOCK, np.empty(len(slot))
    for u in np.unique(blk):
        k = blk == u
        key[k] = np.random.default_rng((world, int(u))).random(BLOCK)[slot[k] % BLOCK]
    out = {k: p[k] for k in ("t", "coin", "sym")}
    new = {f: np.full(p["c"].shape, np.nan) for f in ("o", "h", "l", "c", "q", "tb")}
    for s in range(p["c"].shape[1]):
        v = np.flatnonzero(np.isfinite(p["c"][:, s]))
        ix = v[np.lexsort((key[v], blk[v]))]
        o, c = p["o"][:, s], p["c"][:, s]
        prev = np.full(len(c), np.nan)
        prev[v] = np.r_[o[v[0]], c[v[:-1]]]
        nc = o[v[0]] * np.cumprod((c / prev)[ix])
        np_ = np.r_[o[v[0]], nc[:-1]]
        new["c"][v, s] = nc
        for f in "ohl":
            new[f][v, s] = np_ * (p[f][:, s] / prev)[ix]
        new["q"][v, s], new["tb"][v, s] = p["q"][ix, s], p["tb"][ix, s]
    return {**out, **new}


# ------------------------------------------------------------------ rolling tools: value at t uses rows t-off-w+1 .. t-off
@njit(cache=True)
def _roll(x, w, off, kind):
    T, S = x.shape
    out = np.full((T, S), np.nan)
    for s in range(S):
        a = 0
        while a < T and not np.isfinite(x[a, s]):
            a += 1
        for t in range(a + w - 1 + off, T):
            i1 = t - off
            v = x[i1 - w + 1, s]
            if not np.isfinite(x[t, s]):
                break
            if kind == 2:
                v = 0.
                for i in range(i1 - w + 1, i1 + 1):
                    v += x[i, s]
                v /= w
            elif kind == 1:
                for i in range(i1 - w + 2, i1 + 1):
                    if x[i, s] > v:
                        v = x[i, s]
            else:
                for i in range(i1 - w + 2, i1 + 1):
                    if x[i, s] < v:
                        v = x[i, s]
            out[t, s] = v
    return out


def rmax(x, w, off=0): return _roll(x, w, off, 1)
def rmin(x, w, off=0): return _roll(x, w, off, 0)
def mean(x, w, off=0): return _roll(x, w, off, 2)


def lag(x, k):
    out = np.full(x.shape, np.nan)
    out[k:] = x[:-k]
    return out


def edge(f):
    return f & ~np.vstack([np.zeros((1, f.shape[1]), bool), f[:-1]])


@njit(cache=True)
def _wilder(h, l, c):
    T, S = c.shape
    out = np.full((T, S), np.nan)
    for s in range(S):
        a = -1
        for t in range(T):
            if not np.isfinite(c[t, s]):
                continue
            if a < 0:
                a = t
                out[t, s] = h[t, s] - l[t, s]
            else:
                tr = max(h[t, s], c[t - 1, s]) - min(l[t, s], c[t - 1, s])
                out[t, s] = out[t - 1, s] + (tr - out[t - 1, s]) / 14
    return out


@njit(cache=True)
def _swing(lg, sd):
    """p6_core.swing for every column; rows of `res` are (column, trough, peak)."""
    T, S = lg.shape
    low, high, res = np.full((T, S), -1), np.full((T, S), -1), []
    for s in range(S):
        tr = pk = -1
        for j in range(T):
            x = lg[j, s]
            if not np.isfinite(x):
                continue
            if tr < 0 or not np.isfinite(sd[tr, s]):
                tr = pk = j
            elif x > lg[pk, s]:
                pk = j
            elif pk > tr and lg[pk, s] - x >= P_REV * sd[tr, s]:
                res.append((s, tr, pk))
                tr = pk = j
            elif x <= lg[tr, s]:
                tr = pk = j
            if np.isfinite(sd[tr, s]):
                low[j, s], high[j, s] = tr, pk
    return low, high, res


P_REV = P.REV


def _regression(lg, w):
    """Fitted rise over the last w bars and R2."""
    n, i = float(w), np.arange(len(lg))[:, None] * np.ones((1, lg.shape[1]))
    y = lg - np.nanmean(lg, 0)
    y = np.where(np.isfinite(lg), y, np.nan)
    sy, syy, siy = mean(y, w) * n, mean(y * y, w) * n, mean(np.where(np.isfinite(y), i, np.nan) * y, w) * n
    sx, sxx = n * (n - 1) / 2, (n - 1) * n * (2 * n - 1) / 6
    sxy = siy - (i - w + 1) * sy
    cxy, cxx, cyy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
    return cxy / cxx * (n - 1), np.where(cyy > 1e-10, cxy * cxy / (cxx * np.maximum(cyy, 1e-10)), 0.)


@njit(cache=True)
def _ema(x, n):
    T, S = x.shape
    out, a = np.full((T, S), np.nan), 2. / (n + 1)
    for s in range(S):
        for t in range(T):
            if np.isfinite(x[t, s]):
                p = out[t - 1, s] if t else np.nan
                out[t, s] = p + a * (x[t, s] - p) if np.isfinite(p) else x[t, s]
    return out


@njit(cache=True)
def _wsum(x, n):
    T, S = x.shape
    out = np.full((T, S), np.nan)
    for s in range(S):
        for t in range(T):
            if np.isfinite(x[t, s]):
                p = out[t - 1, s] if t else np.nan
                out[t, s] = p + (x[t, s] - p) / n if np.isfinite(p) else x[t, s]
    return out


def _rsi(c, n=14):
    d = c - lag(c, 1)
    up, dn = _wsum(np.where(np.isfinite(d), np.maximum(d, 0), np.nan), n), _wsum(np.where(np.isfinite(d), np.maximum(-d, 0), np.nan), n)
    return 100 * up / np.maximum(up + dn, 1e-15)


def _adx(h, l, c, n=14):
    u, d = h - lag(h, 1), lag(l, 1) - l
    ok = np.isfinite(u)
    tr = np.maximum(h, lag(c, 1)) - np.minimum(l, lag(c, 1))
    pd, md = (_wsum(np.where(ok, np.where((a > b) & (a > 0), a, 0.), np.nan), n) for a, b in ((u, d), (d, u)))
    x = _wsum(np.where(ok, tr, np.nan), n)
    pi, mi = pd / np.maximum(x, 1e-15), md / np.maximum(x, 1e-15)
    return _wsum(np.where(ok, 100 * np.abs(pi - mi) / np.maximum(pi + mi, 1e-15), np.nan), n)


# ------------------------------------------------------------------ indicators, triggers, states
def base(p: dict) -> dict:
    c = p["c"]
    b = {"lg": np.log(c), "atr": _wilder(p["h"], p["l"], c)}
    sd = np.full(c.shape, np.nan)
    for s in range(c.shape[1]):
        v = np.flatnonzero(np.isfinite(c[:, s]))
        sd[v, s] = P.sigma(p["t"][v], c[v, s])
    b["sd"] = sd
    b["low"], b["high"], r = _swing(b["lg"], sd)
    b["resets"] = np.array(r, int).reshape(-1, 3)
    return b


def cross(x, ok):
    n = ok.sum(1)
    return np.where(n >= 20, np.where(ok, x, 0).sum(1) / np.maximum(n, 1), np.nan)[:, None]


def rank_top(x, k):
    """The coin is among the k largest finite values of its row (at least 20 coins)."""
    z = np.where(np.isfinite(x), x, -np.inf)
    kth = np.partition(z, -k, axis=1)[:, -k][:, None]
    return np.isfinite(x) & (z >= kth) & (np.isfinite(x).sum(1) >= 20)[:, None]


def flags(p: dict, b: dict) -> tuple:
    o, h, l, c, q, tb, lg, sd, atr = (*(p[k] for k in ("o", "h", "l", "c", "q", "tb")), b["lg"], b["sd"], b["atr"])
    ok, T, S = np.isfinite(sd), *c.shape
    btc = p["sym"].index("BTCUSDT")
    vol, F, X = q / c, {}, {}
    ret = lg - lag(lg, 6)
    ma25, m6 = mean(c, 150), mean(c, 6)
    rise8, r28 = _regression(lg, 12)
    for n in (5, 10, 20):
        F[f"DON{n}"] = c > rmax(c, n * 6, 1)
    for a, z in ((7, 25), (3, 10)):
        fa = mean(c, a * 6)
        F[f"MA{a}_{z}"] = edge((fa > mean(c, z * 6)) & (c > fa))
    low20 = rmin(lg, 120)
    for m in (2, 3):
        F[f"TURN{m}"] = edge(lg - low20 >= m * sd - 1e-9)
    for n in (4, 6):
        rs, r2 = _regression(lg, n * 6)
        F[f"GRIND{n}"] = edge((r2 >= .7) & (rs >= .5 * sd * math.sqrt(n)))
    F["P6"], F["QUIET"], F["G_B"] = _p6(p, b)
    F["SURGE"] = _surge(c, lg, sd)
    F["DIP"] = edge((c / lag(c, 18) - 1 <= -.08) & (c > mean(c, 300)))
    F["VOLUP"] = edge((mean(q, 6) > 3 * mean(q, 120, 6)) & (ret > 0))
    F["XSMOM"] = edge(rank_top(lg - lag(lg, 84), 5))
    F["XSREV"] = edge(rank_top(lag(lg, 42) - lg, 5))
    F["G_HI24"] = c > rmax(h, 6, 1)
    old = lag(ma25, 6)
    com = np.isfinite(ma25) & np.isfinite(old)
    now, was, up, oup = (cross(x, com) for x in (c > ma25, lag(c, 6) > old, ret > 0, lag(ret, 6) > 0))
    br = ret[:, [btc]]
    lo6 = rmin(l, 6)
    higher = lo6 > lag(lo6, 6)
    F["G_RECOV"] = edge((oup < .5) & (up >= .6) & (ret > 0) & (c > rmax(c, 3, 1)))
    F["G_INDEP"] = edge((ret > 0) & (ret > br) & higher & ((br <= 0) | (now < .5)) & (rise8 >= .5 * sd) & (r28 >= .55))
    pv = rmax(vol, 12)
    F["G_CAPIT"] = edge((c > lag(c, 1)) & (vol < pv) & (c > m6) & (np.log(rmax(c, 42, 12) / rmin(l, 12)) >= 2.5 * sd) & (pv / mean(vol, 42, 12) >= 1.5))
    F["G_CONT"] = edge((c > ma25) & (ma25 > old) & (c > m6) & (lag(c, 1) <= lag(m6, 1)) & ((rmax(c, 18, 6) - lo6) / atr >= 1))
    top, spread = rmax(h, 42, 1), (h - l) / c
    F["G_RANGE"] = edge((c > top) & (mean(spread, 6, 1) < mean(spread, 36, 7)) & (np.log(top / rmin(l, 42, 1)) <= 3 * sd) & (vol / mean(vol, 42, 1) >= 1))
    e20 = _ema(c, 20)
    macd = _ema(c, 12) - _ema(c, 26)
    hist, rsi = macd - _ema(macd, 9), _rsi(c)
    F["G_REG"] = edge((c > e20) & (e20 / lag(e20, 1) - 1 >= .0008) & (hist > 0) & (hist > lag(hist, 1)) & (rsi >= 50) & (rsi <= 70)
                      & (_adx(h, l, c) >= 18) & (vol / mean(vol, 20) >= .65) & (c / e20 - 1 <= .03) & (c / lag(c, 18) - 1 <= .12)
                      & (c > .97 * mean(c, 42)))
    r7 = lg - lag(lg, 42)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(r7).sum(1)[:, None] >= 10, r7, 0.), 1)[:, None]
    turn = mean(q, 180) * 6
    alive = np.isfinite(turn)
    pct = np.where(alive, np.argsort(np.argsort(np.where(alive, turn, np.inf), 1), 1) / np.maximum(alive.sum(1), 1)[:, None], np.nan)
    one = np.ones((1, S), bool)
    X["BREADTH50"], X["BREADTH_UP"] = (now >= .5) & one, (now - was >= .10) & one
    X["RS7"], X["BEATS_BTC"] = r7 > med, ret > br
    X["BTC_MA56"], X["BTC_UP3"] = (c[:, [btc]] > mean(c[:, [btc]], 336)) & one, (br >= .032) & one
    X["SD3"], X["SD4"], X["LOWTURN"] = sd <= .03, sd <= .04, pct < .4
    X["TAKER52"] = mean(tb, 6) > .52 * mean(q, 6)
    X["VOL_UP"], X["QUIET24"] = mean(vol, 6) > 1.5 * mean(vol, 36, 6), mean(spread, 6) < mean(spread, 36, 6)
    X["SMOOTH"], X["MA99"] = (r28 >= .65) & (rise8 > 0), c > mean(c, 594)
    X["NOT_FAR"] = lg - np.log(rmin(l, 30)) <= 2 * sd
    F = {k: F[k] & ok for k in TRIGGERS}
    for k in TRIGGERS:
        f, r = F[k], F[k].copy()
        for j in range(1, 13):
            r[j:] |= f[:-j]
        X["+" + k] = r
    return F, X, np.where(alive, turn, 0.)


@njit(cache=True)
def _surge(c, lg, sd):
    T, S = c.shape
    f = np.zeros((T, S), np.bool_)
    for s in range(S):
        for k in range(2, T):
            if not (np.isfinite(sd[k, s]) and lg[k, s] - lg[k - 2, s] >= 1.5 * sd[k, s]):
                continue
            top = c[k, s]
            for j in range(k + 1, min(T, k + 31)):
                if not c[j, s] >= c[k - 2, s]:
                    break
                if j >= k + 2 and c[j, s] > top:
                    f[j, s] = True
                    break
                top = max(top, c[j, s])
    return f


def _p6(p, b):
    """P6 and QUIET with p6_core's own set-up code, B as in gpt_models.b_signals; flags sit on the decision bar."""
    p6, qt, gb = (np.zeros(p["c"].shape, bool) for _ in range(3))
    for s in range(p["c"].shape[1]):
        v = np.flatnonzero(np.isfinite(p["c"][:, s]))
        a, z = v[0], v[-1] + 1
        g = {k: p[k][a:z, s] for k in "ohlc"} | {"sd": b["sd"][a:z, s]}
        q, x = P.setups(g)
        c, l, sd, atr = g["c"], g["l"], g["sd"], b["atr"][a:z, s]
        qt[a:z, s] = q
        sig = _p6_clock(q | x, g["o"], l, c, sd, atr)
        p6[a:z, s] = sig
        low = b["low"][a:z, s]
        gb[a:z, s] = _b(c, l, sd, np.where(low >= 0, low - a, -1), sig)
    return p6, qt, gb


@njit(cache=True)
def _p6_clock(f, o, l, c, sd, atr):
    n, free, out = len(c), 0, np.zeros(len(c), np.bool_)
    for j in range(n):
        i = j + 1
        if not f[j] or i < free or i >= n or not np.isfinite(sd[j]):
            continue
        e = _trail4(o, c, atr, sd, i)
        free = n if e < 0 else max(e + 1, i + 6)
        k = i + 3
        if k < n and c[k - 1] > o[i] and (c[i] > o[i]) + (c[i + 1] > o[i]) + 1 >= 2 and l[k - 1] > l[k - 3]:
            out[k - 1] = True
    return out


@njit(cache=True)
def _trail4(o, c, atr, sd, e):
    px = o[e]
    pk, fl, arm = px, px - 4 * atr[e - 1], px * max(1.08, math.exp(4 * sd[e - 1]))
    for j in range(e, len(c) - 1):
        pk = max(pk, c[j])
        fl = max(fl, pk - 4 * atr[j])
        if pk >= arm:
            fl = max(fl, px + .85 * (pk - px))
        if c[j] < fl:
            return j + 1
    return -1


@njit(cache=True)
def _b(c, l, sd, low, p6):
    n, last, used, out = len(c), -6, -1, np.zeros(len(c), np.bool_)
    for j in range(3, n - 1):
        if low[j] < 0:
            continue
        age, rise = j - low[j], math.log(c[j] / c[low[j]]) / sd[j]
        if not (2 <= age <= 12 and .25 <= rise <= 1 and l[j] > l[j - 1] > l[j - 2] and c[j] > max(c[j - 1], c[j - 2], c[j - 3])):
            continue
        e = j + 1
        if low[j] == used or e - last < 6 or p6[max(0, j - 5):j + 1].any():
            continue
        last, used = e, low[j]
        out[j] = True
    return out


# ------------------------------------------------------------------ exits: every fill bar, every exit
@njit(cache=True)
def exits(J, C, o, h, l, c, lg, atr, sd, low, high, dl5, ma10, last):
    """Fill at the open of J + 1. Returns the exit fill bar and the net result; a trade alive at the end closes at the last close."""
    n = len(J)
    xb, net = np.zeros((n, 7), np.int64), np.zeros((n, 7))
    for i in range(n):
        s, e = C[i], J[i] + 1
        px, end = o[e, s], last[s]
        s0, a0 = sd[e - 1, s], atr[e - 1, s]
        lp, be = math.log(px), px / KEEP
        pk, k, left = px, 4, 7
        fb, fk = px - 4 * a0, px - 3 * a0
        armb, armk = px * max(1.08, math.exp(4 * s0)), px * max(1.06, math.exp(3 * s0))
        done = np.zeros(7, np.bool_)
        for j in range(e, end):
            x = c[j, s]
            pk = max(pk, x)
            dn = math.log(pk / x)
            if k == 4 and j >= e + 2 and x > c[j - 1, s] > c[j - 2, s] and x >= px + 2 * a0:
                k = 6
            fb = max(fb, pk - k * atr[j, s])
            if pk >= armb:
                fb = max(fb, px + .85 * (pk - px))
            fk = max(fk, pk - 3 * atr[j, s])
            if pk >= armk:
                fk = max(fk, px + .90 * (pk - px))
            tr3 = dn > 3 * s0
            b = x < fb
            if not b and not done[2] and x > be:
                a = low[j, s]
                if 0 <= a < e and j - a >= 24:
                    lo, hi = c[a, s], c[high[j, s], s]
                    g = math.log(hi / lo)
                    b = g >= max(GAIN, 4 * sd[a, s]) and lo <= px <= lo * math.exp(g / 3) and x >= lo + .8 * (hi - lo)
            z = (dn > 2 * s0, tr3, b, tr3 or (lg[j, s] - lp >= 4 * s0 and lg[j, s] - lg[j - 6, s] >= 2 * s0), tr3 or x < dl5[j, s],
                 tr3 or x < ma10[j, s], x < fk)
            for m in range(7):
                if z[m] and not done[m]:
                    done[m], xb[i, m], net[i, m] = True, j + 1, o[j + 1, s] / px * KEEP - 1
                    left -= 1
            if left == 0:
                break
        for m in range(7):
            if not done[m]:
                xb[i, m], net[i, m] = end, c[end, s] / px * KEEP - 1
    return xb, net


GAIN = P.GAIN


@njit(cache=True)
def _good(J, C, xb, net, o, c, sd, R):
    """Bought in the first third of a finished rise and sold with at least half of its log gain; second output: early alone."""
    T, S = c.shape
    own = np.full((T, S), -1)
    for r in range(len(R)):
        s, a, b = R[r]
        g = math.log(c[b, s] / c[a, s])
        if b - a >= 24 and g >= max(GAIN, 4 * sd[a, s]) - 1e-9:
            for t in range(a + 1, b + 1):
                own[t, s] = r
                if math.log(c[t, s] / c[a, s]) >= g / 3 - 1e-12:
                    break
    good, early = np.zeros(xb.shape, np.bool_), np.zeros(len(J), np.bool_)
    for i in range(len(J)):
        s, e = C[i], J[i] + 1
        r = own[e, s]
        if r < 0:
            continue
        lo, g = c[R[r, 1], s], math.log(c[R[r, 2], s] / c[R[r, 1], s])
        if not lo <= o[e, s] <= lo * math.exp(g / 3):
            continue
        early[i] = True
        for m in range(xb.shape[1]):
            good[i, m] = math.log1p(net[i, m]) >= .5 * g
    return good, early


# ------------------------------------------------------------------ rules
def catalogue() -> list:
    """(trigger, tuple of states, exit)."""
    sets = [()] + [(k,) for k in STATES] + [("+" + k,) for k in TRIGGERS] + list(itertools.combinations(STATES, 2))
    return [(t, f, x) for t in TRIGGERS for f in sets if f != ("+" + t,) for x in EXITS]


@njit(cache=True)
def walk(ev, need, bits, bar, col, day, win, mon, xb, net, good, ncol, nmon, stat):
    """One trigger, all its (state set, exit) rules. ev: event rows in time order, larger turnover first.
    stat[rule] = per window: n, mean net, t of the mean by months, good share."""
    free, cnt, tot = np.zeros(ncol, np.int64), np.zeros((3, nmon)), np.zeros((3, nmon))
    r = 0
    for f in range(len(need)):
        for x in range(net.shape[1]):
            free[:] = 0
            cnt[:] = 0
            tot[:] = 0
            g = np.zeros(3)
            d, used = -1, 0
            for i in ev:
                if bits[i] & need[f] != need[f]:
                    continue
                if day[i] != d:
                    d, used = day[i], 0
                if used >= CAP or bar[i] + 1 < free[col[i]]:
                    continue
                used += 1
                free[col[i]] = xb[i, x] + 1
                w = win[i]
                if w >= 0:
                    cnt[w, mon[i]] += 1
                    tot[w, mon[i]] += net[i, x]
                    g[w] += good[i, x]
            for w in range(3):
                n = cnt[w].sum()
                if n > 0:
                    mu = tot[w].sum() / n
                    se = math.sqrt(((tot[w] - mu * cnt[w]) ** 2).sum()) / n
                    stat[r, w, 0], stat[r, w, 1], stat[r, w, 2], stat[r, w, 3] = n, mu, mu / max(se, 1e-12), g[w] / n
            r += 1


def events(p: dict):
    """Everything the walk needs for one history."""
    b = base(p)
    with np.errstate(all="ignore"):
        F, X, turn = flags(p, b)
    T, S = p["c"].shape
    last = np.array([np.flatnonzero(np.isfinite(p["c"][:, s]))[-1] for s in range(S)])
    anyf = np.any([F[k] for k in TRIGGERS], 0) & (np.arange(T)[:, None] < last[None, :] - 1)
    J, C = np.nonzero(anyf)
    order = np.lexsort((-turn[J, C], J))
    J, C = J[order], C[order]
    with np.errstate(all="ignore"):
        dl5, ma10 = rmin(p["c"], 30, 1), mean(p["c"], 60)
    xb, net = exits(J, C, *(p[k] for k in "ohlc"), b["lg"], b["atr"], b["sd"], b["low"], b["high"], dl5, ma10, last)
    good, early = _good(J, C, xb, net, p["o"], p["c"], b["sd"], b["resets"])
    names = list(X)
    bits = np.zeros(len(J), np.int64)
    for i, k in enumerate(names):
        bits |= X[k][J, C].astype(np.int64) << i
    fill = p["t"][J] + BAR
    win = np.full(len(J), -1)
    for w, (lo, hi) in enumerate(WINDOWS):
        win[(fill >= ms(lo)) & (fill < ms(hi))] = w
    return {"J": J, "C": C, "xb": xb, "net": net, "good": good, "early": early, "bits": bits, "names": names, "win": win, "fill": fill,
            "day": fill // 86_400_000, "mon": P.months(fill) - P.months(p["t"][:1])[0], "F": {k: np.flatnonzero(F[k][J, C]) for k in TRIGGERS}}


def score(e: dict, cat: list, ncol: int) -> np.ndarray:
    out, a = np.zeros((len(cat), 3, 4)), 0
    for t in TRIGGERS:
        mine = [c for c in cat if c[0] == t]
        need = np.array([sum(1 << e["names"].index(k) for k in c[1]) for c in mine[::len(EXITS)]], np.int64)
        walk(e["F"][t], need, e["bits"], e["J"], e["C"], e["day"], e["win"], e["mon"], e["xb"], e["net"], e["good"], ncol, int(e["mon"].max()) + 1,
             out[a:a + len(mine)])
        a += len(mine)
    return out


def load(f) -> dict:
    with np.load(f) as z:
        return panel({k: z[k] for k in z.files})


def _world(a):
    f, out, w = a
    g = Path(out) / f"w{w:03d}.npy"
    if not g.exists():
        p = shuffle(load(f), w)
        np.save(g, score(events(p), catalogue(), p["c"].shape[1]).astype(np.float32))
    return w


# ------------------------------------------------------------------ judgement
def below(a: np.ndarray, i: int) -> np.ndarray:
    """a [worlds, rules]: for each rule the share of the OTHER shuffled worlds below row i (ties count half)."""
    k = np.arange(1, len(a)) if i == 0 else np.array([j for j in range(1, len(a)) if j != i])
    return ((a[k] < a[i]).mean(0) + .5 * (a[k] == a[i]).mean(0))


def trial(A: np.ndarray, i: int, w: int, min_n: int = MIN_N) -> np.ndarray:
    """A [worlds, rules, windows, 4]. All conditions of section 4 for world i judged as if it were real."""
    r = A[i, :, w]
    return ((r[:, 0] >= min_n) & (r[:, 1] > 0) & (r[:, 2] >= Z80) & (below(A[:, :, w, 1], i) >= SHARE) & (below(A[:, :, w, 3], i) >= SHARE))


def zsum(A: np.ndarray, i: int, w: int) -> np.ndarray:
    k = [j for j in range(1, len(A)) if j != i]
    z = 0.
    for m in (1, 3):
        x = A[k, :, w, m]
        z = z + (A[i, :, w, m] - x.mean(0)) / np.maximum(x.std(0), 1e-6 if m == 1 else 1e-4)
    return z


def judge(A: np.ndarray, cat: list) -> dict:
    single = np.array([not c[1] for c in cat])
    W, rows = len(A), []
    for i in range(W):
        t0, t1 = trial(A, i, 0), trial(A, i, 1)
        ok = trial(A, i, 0, MIN_CHOICE)
        z = np.where(ok, zsum(A, i, 0), -np.inf)
        best = int(np.argmax(z)) if ok.any() else -1
        top = np.argsort(-z)[:50]
        top = top[np.isfinite(z[top])]
        rows.append({"single_choice": int((t0 & single).sum()), "single_both": int((t0 & t1 & single).sum()), "both": int((t0 & t1).sum()),
                     "eligible": int(ok.sum()), "best": best, "best_z": float(z[best]) if best >= 0 else None,
                     "confirmed": bool(best >= 0 and t1[best]), "top50_confirmed": float(t1[top].mean()) if len(top) else 0.})
    return {"rows": rows, "t0": trial(A, 0, 0), "t1": trial(A, 0, 1)}


def describe(A, cat, r: int) -> dict:
    out = {"rule": "|".join((cat[r][0], "&".join(cat[r][1]) or "-", cat[r][2]))}
    for w, name in enumerate(("2018-22", "2023-25", "2026")):
        n, mu, t, g = A[0, r, w].tolist()
        if n:
            out[name] = {"n": int(n), "net_pct": round(100 * mu, 2), "t": round(t, 2), "good_pct": round(100 * g, 2),
                         "net_worlds": round(100 * float(A[1:, r, w, 1].mean()), 2), "good_worlds": round(100 * float(A[1:, r, w, 3].mean()), 2),
                         "net_above": round(float(below(A[:, :, w, 1], 0)[r]), 3), "good_above": round(float(below(A[:, :, w, 3], 0)[r]), 3)}
    return out


FROZEN, FLOOR, Z90 = (("G_REG", ("BTC_UP3",), "TR3"), ("QUIET", (), "TR3")), 1e6, 1.2816


def picks(e: dict, rule: tuple, use: np.ndarray) -> np.ndarray:
    """Events the rule really buys: `use` [events] says which coins may be bought."""
    t, f, x = rule
    need, xi, free, d, used, out = sum(1 << e["names"].index(k) for k in f), EXITS.index(x), {}, -1, 0, []
    for i in e["F"][t]:
        if e["bits"][i] & need != need or not use[i]:
            continue
        if e["day"][i] != d:
            d, used = e["day"][i], 0
        if used >= CAP or e["J"][i] + 1 < free.get(e["C"][i], 0):
            continue
        used += 1
        free[e["C"][i]] = e["xb"][i, xi] + 1
        out.append(i)
    return np.array(out, int)


def month_t(d: np.ndarray, mon: np.ndarray) -> float:
    return float(d.sum() / max(math.sqrt((np.bincount(mon, d - d.mean()) ** 2).sum()), 1e-12))


def same_moment(p: dict, b: dict, e: dict, i: np.ndarray, xi: int, may: np.ndarray) -> np.ndarray:
    """Per picked event: mean net and good share of every other eligible coin bought at that bar with the same exit."""
    T, S = p["c"].shape
    last = np.array([np.flatnonzero(np.isfinite(p["c"][:, s]))[-1] for s in range(S)])
    bars = np.unique(e["J"][i])
    k, C = np.nonzero(may[bars] & np.isfinite(b["sd"][bars]) & (bars[:, None] < last[None] - 1))
    with np.errstate(all="ignore"):
        xb, net = exits(bars[k], C, *(p[x] for x in "ohlc"), b["lg"], b["atr"], b["sd"], b["low"], b["high"], rmin(p["c"], 30, 1), mean(p["c"], 60), last)
    good, _ = _good(bars[k], C, xb, net, p["o"], p["c"], b["sd"], b["resets"])
    out = np.full((len(i), 2), np.nan)
    for n, j in enumerate(i):
        q = (bars[k] == e["J"][j]) & (C != e["C"][j])
        if q.any():
            out[n] = net[q, xi].mean(), good[q, xi].mean()
    return out


def check(p: dict, e: dict, b: dict, seen: set, rule: tuple) -> dict:
    xi = EXITS.index(rule[2])
    may = (mean(p["q"], 180) * 6 >= FLOOR) & ~np.array([s in seen for s in p["sym"]])[None]
    i = picks(e, rule, may[e["J"], e["C"]] & (e["win"] >= 0))
    i = i[(e["fill"][i] >= ms(WINDOWS[0][0]))]
    m = same_moment(p, b, e, i, xi, may)
    i, m = i[np.isfinite(m[:, 0])], m[np.isfinite(m[:, 0])]
    year = p["t"][e["J"][i]].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    out = {}
    for name, q in [("all", year > 0), ("2018-22", e["win"][i] == 0), ("2023-25", e["win"][i] == 1), ("2026", e["win"][i] == 2)] + [(str(y), year == y) for y in np.unique(year)]:
        if q.sum() < 5:
            continue
        n, g, mo = e["net"][i, xi][q], e["good"][i, xi][q].astype(float), e["mon"][i][q]
        d, dg = n - m[q, 0], g - m[q, 1]
        out[name] = {"n": int(q.sum()), "net_pct": 100 * n.mean(), "net_t": month_t(n, mo), "median_pct": 100 * np.median(n), "win_pct": 100 * (n > 0).mean(),
                     "net_without_best5_pct": 100 * np.sort(n)[:-5].mean() if len(n) > 5 else None, "control_net_pct": 100 * m[q, 0].mean(), "diff_pp": 100 * d.mean(), "diff_t": month_t(d, mo),
                     "good_pct": 100 * g.mean(), "control_good_pct": 100 * m[q, 1].mean(), "good_t": month_t(dg, mo), "early_pct": 100 * e["early"][i][q].mean(),
                     "hold_days": float((e["xb"][i, xi] - e["J"][i])[q].mean() / BPD)}
    a, z = out["all"], out.get("2023-25", {"net_pct": -1, "diff_pp": -1})
    out["pass"] = bool(a["n"] >= 300 and a["net_pct"] > 0 and z["net_pct"] > 0 and a["diff_t"] >= Z90 and z["diff_pp"] > 0 and a["good_t"] >= Z90)
    return out


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["run"]:
        out, worlds, procs = Path(a[2]), int(a[3]) if len(a) > 3 else 60, int(a[4]) if len(a) > 4 else 4
        out.mkdir(parents=True, exist_ok=True)
        with Pool(procs) as p:
            for w in p.imap_unordered(_world, [(a[1], a[2], w) for w in range(worlds + 1)]):
                print(w, end=" ", flush=True)
        return 0
    if a[:1] == ["check"]:
        import provenance as PV
        PV.require_clean()
        with np.load(a[2]) as z:
            seen = set(z.files)
        p = load(a[1])
        e, b = events(p), base(p)
        r = {"spec": "rule-revision-1225-spec.md section 8", "coins": len(set(p["sym"]) - seen),
             **{"|".join((q[0], "&".join(q[1]) or "-", q[2])): check(p, e, b, seen, q) for q in FROZEN}, "provenance": PV.code_state()}
        (HERE.parent / "docs/audit/results/RULE_REVISION_OTHER_COINS.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
        return 0
    if a[:1] != ["judge"]:
        print(__doc__)
        return 0
    import provenance as PV
    cat, A = catalogue(), np.stack([np.load(f) for f in sorted(Path(a[1]).glob("w*.npy"))]).astype(float)
    j = judge(A, cat)
    real, null = j["rows"][0], j["rows"][1:]
    keys = ("single_choice", "single_both", "both", "eligible", "best_z", "confirmed", "top50_confirmed")
    z0 = real["best_z"]
    res = {"spec": "rule-revision-1225-spec.md", "rules": len(cat), "worlds": len(A) - 1, "real": real,
           "worlds_mean": {k: float(np.mean([x[k] or 0 for x in null])) for k in keys},
           "worlds_at_least_real": {k: float(np.mean([(x[k] or 0) >= (real[k] or 0) for x in null])) for k in keys},
           "winner": describe(A, cat, real["best"]) if real["best"] >= 0 else None, "best_z_rank_p": None if z0 is None else
           float(np.mean([(x["best_z"] or -9) >= z0 for x in null])),
           "singles": [describe(A, cat, r) | {"trial": [bool(j["t0"][r]), bool(j["t1"][r])]} for r in range(len(cat)) if not cat[r][1]],
           "both_windows": [describe(A, cat, int(r)) for r in np.argsort(-(zsum(A, 0, 0) + zsum(A, 0, 1))) if j["t0"][r] and j["t1"][r]][:40],
           "provenance": PV.code_state()}
    f = HERE.parent / "docs/audit/results/RULE_REVISION.json"
    f.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("rules", "worlds", "real", "worlds_mean", "worlds_at_least_real", "best_z_rank_p", "winner")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
