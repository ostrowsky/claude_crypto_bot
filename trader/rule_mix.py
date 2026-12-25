"""The rejected price rules, GPT's rules and their combinations at the 80% level (rules-revision-1225-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 rule_mix.py build choose|look WORLD    tables of one world (0 real, others shuffled)
                                              rule_mix.py grid WORLD [look]           every combination; "look" only for the persistence table, never for a choice
                                              rule_mix.py choose                      qualified, finalists, search luck
                                              rule_mix.py look                        finalists on 2024-2025, once
Reads the 15m archive, stored funding and files/watchlist.json; writes trader/runtime/rule_mix/ and docs/audit/results/RULE_MIX_*.json.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402
import trend_picker as T          # noqa: E402

BPD, ms = P.BPD, T.ms
START = T.START
CAP, LEVEL = 2, .80
OWN_TRIG = ("HIGH5 HIGH10 HIGH20 MA7_25 MA3_10 TURN2 TURN3 GRIND4 GRIND6 SURGE DIP VOL3 DAY25 P6 WORST MOM56 REB2 "
            "HIGH1 REG48 CAPIT CONT RANGE ACCUM QUIET TURNG BREC").split()
MARKET_TRIG = ("CRASH", "RECOV", "INDEP")
TRIG = (*OWN_TRIG, *MARKET_TRIG)
OWN_STATE = ("SQZ", "VOLUP", "CALM", "LUP", "LDN", "FNEG", "UPV", "LOWPOS")
MARKET_STATE = ("BRHI", "BRLO", "BTCUP", "BTCDN", "STR7", "IND1", "THIN", "LIQ")
STATE = (*OWN_STATE, *MARKET_STATE)
RAW = ("c25", "r1", "r7", "bar", "turn", "smooth", "top12")
OPPOSITE = ({"BRHI", "BRLO"}, {"BTCUP", "BTCDN"}, {"LUP", "LDN"}, {"THIN", "LIQ"})
EXITS = ("B", "SD15", "SD25", "MA10", "LOCK")
WINDOWS = {"choose": ("2024-01-01", range(2018, 2024)), "look": ("2026-01-01", range(2024, 2026))}
WORLDS = {"choose": (0, 1, 2, 3, 4, 5), "look": (0, 6, 7, 8, 9, 10)}
RES = HERE.parent / "docs/audit/results"
KEYS = ("n", "net", "early", "money", "ze", "zm", "years", "raw_early", "timely", "per_day")


# ------------------------------------------------------------------ rolling helpers, bar j included
def roll(x, n, fn=np.mean, shift=0) -> np.ndarray:
    """fn over n bars that end `shift` bars before j (shift 0: j is the last one)."""
    out = np.full(len(x), np.nan)
    if len(x) >= n + shift:
        out[n - 1 + shift:] = fn(win(x[:len(x) - shift], n), axis=1)
    return out


def lag(x, n) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[n:] = x[:-n]
    return out


def climb(lg, n):
    """Fitted log rise over n bars and R^2 of the line."""
    rise, r2 = np.full(len(lg), np.nan), np.full(len(lg), np.nan)
    if len(lg) >= n:
        w, k = win(lg, n), np.arange(n) - (n - 1) / 2
        b = w @ k / (k @ k)
        v = w.var(axis=1) * n
        rise[n - 1:] = b * (n - 1)
        r2[n - 1:] = b * b * (k @ k) / np.maximum(v, 1e-18)
    return rise, r2


# ------------------------------------------------------------------ one coin
def own(s: dict, fund: np.ndarray) -> dict:
    """Triggers, states and raw columns of one coin, all known at the close of bar j."""
    import btc_trend as B
    import gpt_models as G
    c, o, h, l, q, sd, atr = (s[k] for k in ("c", "o", "h", "l", "q", "sd", "atr"))
    n, lg, low = len(c), np.log(c), np.asarray(s["low"])
    ok = np.isfinite(sd)
    d = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        up = np.r_[False, c[1:] > c[:-1]]
        hl = np.r_[False, l[1:] > l[:-1]]
        ma = {k: roll(c, k * BPD) for k in (3, 7, 10, 25, 50, 99)}
        for k in (1, 5, 10, 20):
            d[f"HIGH{k}"] = c > P._prior(c, k * BPD, np.max)
        d["MA7_25"] = (ma[7] > ma[25]) & (c > ma[7])
        d["MA3_10"] = (ma[3] > ma[10]) & (c > ma[3])
        g20 = lg - roll(lg, 20 * BPD, np.min)
        d["TURN2"], d["TURN3"] = g20 >= 2 * sd, g20 >= 3 * sd
        for k in (4, 6):
            r, r2 = climb(lg, k * BPD)
            d[f"GRIND{k}"] = (r2 >= .7) & (r >= .5 * sd * math.sqrt(k))
        r48, r2 = climb(lg, 12)
        d["REG48"] = (r2 >= .65) & (r48 >= .5 * sd)
        d["SURGE"] = B.entries(s)["SURGE"]
        d["REB2"] = (low >= 0) & (lg - lg[np.maximum(low, 0)] >= 2 * sd)
        d["DIP"] = (lg - lag(lg, 18) <= math.log(.92)) & (c > ma[50])
        qd = roll(q, 6, np.sum)
        d["VOL3"] = (qd >= 3 * roll(q, 120, np.mean, 6) * 6) & (lg > lag(lg, 6))
        k = np.maximum.accumulate(np.where((s["t"] // P.BAR_MS) % BPD == 0, np.arange(n), -1))
        d["DAY25"] = (k >= 0) & (c >= 1.025 * o[np.maximum(k, 0)])
        r7 = lg - lag(lg, 42)
        d["WORST"] = (lag(r7, 1) <= -3 * lag(sd, 1)) & up
        d["MOM56"] = lg - lag(lg, 336) > 0
        bot, wk = roll(c, 12, np.min), roll(c, 42, np.max, 12)
        drop, gain = np.log(wk / bot), np.log(c / bot)
        brk = hl & (c > P._prior(c, 3, np.max))
        d["QUIET"] = (sd <= .03) & (drop >= 3 * sd) & (gain >= .25 * sd) & (gain <= 1.5 * sd) & brk
        d["TURNG"] = (drop >= 2.5 * sd) & (gain >= .4 * sd) & (gain <= 1.25 * sd) & brk
        spike, m6 = roll(q, 12, np.max), roll(c, 6)
        d["CAPIT"] = (drop >= 2.5 * sd) & (spike >= 1.5 * roll(q, 42, np.mean, 12)) & up & (c > m6) & (lag(c, 1) <= lag(m6, 1)) & (q < spike)
        d["CONT"] = (c > ma[25]) & (ma[25] > lag(ma[25], 6)) & (roll(c, 6, np.min) <= roll(c, 18, np.max, 6) - atr) & (c > m6) & (lag(c, 1) <= lag(m6, 1))
        rng = (h - l) / c
        d["RANGE"] = ((c > P._prior(c, 42, np.max)) & (np.log(roll(c, 42, np.max, 1) / roll(c, 42, np.min, 1)) <= 3 * sd)
                      & (roll(rng, 6, np.mean, 1) < roll(rng, 36, np.mean, 7)) & (q >= roll(q, 42, np.mean, 1)))
        dn = np.where(up, 0., q)
        share = roll(dn, 12, np.sum, 1) / roll(q, 12, np.sum, 1)
        place = np.where(h > l, (2 * c - h - l) / np.where(h > l, h - l, 1), 0.) * q
        d["ACCUM"] = ((roll(rng, 12, np.mean, 1) <= .8 * roll(rng, 30, np.mean, 13)) & (share < .45) & (share < roll(dn, 30, np.sum, 13) / roll(q, 30, np.sum, 13))
                      & (roll(l, 6, np.min) > roll(l, 6, np.min, 6)) & (roll(place, 12, np.sum, 1) > 0) & up & (c > P._prior(c, 6, np.max))
                      & (np.log(c / roll(c, 30, np.min)) <= 2 * sd))
        fills = P.entries(s)["signal"]
        for name, z in (("P6", fills), ("BREC", G.b_signals(s, fills))):
            x = np.zeros(n + 1, bool)
            x[np.asarray(z, int)] = True
            d[name] = x[1:]
        for k in OWN_TRIG:
            d[k] = np.asarray(d[k], bool) & ok
        d["SQZ"] = np.log(roll(c, 30, np.max) / roll(c, 30, np.min)) <= .4 * np.log(roll(c, 120, np.max) / roll(c, 120, np.min))
        d["VOLUP"] = qd >= 1.5 * roll(q, 120) * 6
        d["CALM"] = sd <= .03
        d["LUP"], d["LDN"] = c > ma[99], c <= ma[99]
        d["FNEG"] = roll(np.asarray(fund, float), 18) < 0
        d["UPV"] = roll(np.where(up, q, 0.), 6, np.sum) >= .6 * qd
        d["LOWPOS"] = (low >= 0) & (lg - lg[np.maximum(low, 0)] <= 1.5 * sd)
        d["c25"], d["r1"], d["r7"], d["bar"] = np.log(c / ma[25]), lg - lag(lg, 6), r7, lg - lag(lg, 1)
        d["turn"] = roll(q, 180) * BPD
        r2_ = r2 >= .55
        d["smooth"] = (r2_ & (r48 >= .5 * sd) & (roll(l, 6, np.min) > roll(l, 6, np.min, 6))).astype(float)
        d["top12"] = (c > P._prior(c, 3, np.max)).astype(float)
    return d


def starts(s: dict, rev: float, min_bars: int, gain: float, gain_sd: float):
    """For a decision at bar j filled at j + 1: is the label known, is it an early entry, at which bar is the peak."""
    n, lg = len(s["c"]), np.log(s["c"])
    z = P.swing(s["c"], np.asarray(s["sd"]) * rev / P.REV)["resets"]
    known, early, peak = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1)
    if z:
        known[max(z[0][0] - 1, 0):max(z[-1][1], 0)] = True
    for a, b in z:
        g = lg[b] - lg[a]
        if b - a < min_bars or g < max(gain, gain_sd * s["sd"][a]) - 1e-9:
            continue
        third = a + int(np.flatnonzero(lg[a:b + 1] - lg[a] >= g / 3 - 1e-12)[0])
        e = np.arange(a + 1, third + 1)
        px = np.log(s["o"][e])
        e = e[(px >= lg[a] - 1e-12) & (px <= lg[a] + g / 3)]
        early[e - 1], peak[e - 1] = True, b
    return known, early, peak


def exits(s: dict, name: str):
    """Exit bar and net % for every decision bar j; an open trade is marked at the last close."""
    import p6_depth as D
    c, o, n = s["c"], s["o"], len(s["c"])
    X, net = np.full(n, -1), np.full(n, np.nan)
    j0 = np.flatnonzero(np.isfinite(s["sd"][:-1]))
    if name == "B":
        for j in j0[np.asarray(s["low"])[j0] >= 0]:
            r = D.exit_b(s, int(j) + 1)
            X[j], net[j] = (r["x"], r["net"]) if r["x"] > 0 else (n - 1, r["last"])
        return X, 100 * net
    px, sd = o[j0 + 1], s["sd"][j0]
    pk, fl, live = px.copy(), np.full(len(j0), -np.inf), np.ones(len(j0), bool)
    ma = roll(c, 10 * BPD)
    for k in range(n):
        i = np.flatnonzero(live)
        b = j0[i] + 1 + k
        i, b = i[b < n - 1], b[b < n - 1]
        if not len(i):
            break
        v = c[b]
        pk[i] = np.maximum(pk[i], v)
        if name == "MA10":
            out = (v < ma[b]) | (v < pk[i] * np.exp(-3 * sd[i]))
        elif name == "LOCK":
            fl[i] = np.maximum(fl[i], pk[i] - 3 * s["atr"][b])
            arm = np.log(pk[i] / px[i]) >= np.maximum(math.log(1.06), 3 * sd[i])
            fl[i] = np.where(arm, np.maximum(fl[i], px[i] + .9 * (pk[i] - px[i])), fl[i])
            out = v < fl[i]
        else:
            out = v < pk[i] * np.exp(-float(name[2:]) / 10 * sd[i])
        X[j0[i[out]]] = b[out] + 1
        live[i[out]] = False
    op = X[j0] < 0
    net[j0] = np.where(op, c[-1], o[np.maximum(X[j0], 0)]) / px * P.KEEP - 1
    X[j0[op]] = n - 1
    return X, 100 * net


def funding(sym: str, t: np.ndarray) -> np.ndarray:
    """Last settled funding rate known at the close of each 4h bar."""
    import experiment_p6_newdata as E
    out, ft, fr = np.full(len(t), np.nan), np.zeros(0, np.int64), np.zeros(0)
    for d in ("history_bh/funding", "funding"):
        f = E.DATA / d / f"{sym}_funding.npz"
        if f.exists():
            with np.load(f) as z:
                k = z["t"] > (ft[-1] if len(ft) else -1)
                ft, fr = np.r_[ft, z["t"][k]], np.r_[fr, z["rate"][k]]
    if len(ft):
        i = np.searchsorted(ft, t + P.BAR_MS, side="right") - 1
        good = (i >= 0) & (t + P.BAR_MS - ft[np.maximum(i, 0)] <= 24 * 3_600_000)
        out[good] = fr[i[good]]
    return out


def _coin(a):
    import experiment_p6_newdata as E
    import gpt_models as G
    sym, end, world = a
    b = E.own_bars(sym)
    if not len(b["t"]):
        return []
    k = (b["t"] >= ms(START)) & (b["t"] < ms(end))
    out = []
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        if len(g["t"]) < 100 * BPD:
            continue
        fund = G.shuffle({**g, "q": funding(sym, g["t"])}, world)["q"]
        s = P.prepare(G.shuffle(g, world))
        n, i0 = len(g["t"]), int((g["t"][0] - ms(START)) // P.BAR_MS)
        d = own(s, fund)
        k1, e1, p1 = starts(s, P.REV, P.MIN_BARS, P.GAIN, P.GAIN_SD)
        k2, e2, p2 = starts(s, 1.5, 6, math.log(1.05), 2.5)
        kn = k1 & k2
        d["early"] = np.where(kn, (e1 | e2).astype(float), np.nan)
        for x in EXITS:
            X, net = exits(s, x)
            d[f"net_{x}"], d[f"x_{x}"] = net, np.where(X >= 0, X + i0, -1)
            d[f"timely_{x}"] = np.where(kn, ((e1 & (abs(X - p1 - 1) <= 6)) | (e2 & (abs(X - p2 - 1) <= 6))).astype(float), np.nan)
        out.append((i0, n, d))
    return out


# ------------------------------------------------------------------ all coins
def states(D: dict, btc: int) -> dict:
    """Market triggers and market states."""
    c25, r1, r7, bar, turn = (np.asarray(D[k], float) for k in ("c25", "r1", "r7", "bar", "turn"))
    out = {}
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore")
        have = np.isfinite(c25)
        br = np.where(have.sum(1) >= 10, (have & (c25 > 0)).sum(1) / np.maximum(have.sum(1), 1), np.nan)
        h1 = np.isfinite(r1)
        rise = np.where(h1.sum(1) >= 20, (h1 & (r1 > 0)).sum(1) / np.maximum(h1.sum(1), 1), np.nan)
        hb = np.isfinite(bar)
        fall = np.where(hb.sum(1) >= 20, (hb & (bar <= math.log(.9))).sum(1) / np.maximum(hb.sum(1), 1), 0.)
        wide = lambda x: np.broadcast_to(np.asarray(x)[:, None], c25.shape)                 # noqa: E731
        out["BRHI"], out["BRLO"] = wide(br >= .5), wide(br < .5)
        if len(br):
            out["BRHI"], out["BRLO"] = wide(np.nan_to_num(br) >= .5), wide(~(np.nan_to_num(br) >= .5))
        out["BTCUP"], out["BTCDN"] = wide((c25[:, btc] > 0) & (r7[:, btc] > 0)), wide(c25[:, btc] < 0)
        out["STR7"] = r7 > np.nanmedian(r7, 1)[:, None]
        m1, b1 = np.nanmedian(r1, 1)[:, None], r1[:, [btc]]
        out["IND1"] = (r1 > m1) & (r1 > b1)
        mt = np.nanmedian(turn, 1)[:, None]
        out["THIN"], out["LIQ"] = turn < mt, turn >= mt
        out["CRASH"] = wide(fall >= .5) & hb
        was = np.r_[np.full(6, np.nan), rise[:-6]] if len(rise) > 6 else np.full(len(rise), np.nan)
        out["RECOV"] = wide((was < .5) & (rise >= .6)) & (r1 > 0) & (np.asarray(D["top12"]) > 0)
        out["INDEP"] = (np.asarray(D["smooth"]) > 0) & (r1 > 0) & (r1 > b1) & ((b1 <= 0) | wide(br < .5))
    return out


def first(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    y[1:] &= ~x[:-1]
    return y


def recent(x: np.ndarray, back: int = 18) -> np.ndarray:
    """Did it fire on one of the previous 18 bars (the current one excluded)."""
    s = np.cumsum(np.vstack([np.zeros((1, x.shape[1]), int), x.astype(int)]), 0)
    i = np.arange(len(x))
    return s[i] - s[np.maximum(i - back, 0)] > 0


def pick(S: np.ndarray, stop: np.ndarray, turn: np.ndarray, a: int = 0) -> list:
    """At most 2 signals a UTC day, the more liquid coin first inside a bar, one position per coin."""
    j, c = np.nonzero(S[a:])
    j = j + a
    k = np.lexsort((-np.nan_to_num(turn[j, c]), j))
    free, out, day, used = [0] * S.shape[1], [], -1, 0
    for u, v, x in zip(j[k].tolist(), c[k].tolist(), stop[j[k], c[k]].tolist()):
        if u // BPD != day:
            day, used = u // BPD, 0
        if used < CAP and u >= free[v] and x > u:
            out.append((u, v))
            free[v] = x
            used += 1
    return out


def bar_mean(V: np.ndarray) -> np.ndarray:
    k = np.isfinite(V)
    return np.where(k, V, 0).sum(1) / np.maximum(k.sum(1), 1)


def minus(V: np.ndarray, m: np.ndarray, picks: list) -> np.ndarray:
    j, c = np.array(picks).T
    return V[j, c] - m[j]


def folder() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "rule_mix"
    d.mkdir(exist_ok=True)
    return d


def build(w: str, world: int, coins=None, tag: str = "") -> None:
    end = WINDOWS[w][0]
    W = coins or json.loads((HERE.parent / "files/watchlist.json").read_text(encoding="utf-8"))
    n = (ms(end) - ms(START)) // P.BAR_MS
    D = {k: np.zeros((n, len(W)), bool) for k in (*OWN_TRIG, *OWN_STATE)}
    D |= {k: np.full((n, len(W)), np.nan, np.float32) for k in (*RAW, "early", *(f"{a}_{x}" for a in ("net", "timely") for x in EXITS))}
    D |= {f"x_{x}": np.full((n, len(W)), -1, np.int32) for x in EXITS}
    with Pool(2) as p:
        for c, parts in enumerate(p.imap(_coin, [(s, end, world) for s in W], 2)):
            for i0, m, d in parts:
                for k, v in d.items():
                    D[k][i0:i0 + m, c] = v
    np.savez(folder() / f"{w}_{world}{tag}.npz", coins=np.array(W), **D)
    print("built", w, world, tag, (n, len(W)), {x: int(D[x].sum()) for x in ("P6", "HIGH5", "QUIET", "FNEG")})


# ------------------------------------------------------------------ judging a combination
class World:
    def __init__(self, w: str, world: int, tag: str = ""):
        with np.load(folder() / f"{w}_{world}{tag}.npz") as z:
            D = {k: z[k] for k in z.files}
        years = WINDOWS[w][1]
        self.a = int((ms(f"{years[0]}-01-01") - ms(START)) // P.BAR_MS)
        n = len(D["early"])
        t = (ms(START) + np.arange(n, dtype=np.int64) * P.BAR_MS).astype("datetime64[ms]")
        self.month, self.year = t.astype("datetime64[M]").astype(int), t.astype("datetime64[Y]").astype(int) + 1970
        self.days = (n - self.a) / BPD
        S = states(D, D["coins"].tolist().index("BTCUSDT"))
        fine = np.isfinite(D["net_B"])
        self.trig = {k: first(np.asarray(D[k] if k in D else S[k], bool)) & fine for k in TRIG}
        self.state = {k: np.asarray(D[k] if k in D else S[k], bool) for k in STATE}
        self.ago = {k: recent(v) for k, v in self.trig.items()}
        self.turn, self.coins = D["turn"], D["coins"].tolist()
        self.V = {k: D[k] for k in D if k[:3] in ("net", "tim", "ear")}
        self.stop = {x: D[f"x_{x}"] for x in EXITS}
        self.m = {k: bar_mean(v) for k, v in self.V.items()}
        self.time = t

    def signal(self, name: str) -> np.ndarray:
        trig, how, conf = name.split("|")[:3]
        S = self.trig[trig]
        for f in how.split("+") if how else ():
            S = S & self.state[f]
        return S & self.ago[conf] if conf else S

    def picks(self, name: str, S=None) -> list:
        x = name.split("|")[3]
        return pick(self.signal(name) if S is None else S, self.stop[x], self.turn, self.a)

    def judge(self, name: str, S=None, full: bool = False):
        x, p = name.split("|")[3], self.picks(name, S)
        if len(p) < 20:
            return None
        j, c = np.array(p).T
        net = self.V[f"net_{x}"][j, c].astype(float)
        dm, de = minus(self.V[f"net_{x}"], self.m[f"net_{x}"], p), 100 * minus(self.V["early"], self.m["early"], p)
        mo, yr = self.month[j], self.year[j]
        r = {"n": len(p), "net": net.mean(), "early": np.nanmean(de), "money": dm.mean(), "ze": zscore(de, mo), "zm": zscore(dm, mo),
             "years": sum(dm[yr == y].mean() > 0 for y in np.unique(yr)), "raw_early": 100 * np.nanmean(self.V["early"][j, c]),
             "timely": 100 * np.nanmean(self.V[f"timely_{x}"][j, c]), "per_day": len(p) / self.days}
        if not full:
            return r
        b = {k: T.draws(np.asarray(v, float), mo) for k, v in (("early", de), ("money", dm), ("net", net))}
        r |= {f"p_{k}": float((v > 0).mean()) for k, v in b.items()} | {f"{k}_80": [round(float(q), 2) for q in np.percentile(v, [10, 90])] for k, v in b.items()}
        days = (self.stop[x][j, c] - j - 1) / BPD
        r |= {"won": float((net > 0).mean()), "median": float(np.median(net)), "days_held": float(days.mean()), "without_best_5": float(np.sort(net)[:-5].mean()),
              "days_without": 1 - len(np.unique(j // BPD)) / self.days,
              "by_year": {int(y): [int((yr == y).sum()), round(float(net[yr == y].mean()), 2), round(float(dm[yr == y].mean()), 2), round(float(np.nanmean(de[yr == y])), 1)] for y in np.unique(yr)},
              "best": [[str(self.time[j[i]])[:16], self.coins[c[i]], round(float(net[i]), 1)] for i in np.argsort(-net)[:5]]}
        return {k: float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v for k, v in r.items()}


def zscore(d, month) -> float:
    k = np.isfinite(d)
    d, (u, i) = np.asarray(d[k], float), np.unique(month[k], return_inverse=True)
    if len(u) < 3:
        return 0.
    m = d.mean()
    se = math.sqrt(((np.bincount(i, d) - m * np.bincount(i)) ** 2).sum()) / len(d)
    return m / se if se > 0 else 0.


def phi(z: float) -> float:
    return .5 * (1 + math.erf(z / math.sqrt(2)))


def entries_grid() -> list:
    """Entry parts of the names: trigger|filters|confirmation."""
    pairs = ["", *STATE, *("+".join(p) for p in combinations(STATE, 2) if set(p) not in OPPOSITE)]
    return [f"{t}|{f}|" for t in TRIG for f in pairs] + [f"{t}||{u}" for t in TRIG for u in TRIG if t != u]


def grid(world: int, w: str = "choose") -> None:
    W, out, names = World(w, world), [], []
    for e in entries_grid():
        S = W.signal(e + "|B")
        if S[W.a:].sum() < 100:
            continue
        for x in EXITS:
            r = W.judge(f"{e}|{x}", S)
            if r:
                names.append(f"{e}|{x}")
                out.append([r[k] for k in KEYS])
    np.savez(folder() / f"grid_{'' if w == 'choose' else w + '_'}{world}.npz", names=np.array(names), v=np.array(out, float))
    print("grid", world, len(names))


# ------------------------------------------------------------------ choice
def qualifies(r: dict, others: list, min_n: int, min_years: int) -> bool:
    return (r["n"] >= min_n and r["net"] > 0 and r["p_early"] >= LEVEL and r["p_money"] >= LEVEL and r["years"] >= min_years
            and all(sum(r[k] > o[k] for o in others) >= 4 for k in ("early", "money")))


def finalists(z: dict, k: int = 3) -> list:
    out, used = [], set()
    for name in sorted(z, key=z.get, reverse=True):
        if name.split("|")[0] not in used and len(out) < k:
            out.append(name)
            used.add(name.split("|")[0])
    return out


def blocked(choice, exists: bool):
    if exists:
        return "the look was already taken"
    if choice is None:
        return "no saved choice"
    return None if choice["finalists"] else "STOP: nothing qualified, 2024-25 stays closed"


def persistence(a: dict, b: dict, k: str = "money", min_n: int = 150, min_m: int = 40) -> dict:
    """Do the combinations that were ahead in the first window stay ahead in the second?"""
    z = [n for n in a if n in b and a[n]["n"] >= min_n and b[n]["n"] >= min_m]
    x, y = (np.array([d[n][k] for n in z]) for d in (a, b))
    top = np.argsort(-x)[:max(len(z) // 20, 1)]
    rank = lambda v: np.argsort(np.argsort(v))                                             # noqa: E731
    return {"n": len(z), "rank_correlation": float(np.corrcoef(rank(x), rank(y))[0, 1]), "top5pct_first": float(x[top].mean()),
            "top5pct_second": float(y[top].mean()), "all_second": float(y.mean())}


def choose() -> dict:
    G = {}
    for w in WORLDS["choose"]:
        with np.load(folder() / f"grid_{w}.npz") as z:
            G[w] = {n: dict(zip(KEYS, v)) for n, v in zip(z["names"].tolist(), z["v"].tolist())}
    for g in G.values():
        for r in g.values():
            r["p_early"], r["p_money"] = phi(r["ze"]), phi(r["zm"])
    nothing = {"early": -math.inf, "money": -math.inf}
    good = {w: {n: r["zm"] for n, r in G[w].items() if qualifies(r, [G[v].get(n, nothing) for v in G if v != w], 150, 4)} for w in G}
    best = {w: max(z.values(), default=0.) for w, z in good.items()}
    F = finalists(good[0])
    W = World("choose", 0)
    show = {n: {k: round(v, 2) for k, v in G[0][n].items()} for n in sorted(good[0], key=good[0].get, reverse=True)[:25]}
    return {"finalists": F, "tried": {w: len(g) for w, g in G.items()}, "qualified": {w: len(z) for w, z in good.items()}, "best_z": best,
            "search_luck_excluded": sum(best[0] > best[w] for w in G if w) >= 4, "best_z_money_any": {w: max(r["zm"] for r in g.values() if r["n"] >= 150) for w, g in G.items()},
            "finalist_detail": {n: W.judge(n, full=True) for n in F}, "finalist_shuffled": {n: [{k: round(G[v].get(n, nothing)[k], 2) for k in ("early", "money")} for v in G if v] for n in F}, "top": show}


def look(names: list, tag: str = "", worlds=WORLDS["look"]) -> dict:
    out = {n: {"shuffled": []} for n in names}
    for w in worlds:
        W = World("look", w, tag)
        for n in names:
            r = W.judge(n, full=True)
            if w == 0:
                out[n]["real"] = r
            else:
                out[n]["shuffled"].append({k: r[k] if r else -math.inf for k in ("n", "early", "money", "net")} if r else {"early": -1e9, "money": -1e9})
    for v in out.values():
        r = v["real"]
        v["verdict"] = "TRIAL" if r and qualifies({**r, "years": 9}, v["shuffled"], 40, 0) else "NOT_PASSED"
    return out


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["build"]:
        build(a[1], int(a[2]))
    elif a[:1] == ["grid"]:
        grid(int(a[1]), *a[2:3])
    elif a[:1] in (["choose"], ["look"]):
        PV.require_clean()
        f = {k: RES / f"RULE_MIX_{k.upper()}.json" for k in ("choose", "look")}
        if a[0] == "choose":
            out = choose()
        else:
            ch = json.loads(f["choose"].read_text(encoding="utf-8")) if f["choose"].exists() else None
            why = blocked(ch, f["look"].exists())
            if why:
                sys.exit(why)
            out = look(ch["finalists"])
        f[a[0]].write_text(json.dumps({"spec": "rules-revision-1225-spec.md", **out, "provenance": PV.block()}, indent=1, default=float), encoding="utf-8")
        print(json.dumps(out, indent=1, default=float))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
