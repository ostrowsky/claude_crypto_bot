"""The frozen P6 rule, its labels and its controls (p6-new-data-1218-spec.md sections 2-4, 8).

  to_4h / split / prepare   15m -> 4h bars, contiguous segments, indicators and the causal swing low
  setups / entries          watch -> confirmation 3 bars later -> signal (index of the fill bar)
  exit_from                 4-ATR trail with an 85% lock, or the first close of the sale zone; fill at the next open
  rises / labels / grade    hindsight rises; "early" = inside the first third
  draws / need              controls fixed by a hash; sample size from the stage-0 effect
Decisions read closed bars only. Research and the paper journal use the same functions. No network, no order.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BAR_MS = 4 * 3600 * 1000
BPD = 6
COST = 0.0015
KEEP = (1 - COST) / (1 + COST)
MIN_QUARTERS = 12
SD_LO, SD_HI, SD_DAYS = 0.01, 0.12, 60
REV, MIN_BARS, GAIN, GAIN_SD = 2.5, 24, math.log(1.08), 4.0
N_DRAWS, DRAW_LO, DRAW_HI = 5, 42, 360
FIELDS = ("o", "h", "l", "c", "q")
# pegged, wrapped and gold tokens on top of trading_universe.STABLE_BASES
NOT_COINS = frozenset("PAXG XAUT XAUM WBTC WBETH BTCST BNSOL USDS USDSB U USDQ USDG USD0 AUDF".split())


# ------------------------------------------------------------------ bars
def to_4h(t, o, h, l, c, q) -> dict:
    g = np.asarray(t, np.int64) // BAR_MS
    if not len(g):
        return {"t": g, **{k: np.zeros(0) for k in FIELDS}}
    a = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    b = np.r_[a[1:], len(g)]
    ok = b - a >= MIN_QUARTERS
    return {"t": g[a][ok] * BAR_MS, "o": o[a][ok], "h": np.maximum.reduceat(h, a)[ok], "l": np.minimum.reduceat(l, a)[ok],
            "c": c[b - 1][ok], "q": np.add.reduceat(q, a)[ok]}


def split(b: dict) -> list:
    cut = np.flatnonzero(np.diff(b["t"]) != BAR_MS) + 1
    return [{k: v[i] for k, v in b.items()} for i in np.split(np.arange(len(b["t"])), cut) if len(i)]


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


# ------------------------------------------------------------------ entry
def _prior(c, n, fn, shift=0) -> np.ndarray:
    """fn over the n closes that end `shift` + 1 bars before j."""
    out = np.full(len(c), np.nan)
    if len(c) > n + shift:
        out[n + shift:] = fn(win(c[:len(c) - 1 - shift], n), axis=1)
    return out


def _first(x) -> np.ndarray:
    return x & ~np.r_[False, x[:-1]]


def setups(s: dict):
    """(quiet setup completed by its next bar, turn / base setup), both known at the close of bar j."""
    c, l, sd = s["c"], s["l"], s["sd"]
    with np.errstate(invalid="ignore", divide="ignore"):
        bottom = np.minimum(_prior(c, 11, np.min), c)
        drop, gain = np.log(_prior(c, 42, np.max, 11) / bottom), np.log(c / bottom)
        higher = np.r_[False, l[1:] > l[:-1]]
        up = higher & (c > _prior(c, 3, np.max))
        quiet = _first(up & (sd <= .03) & (drop >= 3 * sd) & (gain >= .25 * sd) & (gain <= 1.5 * sd))
        hi12 = _prior(c, 12, np.max)
        turn = (drop >= 2.5 * sd) & (gain >= .4 * sd) & (gain <= 1.25 * sd)
        base = (c > hi12) & (np.log(hi12 / _prior(c, 12, np.min)) <= 1.5 * sd)
        extra = _first(up & (turn | base) & (gain <= 1.5 * sd))
    q = np.zeros(len(c), bool)
    q[1:] = quiet[:-1] & higher[1:] & (c[1:] > c[:-1]) & np.isfinite(sd[1:])
    return q, extra


def entries(s: dict) -> dict:
    """Fill-bar indices of watches, signals and expired watches. Bar i needs only its open."""
    q, x = setups(s)
    c, l, n = s["c"], s["l"], len(s["c"])
    out = {"watch": [], "signal": [], "expired": []}
    free = 0
    for j in np.flatnonzero(q | x):
        i = int(j) + 1
        if i < free or i >= n or not np.isfinite(s["sd"][j]):
            continue
        out["watch"].append(i)
        e = exit_from(s, i, zone=False)["x"]
        free = n if e < 0 else max(e + 1, i + 6)
        k = i + 3
        if k < n:
            above = c[i:k] > s["o"][i]
            out["signal" if above[-1] and above.sum() >= 2 and l[k - 1] > l[k - 3] else "expired"].append(k)
    return out


# ------------------------------------------------------------------ exit
def exit_from(s: dict, e: int, zone: bool = True) -> dict:
    """Buy at the open of bar e. x = fill bar of the sale, -1 when the trade is still open at the segment's end."""
    c, atr, sd, o, n = s["c"], s["atr"], s["sd"], s["o"], len(s["c"])
    px = float(o[e])
    pk, fl = px, px - 4 * float(atr[e - 1])
    arm = px * max(1.08, math.exp(4 * float(sd[e - 1])))
    be = px / KEEP
    for j in range(e, n - 1):
        x = float(c[j])
        if x > pk:
            pk = x
        fl = max(fl, pk - 4 * float(atr[j]))
        if pk >= arm:
            fl = max(fl, px + .85 * (pk - px))
        why = "trail" if x < fl else None
        if why is None and zone and x > be:
            a = int(s["low"][j])
            if 0 <= a < e and j - a >= MIN_BARS:
                lo, hi = float(c[a]), float(c[s["high"][j]])
                g = math.log(hi / lo)
                if g >= max(GAIN, GAIN_SD * float(sd[a])) and lo <= px <= lo * math.exp(g / 3) and x >= lo + .8 * (hi - lo):
                    why = "zone"
        if why:
            return {"x": j + 1, "why": why, "net": float(o[j + 1]) / px * KEEP - 1}
    return {"x": -1, "why": "end", "net": float("nan"), "last": float(c[-1]) / px * KEEP - 1}


# ------------------------------------------------------------------ labels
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


def grade(s: dict, lab: dict, e: int, tr: dict) -> dict:
    """The fill at bar e, judged in hindsight. ahead = ln(peak close / buy) of the rise when the entry is early."""
    if not lab["first"] < e <= lab["known"]:
        return {"known": False, "early": False, "full": False, "ahead": float("nan")}
    k = lab["look"].get(e)
    if k is None:
        return {"known": True, "early": False, "full": False, "ahead": 0.0}
    r, c, px = lab["rises"][k], s["c"], float(s["o"][e])
    lo, hi = float(c[r["t0"]]), float(c[r["t1"]])
    early = lo <= px <= lo * (hi / lo) ** (1 / 3)
    full = bool(early and tr["x"] >= 0 and abs(tr["x"] - r["t1"] - 1) <= 6 and s["o"][tr["x"]] >= lo + .8 * (hi - lo)
                and tr["net"] > 0)
    return {"known": True, "early": bool(early), "full": full, "ahead": math.log(hi / px) if early else 0.0}


# ------------------------------------------------------------------ controls and power
def _seed(*a) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, ("P6-1218",) + a)).encode()).digest()[:8], "big")


def draws(coin: str, t_ms: int) -> list:
    return [int(x) for x in np.random.default_rng(_seed(coin, int(t_ms))).integers(DRAW_LO, DRAW_HI + 1, N_DRAWS)]


def liquid(s: dict, e: int, min_turn: float) -> bool:
    """Mean daily turnover of the 30 days before fill bar e."""
    return min_turn <= 0 or float(s["q"][max(0, e - 180):e].sum()) / 30 >= min_turn


def table(coin: str, b: dict, end_ms: int, min_turn: float = 0.) -> list:
    """One row per signal of one coin: the trade, its hindsight grade and the mean of its delayed controls."""
    rows = []
    for g in split(b):
        if len(g["t"]) < SD_DAYS * BPD + BPD:
            continue
        s = prepare(g)
        lab, n, live = labels(s), len(s["c"]), end_ms - g["t"][-1] < 86_400_000

        def trade(e):
            r = exit_from(s, e)
            if r["x"] < 0:
                r = {"x": -1, "why": "open", "net": float("nan")} if live else {"x": -1, "why": "cut", "net": r["last"]}
            return r, grade(s, lab, e, r)
        for e in entries(s)["signal"]:
            if not liquid(s, e, min_turn):
                continue
            r, d = trade(e)
            t = int(g["t"][e])
            ctl = [trade(e + k) for k in draws(coin, t) if e + k < n and liquid(s, e + k, min_turn)]
            kn = [y for _, y in ctl if y["known"]]
            nt = [x["net"] for x, _ in ctl if x["net"] == x["net"]]
            rows.append({"coin": coin, "t": t, "px": float(s["o"][e]), "sd": float(s["sd"][e - 1]),
                         "turnover": float(s["q"][max(0, e - 180):e].sum()) / 30, "net": r["net"], "why": r["why"],
                         "days": ((r["x"] if r["x"] > 0 else n) - e) / BPD, **d,
                         "c_net": float(np.mean(nt)) if nt else float("nan"),
                         "c_early": float(np.mean([y["early"] for y in kn])) if kn else float("nan"),
                         "c_full": float(np.mean([y["full"] for y in kn])) if kn else float("nan")})
    return rows


def months(t) -> np.ndarray:
    return np.asarray(t, np.int64).astype("datetime64[ms]").astype("datetime64[M]").astype(int)


def pool_rows(coin: str, b: dict, end_ms: int, per_month: int = 60, min_turn: float = 0.) -> list:
    """Random fill bars of one coin, at most `per_month` a month, chosen by a hash: candidates for the month control."""
    out = []
    for g in split(b):
        if len(g["t"]) < SD_DAYS * BPD + BPD:
            continue
        s = prepare(g)
        lab, n, live = labels(s), len(s["c"]), end_ms - g["t"][-1] < 86_400_000
        ok = np.flatnonzero(np.isfinite(s["sd"][:-1])) + 1
        if min_turn > 0:
            ok = ok[[liquid(s, int(e), min_turn) for e in ok]] if len(ok) else ok
        m = months(g["t"][ok])
        for k in np.unique(m):
            x = ok[m == k]
            z = np.random.default_rng(_seed("pool", coin, int(k)))
            for e in np.sort(z.choice(x, min(per_month, len(x)), replace=False)):
                r = exit_from(s, int(e))
                net = r["net"] if r["x"] >= 0 else float("nan") if live else r["last"]
                d = grade(s, lab, int(e), {"x": r["x"], "net": net})
                out.append((coin, int(g["t"][e]), net, float(d["early"]) if d["known"] else float("nan"), float(s["sd"][e - 1])))
    return out


def make_pool(rows: list) -> dict:
    """Pool sorted by month; only bars with a known label, so that an open rise cannot leak in as a miss."""
    rows = sorted((r for r in rows if r[3] == r[3]), key=lambda r: (int(months([r[1]])[0]), r[0], r[1]))
    c = list(zip(*rows)) if rows else [[]] * 5
    p = {"coin": np.array(c[0]), "t": np.array(c[1], np.int64), "net": np.array(c[2], float), "early": np.array(c[3], float),
         "sd": np.array(c[4], float)}
    p["month"] = months(p["t"])
    return p


def month_pool(bars: dict, end_ms: int) -> dict:
    return make_pool([r for c in sorted(bars) for r in pool_rows(c, bars[c], end_ms)])


def month_draws(coin: str, t_ms: int, pool: dict) -> list:
    a, b = np.searchsorted(pool["month"], months([t_ms])[0] + np.array([0, 1]))
    if b - a < 100:
        return []
    z, out = np.random.default_rng(_seed("month", coin, int(t_ms))), []
    for k in z.integers(a, b, 50):
        if pool["coin"][k] != coin and int(k) not in out:
            out.append(int(k))
            if len(out) == N_DRAWS:
                break
    return out


def add_month_control(rows: list, pool: dict) -> None:
    for r in rows:
        k = month_draws(r["coin"], r["t"], pool)
        n = pool["net"][k]
        r["m_early"] = float(pool["early"][k].mean()) if k else float("nan")
        r["m_net"] = float(n[np.isfinite(n)].mean()) if np.isfinite(n).any() else float("nan")


def summary(rows: list, cluster=None, block: int = 1, alpha: float = .05, control: str = "c") -> dict:
    """Shares, trades and the paired differences against the delayed (c) or the same-month (m) controls; months (or
    `cluster`) are resampled."""
    import n_common as N
    if control == "m":
        rows = [{**r, "c_early": r["m_early"], "c_net": r["m_net"], "c_full": float("nan")} for r in rows]
    a = {k: np.array([r[k] for r in rows]) for k in ("t", "net", "c_net", "known", "early", "c_early", "full", "c_full", "days")}
    o = np.argsort(a["t"], kind="stable")
    a = {k: v[o] for k, v in a.items()}
    m = months(a["t"]) if cluster is None else np.asarray(cluster)[o]
    e = a["known"].astype(bool) & np.isfinite(a["c_early"])
    w = np.isfinite(a["net"].astype(float)) & np.isfinite(a["c_net"])
    de, dn = a["early"][e].astype(float) - a["c_early"][e], a["net"][w] - a["c_net"][w]
    c = dict(alpha=alpha, block=block)
    return {"n": len(rows), "n_early": int(e.sum()), "n_net": int(w.sum()),
            "early": float(a["early"][e].mean()), "c_early": float(a["c_early"][e].mean()),
            "early_diff": N.cluster_ci(de, m[e], **c), "full": float(a["full"][e].mean()), "c_full": float(a["c_full"][e].mean()),
            "net": N.cluster_ci(a["net"][w], m[w], **c), "c_net": float(a["c_net"][w].mean()),
            "net_diff": N.cluster_ci(dn, m[w], **c), "median": float(np.median(a["net"][w])),
            "win": float((a["net"][w] > 0).mean()), "days": float(a["days"][w].mean()), "need": need(de, m[e], alpha)}


def need(diff, cluster, alpha=.05, power=.80) -> dict:
    """Signals needed to show half of the observed difference; design effect = clustered / simple variance."""
    import n_common as N
    d = np.asarray(diff, float)
    _, ix = np.unique(cluster, return_inverse=True)
    e = d - d.mean()
    v_simple, v_clust = d.var(ddof=1) / len(d), (np.bincount(ix, e) ** 2).sum() / len(d) ** 2
    simple, _ = N.required_n(float(d.std(ddof=1)), float(d.mean()) / 2, alpha, power)
    deff = max(1.0, float(v_clust / v_simple))
    return {"simple": simple, "deff": deff, "n": int(math.ceil(simple * deff))}
