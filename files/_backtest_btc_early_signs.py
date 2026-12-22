"""BTC surge 2026-12-22: market-wide move before BTC, continuation, blocked strong impulse (btc-early-signs-1222-spec.md).

  (from files/) ../pyembed/python.exe -X utf8 _backtest_btc_early_signs.py [--write]
Research only. Reads the 15m price archive on disk, writes docs/audit/results/BTC_EARLY_SIGNS.json with --write.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Projects/claude_crypto_bot")
STORES = [MAIN / "trader/runtime" / d for d in ("history_bh", "history")]
BAR, H4, ALPHA = 900_000, 16, .05 / 3
MED, SHARE, LAG, COINS = .007, .90, .6, 30
T0, T1 = (int(np.datetime64(d, "ms").astype(np.int64)) for d in ("2018-01-01", "2026-01-01"))
N = (T1 - T0) // BAR
K, FLOOR, HOLD, COST, WARM = 2., .012, 96, .002, 400


# ------------------------------------------------------------------ pure parts
def events(c: np.ndarray, btc: np.ndarray) -> np.ndarray:
    """Bars where the market rose over 2 bars and BTC lagged; c = coins x bars closes with nan."""
    r = np.full(c.shape, np.nan, np.float32)
    r[:, 2:] = c[:, 2:] / c[:, :-2] - 1
    b = np.full(len(btc), np.nan)
    b[2:] = btc[2:] / btc[:-2] - 1
    n = np.isfinite(r).sum(0)
    up = (r > 0).sum(0) / np.maximum(n, 1)
    z = np.flatnonzero((n >= COINS) & (up >= SHARE) & np.isfinite(b))
    if not len(z):
        return z
    med = np.nanmedian(r[:, z], axis=0)
    z = z[(med >= MED) & (b[z] <= LAG * med)]
    out, last = [], -10 ** 9
    for i in z:
        if i - last >= H4:
            out.append(i)
            last = i
    return np.array(out, int)


def matched(btc, ev, month, h, k: int = 20):
    """(return over h bars after an event minus its matched bars, month of the event)."""
    n = len(btc)
    r1 = np.r_[0., np.diff(np.log(btc))]
    r2 = np.full(n, np.nan)
    r2[2:] = np.log(btc[2:] / btc[:-2])
    s = np.r_[0., np.cumsum(np.nan_to_num(r1) ** 2)]
    sd = np.full(n, np.nan)
    sd[96:] = np.sqrt((s[97:] - s[1:-96]) / 96)
    f = np.full(n, np.nan)
    f[:-h] = btc[h:] / btc[:-h] - 1
    near = np.zeros(n + 1)
    for e in ev:
        near[max(0, e - H4)] += 1
        near[min(n, e + H4 + 1)] -= 1
    free = (np.cumsum(near)[:n] == 0) & np.isfinite(r2 + sd + f)
    d, m = [], []
    for e in ev:
        if not np.isfinite(r2[e] + sd[e] + f[e]):
            continue
        q = np.flatnonzero(free & (month == month[e]))
        if len(q) < 10 * k:
            continue
        dist = ((r2[q] - r2[e]) / sd[e]) ** 2 + (np.log(sd[q] / sd[e]) * 4) ** 2
        d.append(f[e] - f[q[np.argpartition(dist, k)[:k]]].mean())
        m.append(month[e])
    return np.array(d), np.array(m)


def _sums(v, m, u, i):
    return np.bincount(i, v, len(u)), np.bincount(i, minlength=len(u)).astype(float)


def interval(v, m, v2=None, m2=None, boot=20_000, seed=7) -> dict:
    """Mean of v (minus mean of v2), whole months resampled."""
    u, i = np.unique(m if m2 is None else np.r_[m, m2], return_inverse=True)
    w = np.random.default_rng(seed).integers(0, len(u), (boot, len(u)))
    S, C = _sums(v, m, u, i[:len(v)])
    x, mean = S[w].sum(1) / np.maximum(C[w].sum(1), 1), float(v.mean())
    if v2 is not None:
        S, C = _sums(v2, m2, u, i[len(v):])
        x, mean = x - S[w].sum(1) / np.maximum(C[w].sum(1), 1), mean - float(v2.mean())
    lo, hi = np.percentile(x, [50 * ALPHA, 100 - 50 * ALPHA])
    return {"mean": mean, "lo": float(lo), "hi": float(hi), "n": int(len(v)), "months": int(len(u))}


def features(o, h, lo, c, v) -> dict:
    """The indicators read by the impulse and surge rules, equal to indicators.compute_features (tested)."""
    import config
    from scipy.ndimage import minimum_filter1d
    from scipy.signal import lfilter

    def smooth(x, a, first):
        return lfilter([a], [1, a - 1], x, zi=[(1 - a) * first])[0]

    def ema(x, n):
        a = 2 / (n + 1)
        return np.r_[x[0], smooth(x[1:], a, x[0])]

    def wilder(x, n):                                             # x[0] belongs to bar 1; seeded with the mean of the first n
        return np.r_[np.full(n, np.nan), x[:n].mean(), smooth(x[n:], 1 / n, x[:n].mean())]

    fast, macd = ema(c, config.EMA_FAST), ema(c, 12) - ema(c, 26)
    d, k, n = np.diff(c), config.SLOPE_LOOKBACK, config.VOL_LOOKBACK
    up, down = wilder(np.maximum(d, 0), config.RSI_PERIOD), wilder(np.maximum(-d, 0), config.RSI_PERIOD)
    with np.errstate(all="ignore"):
        rsi = np.where(down > 0, 100 - 100 / (1 + up / down), 100.)
        mean = np.r_[np.full(n - 1, np.nan), np.lib.stride_tricks.sliding_window_view(v, n).mean(1)]
        low = minimum_filter1d(lo, 96, origin=47)
        low[:95] = np.nan
        tr = np.maximum(h[1:], c[:-1]) - np.minimum(lo[1:], c[:-1])
        return {"open": o, "close": c, "ema_fast": fast, "ema_slow": ema(c, config.EMA_SLOW), "rsi": rsi, "atr": wilder(tr, config.ATR_PERIOD),
                "slope": np.r_[np.full(k, np.nan), (fast[k:] / fast[:-k] - 1) * 100], "vol_x": np.where(mean > 0, v / mean, np.nan),
                "macd_hist": macd - ema(macd, 9), "daily_range_pct": (c / low - 1) * 100}


def trail(c, atr, e) -> int:
    """Bar of the exit by the bot's trail on closes; the last bar when it never breaks."""
    stop = c[e] - max(K * atr[e], FLOOR * c[e])
    for j in range(e + 1, min(len(c), e + HOLD + 1)):
        if c[j] < stop:
            return j
        stop = max(stop, c[j] - max(K * atr[j], FLOOR * c[j]))
    return min(len(c) - 1, e + HOLD)


# ------------------------------------------------------------------ data
def load(sym):
    x = {k: np.full(N, np.nan) for k in "ohlcv"}
    for d in STORES:
        f = d / f"{sym}_15m.npz"
        if f.exists():
            with np.load(f) as z:
                i = (z["t"] - T0) // BAR
                k = (i >= 0) & (i < N)
                for a in "ohlcv":
                    x[a][i[k]] = z[a][k]
    return x


def coin(sym):
    """(closes, [(bar, surge, rsi, exit bar, net return)]) of the bars where the bot's impulse rule fires."""
    import strategy
    x = load(sym)
    out, ok = [], np.isfinite(x["c"]) & (x["v"] >= 0)
    e = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
    for a, b in zip(e[::2], e[1::2]):
        if b - a < 2 * WARM:
            continue
        f = features(*(x[k][a:b] for k in "ohlcv"))
        c = f["close"]
        for i in np.flatnonzero((c[3:] / c[2:-1] >= 1.01) & (c[3:] / c[:-3] >= 1.01)) + 3:      # looser than the rule: speed only
            if WARM <= i < len(c) - 1 and strategy.check_impulse_conditions(f, i)[0]:
                j = trail(c, f["atr"], i)
                out.append((a + i, bool(strategy.check_trend_surge_conditions(f, i)[0]), float(f["rsi"][i]), a + j, c[j] / c[i] - 1 - COST))
    return x["c"].astype(np.float32), out


def study() -> dict:
    w = json.loads((MAIN / "files/watchlist.json").read_text(encoding="utf-8"))
    w = w if isinstance(w, list) else list(w.values())[0]
    with Pool(4) as p:
        z = p.map(coin, w, 1)
    c = np.stack([q[0] for q in z])
    ib = w.index("BTCUSDT")
    btc = load("BTCUSDT")["c"]
    k = np.flatnonzero(np.isfinite(btc))
    btc = np.interp(np.arange(N), k, btc[k])                          # exchange outages only
    month = (T0 + np.arange(N) * BAR).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    ev = events(np.delete(c, ib, 0), btc)
    q1 = {f"{h // 4}h": interval(*matched(btc, ev, month, h)) for h in (4, H4, 96)}
    r1h = np.r_[np.zeros(4), btc[4:] / btc[:-4] - 1]                    # surges: first bar of a +2% hour, 4 h apart
    s, last = [], -10 ** 9
    for i in np.flatnonzero(r1h >= .02):
        if i - last >= H4:
            s.append(i)
        last = i
    s = np.array(s)
    is_ev = np.zeros(N + 1)
    is_ev[ev + 1] = 1
    cum = np.cumsum(is_ev)
    before = [cum[i - 3] - cum[i - 7] > 0 for i in s]                   # event in the hour before the +2% hour began
    base = (cum[4:N] - cum[:N - 4] > 0).mean()
    ahead = np.array([(btc[e + 1:e + H4 + 1].max() / btc[e] - 1) if e + H4 < N else np.nan for e in ev])
    allmax = np.lib.stride_tricks.sliding_window_view(btc, H4 + 1)
    q1.update(events=int(len(ev)), per_year=np.bincount((month[ev] // 12) + 1970 - 2018, minlength=8).tolist(), surges=int(len(s)),
              surges_with_event_before=float(np.mean(before)), ordinary_hours_with_event=float(base),
              event_then_2pct_in_4h=float(np.nanmean(ahead >= .02)), any_bar_then_2pct_in_4h=float((allmax[:, 1:].max(1) / allmax[:, 0] - 1 >= .02).mean()),
              verdict="SIGN" if q1["4h"]["lo"] > 0 else "NOT_SHOWN")
    lr = np.full(c.shape, np.nan, np.float32)
    lr[:, 1:] = c[:, 1:] / c[:, :-1] - 1
    level = np.cumsum(np.log1p(np.nan_to_num(np.nanmean(lr, 0))))
    drift = np.r_[0., np.diff(np.log(btc))]
    dm = {m: drift[month == m].mean() for m in np.unique(month)}
    b = [(i, j, r) for i, _, _, j, r in z[ib][1]]
    v = np.array([r - (j - i) * dm[month[i]] for i, j, r in b])
    q2 = {**interval(v, month[[i for i, *_ in b]]), "net": float(np.mean([r for *_, r in b])), "win": float(np.mean([r > 0 for *_, r in b])),
          "median": float(np.median([r for *_, r in b])),
          "top_max_24h": float(np.median([btc[i:i + 97].max() / btc[i] - 1 for i, *_ in b]))}
    q2["verdict"] = "CONTINUES" if q2["lo"] > 0 else "NOT_SHOWN"
    t = [(i, su, rs, r - float(np.expm1(level[j] - level[i])), r) for q in z for i, su, rs, j, r in q[1]]
    g = {"A": [x for x in t if x[1] and x[2] > 72], "B": [x for x in t if not x[1]], "B_rsi_above_72": [x for x in t if not x[1] and x[2] > 72],
         "surge_rsi_to_72": [x for x in t if x[1] and x[2] <= 72]}
    V = {n: (np.array([x[3] for x in y]), month[[x[0] for x in y]]) for n, y in g.items()}
    q3 = {n: {**interval(*V[n]), "net": float(np.mean([x[4] for x in g[n]]))} for n in g}
    q3["A_minus_B"] = interval(*V["A"], *V["B"])
    y = V["A"][1] // 12 + 1970
    q3["A_by_year"] = {int(u): [int((y == u).sum()), round(100 * float(V["A"][0][y == u].mean()), 2)] for u in np.unique(y)}
    q3["verdict"] = "FIX_SUPPORTED" if q3["A_minus_B"]["lo"] > -.001 and q3["A"]["mean"] > 0 else "FIX_NOT_SUPPORTED"
    return {"window": ["2018-01-01", "2025-12-31"], "coins": len(w), "Q1": q1, "Q2": q2, "Q3": q3}


if __name__ == "__main__":
    r = json.loads(json.dumps(study()))
    print(json.dumps(r, indent=1))
    f = HERE.parent / "docs/audit/results/BTC_EARLY_SIGNS.json"
    if "--write" in sys.argv:
        f.write_text(json.dumps({"spec": "btc-early-signs-1222-spec.md", **r}, indent=1), encoding="utf-8")
    elif f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        old.pop("spec")
        print("reproduced" if old == r else "DIFFERENT FROM THE SAVED RUN")
