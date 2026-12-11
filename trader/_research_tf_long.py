"""TA on 1d / 1w / 1M: costs vs move, break-even hit rate, lag-1 autocorrelation, power (ta-long-timeframes-1211-spec.md).

Descriptive measurement, not a hypothesis test: no strategy returns, no alpha spent. Report:
docs/reports/2026-12-11-ta-long-timeframes.md. Data: Binance spot 15m, runtime/history_bh (2017-11..2022-12) +
runtime/history (2023..); the window ends 2025-12-31, the 2026 test window is never read.

  (from trader/) ../pyembed/python.exe -I _research_tf_long.py . ../docs/audit/results/TF_LONG_DESCRIPTIVE.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

END_MS = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
DAY_MS = 86400000
BAD_SUFFIX = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")
MIN_BARS_PER_DAY = 90
MIN_PAIR_BARS = 96 * 60
MIN_PERIODS = {"1d": 365, "1w": 52, "1M": 24}
DAYS_PER_PERIOD = {"1d": 1.0, "1w": 7.0, "1M": 30.4}
FEE_PCT = 0.10                                                     # spot taker, per side
SPREAD_BP = {"BTC/ETH": 0.01, "rank 3-20": 0.6, "rank 21-100": 3.3, "rank 101+": 11.4}
BUCKETS = tuple(SPREAD_BP)
Z_POWER = 2.8                                                      # alpha .05 two-sided + power .80


# ------------------------------------------------------------------ pure functions
def daily_from_15m(t, c, v, end_ms: int = END_MS) -> dict:
    """Close of the last 15m bar of each UTC day, days with >= MIN_BARS_PER_DAY bars only; quote volume per day."""
    t = np.asarray(t, dtype=np.int64); c = np.asarray(c, float); v = np.asarray(v, float)
    o = np.argsort(t, kind="stable"); t, c, v = t[o], c[o], v[o]
    u = np.r_[True, t[1:] != t[:-1]] if len(t) else np.zeros(0, bool)
    t, c, v = t[u], c[u], v[u]
    m = (t < end_ms) & (c > 0); t, c, v = t[m], c[m], v[m]
    if not len(t):
        return {"d": np.zeros(0, np.int64), "c": np.zeros(0), "qv": np.zeros(0)}
    day = t // DAY_MS
    ud, idx, cnt = np.unique(day, return_index=True, return_counts=True)
    last = np.r_[idx[1:] - 1, len(t) - 1]
    qv = np.add.reduceat(c * v, idx)
    ok = cnt >= MIN_BARS_PER_DAY
    return {"d": ud[ok], "c": c[last][ok], "qv": qv[ok]}


def period_returns(d, c, tf: str):
    """Simple returns between consecutive COMPLETE periods. d = epoch day numbers, c = daily closes.
    1w = Monday..Sunday (epoch day 0 is a Thursday), 1M = calendar month. Returns (r, period_id)."""
    d = np.asarray(d, dtype=np.int64); c = np.asarray(c, float)
    if tf == "1d":
        g = d
    elif tf == "1w":
        g = (d + 3) // 7
    elif tf == "1M":
        g = d.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    else:
        raise ValueError(tf)
    if len(g) < 2:
        return np.zeros(0), np.zeros(0, np.int64)
    ug, idx, cnt = np.unique(g, return_index=True, return_counts=True)
    last = np.r_[idx[1:] - 1, len(d) - 1]
    if tf == "1d":
        full = np.ones(len(ug), bool)
    elif tf == "1w":
        full = cnt == 7
    else:
        ms = ug.astype("datetime64[M]")
        ndays = ((ms + 1).astype("datetime64[D]") - ms.astype("datetime64[D]")).astype(int)
        full = cnt == ndays
    gc = c[last]
    r = gc[1:] / gc[:-1] - 1
    ok = (np.diff(ug) == 1) & full[1:] & full[:-1]
    return r[ok], ug[1:][ok]


def round_trip_pct(bucket: str) -> float:
    return 2 * (FEE_PCT + SPREAD_BP[bucket] / 100)


def cost_share(rt_pct: float, mean_abs_move_pct: float) -> float:
    return rt_pct / mean_abs_move_pct


def breakeven_hit_rate(share: float) -> float:
    """Hit rate at which a bet that flips every bar (win +E|r|, lose -E|r|) covers a round trip of share*E|r|."""
    return 0.5 + share / 2


def lag1_ac(r, g):
    """Correlation of consecutive periods only (adjacent period ids)."""
    r = np.asarray(r, float); g = np.asarray(g)
    cons = np.diff(g) == 1
    a = r[:-1][cons]; b = r[1:][cons]
    if len(a) <= 10 or np.std(a) == 0 or np.std(b) == 0:
        return None, len(a)
    return float(np.corrcoef(a, b)[0, 1]), len(a)


def mde_pct_per_day(sd_pct: float, n: int, tf: str) -> float:
    return Z_POWER * sd_pct / np.sqrt(n) / DAYS_PER_PERIOD[tf]


def years_needed(sd_pct: float, delta_pct_day: float, tf: str) -> float:
    dpp = DAYS_PER_PERIOD[tf]
    n = (Z_POWER * sd_pct / (delta_pct_day * dpp)) ** 2
    return n * dpp / 365


def liquidity_bucket(sym: str, rank: int) -> str:
    if sym in ("BTCUSDT", "ETHUSDT"):
        return "BTC/ETH"
    return "rank 3-20" if rank <= 20 else ("rank 21-100" if rank <= 100 else "rank 101+")


# ------------------------------------------------------------------ run
def load_daily(trader_dir: Path) -> dict:
    sys.path.insert(0, str(trader_dir))
    import trading_universe as TU
    files = {}
    for sub in ("history_bh", "history"):
        for p in glob.glob(str(trader_dir / "runtime" / sub / "*_15m.npz")):
            files.setdefault(os.path.basename(p)[:-8], []).append(p)
    out = {}
    for s, ps in files.items():
        if not s.endswith("USDT") or s.endswith(BAD_SUFFIX) or s[:-4] in TU.STABLE_BASES:
            continue
        zs = [np.load(p, allow_pickle=False) for p in ps]
        t = np.concatenate([z["t"] for z in zs]); c = np.concatenate([z["c"] for z in zs]); v = np.concatenate([z["v"] for z in zs])
        if int(((t < END_MS) & (c > 0)).sum()) < MIN_PAIR_BARS:
            continue
        x = daily_from_15m(t, c, v)
        if len(x["d"]):
            out[s] = x
    return out


def measure(daily: dict) -> dict:
    med = {s: float(np.median(x["qv"])) for s, x in daily.items()}
    rank = {s: i + 1 for i, s in enumerate(sorted(med, key=lambda k: -med[k]))}
    out = {}
    for tf in ("1d", "1w", "1M"):
        per = {}
        for s, x in daily.items():
            r, g = period_returns(x["d"], x["c"], tf)
            if len(r) >= MIN_PERIODS[tf]:
                per[s] = (r * 100, g)
        res = {}
        for b in BUCKETS:
            syms = [s for s in per if liquidity_bucket(s, rank[s]) == b]
            if not syms:
                continue
            rt = round_trip_pct(b)
            mabs = np.array([np.mean(np.abs(per[s][0])) for s in syms])
            sd = np.array([np.std(per[s][0]) for s in syms])
            npp = [len(per[s][0]) for s in syms]
            ac = np.array([a for a in (lag1_ac(*per[s])[0] for s in syms) if a is not None])
            cs = cost_share(rt, float(np.median(mabs)))
            res[b] = {"pairs": len(syms), "median_periods_per_pair": int(np.median(npp)),
                      "median_abs_move_pct": round(float(np.median(mabs)), 2), "round_trip_pct": round(rt, 3),
                      "cost_share_of_move_pct": round(100 * cs, 1),
                      "breakeven_hit_rate_pct": round(100 * breakeven_hit_rate(cs), 1),
                      "lag1_ac_median": round(float(np.median(ac)), 3), "lag1_ac_share_pos": round(float(np.mean(ac > 0)), 2),
                      "median_sd_pct": round(float(np.median(sd)), 2)}
        for s in ("BTCUSDT", "ETHUSDT"):
            r, g = per[s]
            acv, na = lag1_ac(r, g)
            sdv = float(np.std(r))
            res[s] = {"n_periods": len(r), "sd_pct": round(sdv, 2), "lag1_ac": round(acv, 3),
                      "ac_2se": round(2 / np.sqrt(na), 3), "mde_pct_per_day": round(mde_pct_per_day(sdv, len(r), tf), 3),
                      "years_needed_for_0.05pct_day": round(years_needed(sdv, 0.05, tf), 1),
                      "years_needed_for_0.10pct_day": round(years_needed(sdv, 0.10, tf), 1)}
        out[tf] = res
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    trader_dir = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent
    out = measure(load_daily(trader_dir))
    txt = json.dumps(out, ensure_ascii=False, indent=1)
    print(txt)
    if len(argv) > 1:
        Path(argv[1]).write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
