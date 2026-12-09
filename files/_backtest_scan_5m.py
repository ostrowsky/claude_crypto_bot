"""5m scanning, stage 1: do the live entry rules fire before a winner's crossing sooner?
Criteria fixed in docs/specs/features/scan-5m-detection-1119-spec.md before the run.

  BASE15   the live 15m rules on 15m bars built from 5m (standard grid) = the bot today
  SHIFT15  the same rules on all three 5m phases of the 15m grid (a fire on any phase)
  NATIVE5  the same rules on native 5m bars; the 96-bar daily range rescaled to 288 bars

Usage:  _backtest_scan_5m.py fetch     -- cache 5m klines (public Binance endpoint)
        _backtest_scan_5m.py run [-j N]
"""
from __future__ import annotations

import collections
import json
import random
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ARMS = ("BASE15", "SHIFT15", "NATIVE5")
CROSS = 0.025
CI = 0.975
DR5 = 288
BOOT = 2000
START = datetime(2025, 12, 1, tzinfo=timezone.utc)
CACHE = HERE.parent / ".runtime" / "backtests" / "klines_5m"
M5 = timedelta(minutes=5)
M15 = timedelta(minutes=15)


# ---------------------------------------------------------------- pure helpers

def aggregate(b5, offset_min):
    """15m bars from contiguous 5m triples whose first bar opens at minute % 15 == offset."""
    out, idx = [], {x[0]: k for k, x in enumerate(b5)}
    for k, x in enumerate(b5):
        if x[0].minute % 15 != offset_min:
            continue
        j1, j2 = idx.get(x[0] + M5), idx.get(x[0] + 2 * M5)
        if j1 is None or j2 is None:
            continue
        g = (x, b5[j1], b5[j2])
        out.append((x[0], x[1], max(y[2] for y in g), min(y[3] for y in g), g[2][4], sum(y[5] for y in g)))
    return out


def crossing_time(day_bars):
    """Open of the first 5m bar of the day whose high >= the 00:00 open x (1 + CROSS)."""
    if not day_bars or day_bars[0][0].hour or day_bars[0][0].minute:
        return None
    thr = day_bars[0][1] * (1 + CROSS)
    for x in day_bars:
        if x[2] >= thr:
            return x[0]
    return None


def first_early(times, day_open, cross):
    for t in sorted(times):
        if day_open <= t <= cross:
            return t
    return None


def daily_range(low, close, window):
    low, close = np.asarray(low, float), np.asarray(close, float)
    out = np.full(len(close), np.nan)
    if len(close) >= window:
        mn = np.lib.stride_tricks.sliding_window_view(low, window).min(axis=1)
        out[window - 1:] = np.where(mn > 0, (close[window - 1:] - mn) / mn * 100.0, np.nan)
    return out


def verdict(d_pp, d_lo, load_ratio, prec_ratio) -> str:
    if d_pp <= 0 or prec_ratio < 0.75:
        return "refuted"
    if d_pp >= 2.0 and d_lo > 0 and load_ratio <= 1.5 and prec_ratio >= 0.9:
        return "advance to stage 2"
    return "inconclusive"


# ---------------------------------------------------------------- data

def fetch(sym, end):
    CACHE.mkdir(parents=True, exist_ok=True)
    fp = CACHE / ("%s.npz" % sym)
    rows = []
    t0 = int(START.timestamp() * 1000)
    if fp.exists():
        z = np.load(fp)
        rows = [tuple(r) for r in np.column_stack([z["t"], z["o"], z["h"], z["l"], z["c"], z["v"]]).tolist()]
        if rows:
            t0 = int(rows[-1][0]) + 300_000
    end_ms = int(end.timestamp() * 1000)
    n_req = 0
    while t0 < end_ms:
        u = ("https://api.binance.com/api/v3/klines?symbol=%s&interval=5m&startTime=%d&endTime=%d&limit=1000"
             % (sym, t0, end_ms - 1))
        for attempt in range(4):
            try:
                js = json.load(urllib.request.urlopen(u, timeout=30))
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError("fetch failed %s at %d" % (sym, t0))
        n_req += 1
        if not js:
            break
        rows += [(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])) for x in js]
        t0 = int(js[-1][0]) + 300_000
        time.sleep(0.08)
    a = np.array(rows, dtype=float) if rows else np.zeros((0, 6))
    np.savez(fp, t=a[:, 0].astype(np.int64), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], v=a[:, 5])
    return len(rows), n_req


def load(sym):
    z = np.load(CACHE / ("%s.npz" % sym))
    return [(datetime.fromtimestamp(int(t) / 1000, timezone.utc), o, h, l, c, v)
            for t, o, h, l, c, v in zip(z["t"], z["o"], z["h"], z["l"], z["c"], z["v"])]


# ---------------------------------------------------------------- worker

def _fires(bars, native):
    import config
    import indicators as I
    import strategy as S
    if len(bars) < 600:
        return []
    o = np.array([b[1] for b in bars]); h = np.array([b[2] for b in bars])
    l = np.array([b[3] for b in bars]); c = np.array([b[4] for b in bars])
    v = np.array([b[5] for b in bars])
    feat = I.compute_features(o, h, l, c, v)
    if native:
        dr = daily_range(l, c, DR5)
        feat["daily_range_pct"] = dr
        avg = I._avg_daily_range(dr, DR5 * 14)
        feat["dyn_range_max"] = I._dynamic_range_max(
            avg, base_max=getattr(config, "DAILY_RANGE_MAX", 7.0),
            ref_pct=getattr(config, "DYNAMIC_RANGE_REF_PCT", 5.0),
            min_val=getattr(config, "DYNAMIC_RANGE_MIN", 3.0),
            max_cap=getattr(config, "DYNAMIC_RANGE_MAX_CAP", 25.0))
    step = M5 if native else M15
    out = []
    for i in range(250, len(bars)):
        if (S.check_entry_conditions(feat, i, c, tf="15m")[0] or S.check_trend_surge_conditions(feat, i)[0]
                or S.check_impulse_conditions(feat, i)[0] or S.check_alignment_conditions(feat, i, tf="15m")[0]):
            out.append(int((bars[i][0] + step).timestamp()))
    return out


def worker(sym):
    sys.path.insert(0, str(HERE))
    import config
    config._effective_range_max = config.DAILY_RANGE_MAX            # CAP7 = the live caps
    t_start = time.time()
    b5 = load(sym)
    res = {"sym": sym, "n5": len(b5)}
    res["BASE15"] = _fires(aggregate(b5, 0), False)
    sh = set(res["BASE15"])
    for off in (5, 10):
        sh |= set(_fires(aggregate(b5, off), False))
    res["SHIFT15"] = sorted(sh)
    res["NATIVE5"] = _fires(b5, True)
    days = collections.defaultdict(list)
    for x in b5:
        days[x[0].strftime("%Y-%m-%d")].append(x)
    info = {}
    for d, xs in days.items():
        cr = crossing_time(xs)
        ok = False
        if cr is not None:
            need = int((cr - xs[0][0]) / M5) + 1
            ok = sum(1 for x in xs if x[0] <= cr) == need
        info[d] = (int(cr.timestamp()) if cr else None, ok, len(xs))
    res["days"] = info
    res["secs"] = round(time.time() - t_start, 1)
    return res


# ---------------------------------------------------------------- main

def main(argv):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import immutable_labels as IL
    import _compute_early_capture as E
    wl = sorted(E.load_watchlist())
    win, _ = IL.winners_by_day(top_n=20, watchlist=set(wl), rank_before_filter=True)
    last = max(d for d, _ in win)
    if argv and argv[0] == "fetch":
        end = datetime.strptime(last, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
        tot = 0
        for k, s in enumerate(wl):
            n, r = fetch(s, end)
            tot += r
            print("%3d/%d %s bars %d (+%d requests)" % (k + 1, len(wl), s, n, r), flush=True)
        print("done, %d requests" % tot)
        return
    jobs = int(argv[argv.index("-j") + 1]) if "-j" in argv else 4
    syms = [s for s in wl if (CACHE / ("%s.npz" % s)).exists()]
    from multiprocessing import Pool
    with Pool(jobs) as p:
        res = {r["sym"]: r for r in p.imap_unordered(worker, syms)}
    print("coins %d, 5m bars %d, worker secs %.0f" % (len(res), sum(r["n5"] for r in res.values()),
                                                       sum(r["secs"] for r in res.values())))
    W, lost = [], collections.Counter()
    for d, s in sorted(win):
        r = res.get(s)
        if r is None:
            lost["no_data"] += 1
            continue
        cr, ok, _n = r["days"].get(d, (None, False, 0))
        if cr is None:
            lost["no_crossing_or_no_00_bar"] += 1
        elif not ok:
            lost["gap_before_crossing"] += 1
        else:
            W.append((d, s, int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()), cr))
    print("winner-days %d (labels %s .. %s); coverage loss %s" % (len(W), min(win)[0], last, dict(lost)))
    early = {a: [] for a in ARMS}
    for d, s, op, cr in W:
        for a in ARMS:
            early[a].append(first_early(res[s][a], op, cr))
    # coin-days with coverage (>= 280 of 288 bars) for load / precision
    cdays = [(s, d) for s, r in res.items() for d, (_c, _ok, n) in r["days"].items()
             if n >= 280 and d >= min(win)[0] and d <= last]
    win_windows = {(s, d): (op, cr) for d, s, op, cr in W}
    hours = {}
    for a in ARMS:
        hh = collections.defaultdict(set)
        for s, r in res.items():
            for t in r[a]:
                hh[(s, datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d"))].add(t // 3600)
        hours[a] = hh
    rnd = random.Random(1119)
    al = (1 - CI) / 2
    n = len(W)
    base_cov = [x is not None for x in early["BASE15"]]
    print("\n%-8s %10s %9s %22s %12s %12s %11s" % ("arm", "early cov", "delta pp", "97.5% CI", "load/day", "precision",
                                                     "median lead"))
    base_load = sum(len(hours["BASE15"].get(k, ())) for k in cdays) / len(cdays)

    def prec(a):
        tot = hit = 0
        for (s, d), hs in hours[a].items():
            if (s, d) not in set_cd:
                continue
            tot += len(hs)
            w = win_windows.get((s, d))
            if w:
                hit += sum(1 for h_ in hs if w[0] // 3600 <= h_ <= w[1] // 3600)
        return hit / tot if tot else 0.0, tot
    set_cd = set(cdays)
    base_prec, _ = prec("BASE15")
    for a in ARMS:
        cov = [x is not None for x in early[a]]
        load = sum(len(hours[a].get(k, ())) for k in cdays) / len(cdays)
        pr, tot = prec(a)
        if a == "BASE15":
            print("%-8s %9.2f%% %9s %22s %12.3f %11.2f%% %11s" % (a, 100 * sum(cov) / n, "-", "-", load, 100 * pr, "-"))
            continue
        diff = [int(x) - int(y) for x, y in zip(cov, base_cov)]
        bs = sorted(100 * sum(rnd.choices(diff, k=n)) / n for _ in range(BOOT))
        d_pp, lo, hi = 100 * sum(diff) / n, bs[int(al * BOOT)], bs[int((1 - al) * BOOT) - 1]
        leads = sorted((y - x) / 60 for x, y in zip(early[a], early["BASE15"]) if x is not None and y is not None)
        med = leads[len(leads) // 2] if leads else float("nan")
        v = verdict(d_pp, lo, load / base_load, pr / base_prec if base_prec else 0.0)
        print("%-8s %9.2f%% %+9.2f [%+8.2f, %+8.2f] %12.3f %11.2f%% %8.0f min   -> %s" % (
            a, 100 * sum(cov) / n, d_pp, lo, hi, load, 100 * pr, med, v))
        only = sum(1 for x, y in zip(cov, base_cov) if x and not y)
        lost_ = sum(1 for x, y in zip(cov, base_cov) if y and not x)
        print("         days early only with %s: %d, only with BASE15: %d; load x%.2f, precision x%.2f; fire hours %d"
              % (a, only, lost_, load / base_load, pr / base_prec if base_prec else 0.0, tot))
    print("\ncoin-days with coverage: %d; BASE15 fire hours/coin-day %.3f" % (len(cdays), base_load))


if __name__ == "__main__":
    main(sys.argv[1:])
