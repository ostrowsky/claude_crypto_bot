"""XSF -- cross-sectional funding factor on Binance USD-M perps (xsf-funding-factor-1210-spec.md). TRAIN ONLY.

  data       runtime/perp_history 15m bars + runtime/funding rates, every row with t >= 2026-01-01 dropped on load
  book day   d runs from the close of the 00:00 bar of day d to the close of the 00:00 bar of day d+1; C[d] is that close
  universe   PIT top-N by turnover over calendar days [r-30, r), age >= 60 days, live, funding covers the signal window
  signal     mean DAILY funding over L days = sum of rates in ((r-L) d, r d] / L
  legs       terciles (n = N // 3): long the lowest funding, short the highest; ties by symbol
  book       each leg E/2, equal notional per name, lev 1 isolated; fill at C[r-1] (15 min after the decision);
             funding -q * price * rate per event; costs = perp taker + COST_CAL bucket slippage on |d notional|;
             margin stop at 50% of margin on 15m high/low (open if gapped), liquidation beyond 1/L - MMR = margin lost
  control    random legs from the same universe, same leg sizes, same number of names kept per leg per rebalance

  (from trader/) ../pyembed/python.exe -u xsf.py power | train
"""
from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import n_common as NC              # noqa: E402
import trader_config as TC        # noqa: E402

SPEC = "xsf-funding-factor-1210-spec.md"
DAY, BAR = 86_400_000, 900_000
STORE_START = "2023-01-01"
TRAIN = ("2023-03-01", "2026-01-01")          # book days [lo, hi)
MS, MMR, LEV = 0.5, 0.01, 1.0
AGE_MIN, TURN_DAYS = 60, 30
CANDIDATES = [(N, L, H) for N in (30, 50) for L in (3, 7) for H in (7, 3)]
K = len(CANDIDATES)
ALPHA = 0.05
N_RANDOM = 50
VINE_SHARPE = {"oos": 0.39, "is": 0.71}
GOLD = {"PAXG", "XAUT"}
INDEX = {"BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD"}
EXP = TC.RUNTIME / "experiments"


def _day(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000) // DAY


HI_MS = _day(TRAIN[1]) * DAY


# ------------------------------------------------------------------ data helpers
def excluded(sym: str) -> bool:
    import trading_universe as TU
    if not sym.isascii() or not sym.endswith("USDT"):
        return True
    base = sym[:-4]
    return base in TU.STABLE_BASES or base in GOLD or base in INDEX


def cut(t, *arrays, hi_ms: int = HI_MS):
    t = np.asarray(t, dtype=np.int64)
    m = t < hi_ms
    return (t[m], *[np.asarray(a)[m] for a in arrays])


def bar_book_day(t_open, d0: int):
    return (t_open - BAR) // DAY - d0


def event_day(t, d0: int):
    return (t - 1) // DAY - d0


def life(t, v, d0: int, hi_ms: int):
    """(first calendar-day index, last book day | 10**6 if alive at the end) from bars with volume > 0; None if none.
    The store pads delisted perps with flat zero-volume bars, so liveness never comes from bar presence."""
    nz = np.flatnonzero(np.asarray(v) > 0)
    if not len(nz):
        return None
    a, b = int(t[nz[0]]), int(t[nz[-1]])
    first = -10 ** 6 if a // DAY <= d0 else int(a // DAY - d0)
    last = 10 ** 6 if b >= hi_ms - DAY else int(bar_book_day(b, d0))
    return first, last


@dataclass
class Daily:
    days: list
    syms: list
    C: np.ndarray
    H: np.ndarray
    Lo: np.ndarray
    qvol: np.ndarray
    Rsum: np.ndarray
    Psum: np.ndarray
    first: np.ndarray
    last: np.ndarray
    fund_first: np.ndarray | None = None
    _cache: dict = field(default_factory=dict, repr=False)


# ------------------------------------------------------------------ signal
def universe(d: Daily, r: int, N: int, L: int | None = None) -> list:
    key = ("u", r, N, L)
    if key in d._cache:
        return d._cache[key]
    out = []
    if r >= TURN_DAYS:
        if "excl" not in d._cache:
            d._cache["excl"] = np.array([excluded(s) for s in d.syms])
        ok = (~d._cache["excl"]) & (d.first <= r - AGE_MIN) & (d.last >= r) & np.isfinite(d.C[r - 1])
        if L is not None and d.fund_first is not None:
            ok &= d.fund_first <= r - L
        cols = np.flatnonzero(ok)
        if len(cols) >= N:
            turn = d.qvol[r - TURN_DAYS:r][:, cols].sum(axis=0)
            order = sorted(range(len(cols)), key=lambda k: (-turn[k], int(cols[k])))[:N]
            out = sorted(int(cols[k]) for k in order)
    d._cache[key] = out
    return out


def signal(d: Daily, r: int, cols, L: int) -> np.ndarray:
    return d.Rsum[r - L:r][:, list(cols)].sum(axis=0) / L


def legs(d: Daily, cols, sig, n: int, invert: bool = False):
    order = sorted(range(len(cols)), key=lambda k: (float(sig[k]), d.syms[cols[k]]))
    low = [cols[k] for k in order[:n]]
    high = [cols[k] for k in order[-n:]]
    return (high, low) if invert else (low, high)


def stop_exit(side: str, entry: float, o, h, l):
    o, h, l = np.asarray(o, float), np.asarray(h, float), np.asarray(l, float)
    if side == "short":
        lvl, liq = entry * (1 + MS / LEV), entry * (1 + 1 / LEV - MMR)
        hit = np.flatnonzero(h >= lvl)
        if not len(hit):
            return None
        px = max(lvl, float(o[hit[0]]))
        return (px, "liq") if px >= liq else (px, "stop")
    lvl, liq = entry * (1 - MS / LEV), entry * (1 - 1 / LEV + MMR)
    hit = np.flatnonzero(l <= lvl)
    if not len(hit):
        return None
    px = min(lvl, float(o[hit[0]]))
    return (px, "liq") if px <= liq else (px, "stop")


# ------------------------------------------------------------------ book
def run(d: Daily, N: int, L: int, H: int, costs, start: int, end: int, seed=None, invert: bool = False,
        keep=None, refine=None) -> dict:
    rnd = random.Random(seed) if seed is not None else None
    n = N // 3
    eq, price, fund, cost = 1.0, 0.0, 0.0, 0.0
    pos = {}                                        # col -> [q, entry, margin, last mark]
    series, keeps, legs_log = [], {}, {}
    stops = liqs = delists = 0
    halted = None
    prev_l, prev_s = [], []
    for i in range(start, end):
        eq_prev = eq
        if (i - start) % H == 0:
            uni = universe(d, i, N, L)
            target = {}
            lo, hi = [], []
            if uni:
                if rnd is None:
                    lo, hi = legs(d, uni, signal(d, i, uni, L), n, invert)
                else:
                    kl, ks = (keep or {}).get(i, (0, 0))
                    us = set(uni)
                    pl, ps = sorted(c for c in prev_l if c in us), sorted(c for c in prev_s if c in us)
                    lo = rnd.sample(pl, min(kl, len(pl)))
                    hi = rnd.sample([c for c in ps if c not in lo], min(ks, len([c for c in ps if c not in lo])))
                    chosen = set(lo) | set(hi)
                    pool = [c for c in uni if c not in chosen and c not in set(prev_l)]
                    if len(pool) < n - len(lo):
                        pool = [c for c in uni if c not in chosen]
                    add = rnd.sample(pool, n - len(lo))
                    lo = lo + add
                    chosen |= set(add)
                    pool = [c for c in uni if c not in chosen and c not in set(prev_s)]
                    if len(pool) < n - len(hi):
                        pool = [c for c in uni if c not in chosen]
                    hi = hi + rnd.sample(pool, n - len(hi))
                keeps[i] = (len(set(lo) & set(prev_l)), len(set(hi) & set(prev_s)))
                legs_log[i] = (list(lo), list(hi))
                E = eq
                for c in lo:
                    target[c] = (E / 2 / n) / d.C[i - 1, c]
                for c in hi:
                    target[c] = -(E / 2 / n) / d.C[i - 1, c]
            prev_l, prev_s = list(lo), list(hi)
            for c in sorted(set(pos) | set(target)):
                px = float(d.C[i - 1, c]) if np.isfinite(d.C[i - 1, c]) else pos[c][3]
                oq = pos[c][0] if c in pos else 0.0
                nq = target.get(c, 0.0)
                cst = abs(nq - oq) * px * float(costs(c, i))
                cost += cst
                eq -= cst
                if nq == 0.0:
                    pos.pop(c, None)
                else:
                    pos[c] = [nq, px, abs(nq) * px, px]
        for c in sorted(pos):
            q, entry, margin, last = pos[c]
            short = q < 0
            hit = (short and d.H[i, c] >= entry * (1 + MS / LEV)) or (not short and d.Lo[i, c] <= entry * (1 - MS / LEV))
            if hit:
                ex = stop_exit("short" if short else "long", entry, *refine(c, i)) if refine is not None else None
                if ex is None:
                    ex = (entry * (1 + MS / LEV) if short else entry * (1 - MS / LEV), "stop")
                px, kind = ex
                if kind == "liq":
                    dp = -margin - q * (last - entry)
                    liqs += 1
                    cst = 0.0
                else:
                    dp = q * (px - last)
                    cst = abs(q) * px * float(costs(c, i))
                    stops += 1
                price += dp
                eq += dp
                cost += cst
                eq -= cst
                pos.pop(c)
                continue
            p = float(d.C[i, c]) if np.isfinite(d.C[i, c]) else last
            dp = q * (p - last)
            f = -q * float(d.Psum[i, c])
            price += dp
            fund += f
            eq += dp + f
            pos[c][3] = p
            if d.last[c] <= i:
                cst = abs(q) * p * float(costs(c, i))
                cost += cst
                eq -= cst
                pos.pop(c)
                delists += 1
        series.append((i, (eq / eq_prev - 1) * 100 if eq_prev > 0 else 0.0))
        if eq <= 0:
            halted = i
            break
    curve = np.cumprod([1 + v / 100 for _, v in series]) if series else np.array([1.0])
    peak = np.maximum.accumulate(np.r_[1.0, curve])[1:]
    return {"series": series, "price": price, "fund": fund, "cost": cost, "final_equity": eq,
            "equity_min": float(min(1.0, curve.min())), "max_dd_pct": float((curve / peak - 1).min() * 100),
            "stops": stops, "liqs": liqs, "delists": delists, "halted": halted, "keeps": keeps, "legs": legs_log,
            "conservation_ok": bool(abs(eq - (1 + price + fund - cost)) < 1e-9)}


# ------------------------------------------------------------------ summary / verdict
def _date(dayno: int) -> str:
    return datetime.fromtimestamp(dayno * DAY / 1000, timezone.utc).strftime("%Y-%m-%d")


def summary(res: dict, d: Daily, k: int = K) -> dict:
    s = [(_date(d.days[i]), float(v)) for i, v in res["series"]]
    x = np.array([v for _, v in s])
    n = len(x)
    by_year, months = {}, {}
    eq, peak, mdd = 1.0, 1.0, 0.0
    for day, v in s:
        by_year.setdefault(day[:4], []).append(v)
        months[day[:7]] = (1 + months.get(day[:7], 0.0) / 100) * (1 + v / 100) * 100 - 100
        eq *= 1 + v / 100
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    sd = float(x.std(ddof=1)) if n > 1 else None
    tot = abs(res["price"]) + abs(res["fund"])
    return {"mean": float(x.mean()) if n else None, "n_days": n,
            "ci20": NC.ci(x, alpha=ALPHA / k, block=20), "ci60": NC.ci(x, alpha=ALPHA / k, block=60),
            "ci95_block20": NC.ci(x, alpha=0.05, block=20), "sd": sd,
            "sharpe_ann": float(x.mean() / sd * 365 ** 0.5) if sd else None,
            "r_by_year": {y: float(np.mean(v)) for y, v in sorted(by_year.items())},
            "max_dd_pct": round(mdd * 100, 3), "worst_month_pct": min(months.values()) if months else None,
            "price_pct_day": res["price"] * 100 / max(n, 1), "funding_pct_day": res["fund"] * 100 / max(n, 1),
            "costs_pct_day": res["cost"] * 100 / max(n, 1), "funding_share_gross": res["fund"] / tot if tot else None,
            "stops": res.get("stops"), "liqs": res.get("liqs"), "delists": res.get("delists"),
            "halted": res.get("halted"), "equity_min": res.get("equity_min"), "final_equity": res.get("final_equity"),
            "conservation_ok": res.get("conservation_ok")}


def verdict(summaries: dict, rand_p95: dict, pbo, pbo_applicable: bool) -> dict:
    best = max(summaries, key=lambda k: summaries[k]["mean"])
    s = summaries[best]
    lo20, lo60 = s["ci20"].get("lo"), s["ci60"].get("lo")
    checks = {"ci20_lo_gt_0": lo20 is not None and lo20 > 0,
              "ci60_lo_gt_0": lo60 is not None and lo60 > 0,
              "above_random_p95": s["mean"] > rand_p95[best],
              "pbo_lt_0.5": (pbo is not None and pbo < 0.5) if pbo_applicable else True,
              "years_2_of_3_positive": sum(1 for v in s["r_by_year"].values() if v > 0) >= 2,
              "max_dd_not_worse_25": s["max_dd_pct"] >= -25.0,
              "no_halt": s.get("halted") is None}
    return {"best": best, "checks": checks, "pass": all(checks.values()), "pbo": pbo, "pbo_applicable": pbo_applicable,
            "verdict": "PASS" if all(checks.values()) else "STOP"}


# ------------------------------------------------------------------ panel from disk (train rows only)
@lru_cache(maxsize=16)
def _bars(sym: str):
    with np.load(TC.RUNTIME / "perp_history" / f"{sym}_15m.npz") as z:
        return cut(z["t"], z["o"], z["h"], z["l"])


def make_refine(d: Daily):
    def refine(col, i):
        t, o, h, l = _bars(d.syms[col])
        m = bar_book_day(t, d.days[0]) == i
        return o[m], h[m], l[m]
    return refine


def build(lo: str = STORE_START, hi: str = TRAIN[1]) -> Daily:
    d0, d1 = _day(lo), _day(hi)
    hi_ms, D = d1 * DAY, d1 - d0
    syms = sorted(f.name[:-len("_15m.npz")] for f in (TC.RUNTIME / "perp_history").glob("*_15m.npz")
                  if f.name.isascii())
    S = len(syms)
    C, Hh, Ll = np.full((D, S), np.nan), np.full((D, S), np.nan), np.full((D, S), np.nan)
    qvol, R, P = np.zeros((D, S)), np.zeros((D, S)), np.zeros((D, S))
    first, last, ff = np.full(S, 10 ** 6, dtype=np.int64), np.full(S, -10 ** 6, dtype=np.int64), np.full(S, 10 ** 6, dtype=np.int64)
    max_t = 0
    for j, sym in enumerate(syms):
        with np.load(TC.RUNTIME / "perp_history" / f"{sym}_15m.npz") as z:
            t, h, l, c, v = cut(z["t"], z["h"], z["l"], z["c"], z["v"], hi_ms=hi_ms)
        h, l, c, v = h.astype(float), l.astype(float), c.astype(float), v.astype(float)
        lf = life(t, v, d0, hi_ms) if len(t) else None
        if lf is None:
            continue
        max_t = max(max_t, int(t.max()))
        bd = bar_book_day(t, d0)
        m = bd >= 0
        tb, hb, lb, cb, bdm = t[m], h[m], l[m], c[m], bd[m]
        if len(bdm):
            ends = np.flatnonzero(np.r_[bdm[1:] != bdm[:-1], True])
            C[bdm[ends], j] = cb[ends]
            hc, lc = np.full(D, -np.inf), np.full(D, np.inf)
            np.maximum.at(hc, bdm, hb)
            np.minimum.at(lc, bdm, lb)
            Hh[:, j] = np.where(np.isfinite(hc), hc, np.nan)
            Ll[:, j] = np.where(np.isfinite(lc), lc, np.nan)
        cd = t // DAY - d0
        mc = cd >= 0
        np.add.at(qvol[:, j], cd[mc], (v * c)[mc])
        first[j], last[j] = lf
        fp = TC.RUNTIME / "funding" / f"{sym}_funding.npz"
        if fp.exists():
            with np.load(fp) as z:
                ft, fr = cut(z["t"], z["rate"], hi_ms=hi_ms)
            fr = fr.astype(float)
            ok = np.isfinite(fr)
            ft, fr = ft[ok], fr[ok]
            if len(ft):
                ed = event_day(ft, d0)
                kb = np.searchsorted(t, ft - BAR, "right") - 1
                good = (ed >= 0) & (kb >= 0)
                np.add.at(R[:, j], ed[good], fr[good])
                np.add.at(P[:, j], ed[good], fr[good] * c[kb[good]])
                ff[j] = int(ed[0])
        # forward-fill marks inside the life of the perp
        col = C[:, j]
        okv = np.isfinite(col)
        if okv.any():
            idx = np.where(okv, np.arange(D), -1)
            np.maximum.accumulate(idx, out=idx)
            filled = np.where(idx >= 0, col[np.maximum(idx, 0)], np.nan)
            a = max(int(np.flatnonzero(okv)[0]), int(bar_book_day(t[np.flatnonzero(v > 0)[0]], d0)))
            b = D - 1 if last[j] >= D else int(last[j])
            seg = np.full(D, np.nan)
            seg[a:b + 1] = filled[a:b + 1]
            C[:, j] = seg
    assert max_t < hi_ms, "a test-window row reached the panel"
    return Daily(list(range(d0, d1)), syms, C, Hh, Ll, qvol, R, P, first, last, ff)


def costs_for(d: Daily, flat_bps=None):
    import hype_short as HS
    p = HS.Panel(d.days, d.syms, d.C, d.qvol, d.first, d.last, d.Rsum)
    return HS.cost_fn(p, flat_bps)


def _name(N, L, H):
    return f"XSF_N{N}_L{L}_H{H}"


def _window(d: Daily):
    return _day(TRAIN[0]) - d.days[0], _day(TRAIN[1]) - d.days[0]


# ------------------------------------------------------------------ commands
def power(n_random: int = N_RANDOM) -> dict:
    """Random controls only: sd, SE, MDE; the signal book runs for its kept-name counts, its R is never read."""
    import provenance as PV
    PV.require_clean()
    t0 = time.time()
    d = build()
    a, b = _window(d)
    costs, refine = costs_for(d), make_refine(d)
    z = NormalDist().inv_cdf(1 - ALPHA / (2 * K)) + NormalDist().inv_cdf(0.8)
    out = {"spec": SPEC, "stage": "power_before_train", "window": TRAIN, "n_perps": len(d.syms), "candidates": {}}
    for N, L, H in CANDIDATES:
        keeps = run(d, N, L, H, costs, a, b, refine=refine)["keeps"]          # kept-name counts only
        sds, ses, means = [], [], []
        for sd in range(n_random):
            r = run(d, N, L, H, costs, a, b, seed=sd, keep=keeps, refine=refine)
            x = np.array([v for _, v in r["series"]])
            c = NC.ci(x, alpha=0.05, block=20, boot=4000)
            sds.append(float(x.std(ddof=1)))
            ses.append((c["hi"] - c["lo"]) / 2 / NormalDist().inv_cdf(0.975))
            means.append(float(x.mean()))
        sdm, sem = float(np.median(sds)), float(np.median(ses))
        rec = {"n_days": b - a, "random_sd_median": sdm, "random_se_block20_median": sem, "mde": z * sem,
               "random_mean_p50": float(np.median(means)), "random_mean_p95": float(np.percentile(means, 95)),
               "vine_expected": {k: v * sdm / 365 ** 0.5 for k, v in VINE_SHARPE.items()}}
        rec["distinguishable_oos"] = rec["vine_expected"]["oos"] >= rec["mde"]
        rec["distinguishable_is"] = rec["vine_expected"]["is"] >= rec["mde"]
        rec["power_at_vine_oos"] = NormalDist().cdf(rec["vine_expected"]["oos"] / sem - (z - NormalDist().inv_cdf(0.8)))
        out["candidates"][_name(N, L, H)] = rec
        print(_name(N, L, H), json.dumps({k: rec[k] for k in ("random_sd_median", "random_se_block20_median", "mde",
                                                             "vine_expected", "power_at_vine_oos")}),
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    out["provenance"] = PV.block()
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "XSF_POWER.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out


def train(n_random: int = N_RANDOM) -> dict:
    import pbo as PB
    import provenance as PV
    PV.require_clean()
    t0 = time.time()
    d = build()
    a, b = _window(d)
    costs, refine = costs_for(d), make_refine(d)
    out = {"spec": SPEC, "stage": "train", "window": TRAIN, "n_perps": len(d.syms), "alpha": ALPHA, "k": K,
           "candidates": {}}
    sums, p95, cols = {}, {}, []
    for N, L, H in CANDIDATES:
        name = _name(N, L, H)
        res = run(d, N, L, H, costs, a, b, refine=refine)
        sm = summary(res, d)
        inv = summary(run(d, N, L, H, costs, a, b, invert=True, refine=refine), d)
        rnd = [float(np.mean([v for _, v in run(d, N, L, H, costs, a, b, seed=sd, keep=res["keeps"],
                                                 refine=refine)["series"]])) for sd in range(n_random)]
        sens = {f"flat_{x}bp": float(np.mean([v for _, v in run(d, N, L, H, costs_for(d, x), a, b,
                                                                 refine=refine)["series"]])) for x in (8, 20)}
        turn = [len(lo) + len(hi) - kl - ks for (r, (lo, hi)), (kl, ks) in
                zip(sorted(res["legs"].items()), [res["keeps"][r] for r in sorted(res["legs"])])]
        sm.update(random_p50=float(np.median(rnd)), random_p95=float(np.percentile(rnd, 95)),
                  random_means=rnd, reverse_sign=inv, cost_sensitivity=sens, rebalances=len(res["legs"]),
                  mean_names_replaced_per_rebalance=float(np.mean(turn)) if turn else None,
                  periods_without_universe=sum(1 for i in range(a, b, H) if not universe(d, i, N, L)))
        sums[name], p95[name] = sm, sm["random_p95"]
        cols.append([v for _, v in res["series"]])
        out["candidates"][name] = sm
        g = sm["ci20"]
        print(f"{name}: R {sm['mean']:.4f} [{g['lo']:.4f}, {g['hi']:.4f}] b60 lo {sm['ci60']['lo']:.4f} | rand p50/p95 "
              f"{sm['random_p50']:.4f}/{sm['random_p95']:.4f} | rev {inv['mean']:.4f} | years {sm['r_by_year']} | "
              f"dd {sm['max_dd_pct']} | fund {sm['funding_pct_day']:.4f} price {sm['price_pct_day']:.4f} "
              f"cost {sm['costs_pct_day']:.4f} | stops {sm['stops']} liqs {sm['liqs']} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    M = np.array(cols).T
    app, distinct = PB.applicable(M)
    pb = PB.cscv_pbo(M, n_splits=8)
    out["pbo"], out["pbo_applicable"], out["pbo_distinct"] = pb, app, distinct
    out["verdict"] = verdict(sums, p95, pb, app)
    out["provenance"] = PV.block()
    out["minutes"] = round((time.time() - t0) / 60, 1)
    print("PBO", pb, app, distinct, "verdict", json.dumps(out["verdict"]), flush=True)
    (EXP / "XSF_TRAIN.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["power"]:
        power(int(argv[1]) if len(argv) > 1 else N_RANDOM)
    elif argv[:1] == ["train"]:
        train(int(argv[1]) if len(argv) > 1 else N_RANDOM)
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
