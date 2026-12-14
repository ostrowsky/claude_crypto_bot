"""External review of gpt_crypto_bot EXP-02 (spec docs/specs/features/gpt-exp02-phase-review-1214-spec.md).

Reads the gpt_crypto_bot runtime READ-ONLY and writes only trader/runtime/experiments/GPT_EXP02_REVIEW.json.
R1 phase-averaged strict inference, R2 beta of the daily PnL, R3 cost re-pricing, R4 the phase-120 ruin.
Run: ..\\pyembed\\python.exe review_gpt_exp02.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

GPT = Path(r"D:\Projects\gpt_crypto_bot\apps\binance_demo_bot\.runtime")
V09 = GPT / "exp02" / "validation09"
TIMING = GPT / "exp02" / "timing"
SYMBOLS = GPT / "exp01-economic" / "h04-results" / "symbols.json"
START_S = 1572566400            # 2019-11-01 00:00 UTC, slot u = 1440
DAY0 = "2019-11-01"
DRAWS, SEED = 19_999, 27011
BLOCK_STARTS, BLOCK_DAYS = 4, 20
MIN_PAIRS = 30
PHASES, DELAYS = tuple(range(6)), tuple(range(1, 7))
COSTS = (35, 44)
SPEC = "gpt-exp02-phase-review-1214-spec.md"


# ---------- statistics ----------
def verdict(lo: float, hi: float) -> str:
    if lo > 0:
        return "SHOWN"
    if hi < 0:
        return "NEGATIVE"
    return "NOT_SHOWN"


def circular_indices(n: int, block: int, rng) -> np.ndarray:
    b = max(1, min(block, n))
    k = -(-n // b)
    starts = rng.integers(0, n, size=k)
    return ((starts[:, None] + np.arange(b)[None, :]) % n).ravel()[:n]


def boot_mean(x, block: int = BLOCK_STARTS, draws: int = DRAWS, seed: int = SEED) -> dict:
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    m = np.array([x[circular_indices(n, block, rng)].mean() for _ in range(draws)])
    lo, hi = (float(v) for v in np.percentile(m, [2.5, 97.5]))
    lo, hi = min(lo, float(x.mean())), max(hi, float(x.mean()))   # guard float noise on constant input
    return {"mean": float(x.mean()), "lo": lo, "hi": hi, "n": n, "block": block, "draws": draws,
            "seed": seed, "p_one_sided": float((m <= 0).mean()), "verdict": verdict(lo, hi)}


def ols(y, X) -> list:
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return [float(c) for c in coef]


def boot_ols(y, X, block: int = BLOCK_DAYS, draws: int = DRAWS, seed: int = SEED) -> dict:
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    A = np.column_stack([np.ones(len(y)), X])
    rng = np.random.default_rng(seed)
    out = np.empty((draws, A.shape[1]))
    for k in range(draws):
        i = circular_indices(len(y), block, rng)
        Ai = A[i]
        out[k] = np.linalg.solve(Ai.T @ Ai, Ai.T @ y[i])
    lo, hi = np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0)
    return {"coef": ols(y, X), "lo": [float(v) for v in lo], "hi": [float(v) for v in hi],
            "n_days": len(y), "block": block, "draws": draws, "seed": seed}


# ---------- R1 ----------
def parse_case(case: str) -> tuple:
    _, p, d = case.split("-")
    return int(p), int(d)


def _f(v):
    return float(v) if v not in ("", None) else None


def cell_means(rows, phases=PHASES, delays=(1,)) -> dict:
    cells = {}
    for r in rows:
        p, d = parse_case(r["case"])
        if p in phases and d in delays:
            cells.setdefault(int(r["block"]), {})[(p, d)] = (_f(r["base"]), _f(r["h09"]))
    want = {(p, d) for p in phases for d in delays}
    out = {}
    for b, c in cells.items():
        if set(c) != want or any(v is None for pair in c.values() for v in pair):
            continue
        rec = {}
        for j, name in ((0, "base"), (1, "h09")):
            rec[name] = float(np.mean([c[k][j] for k in want]))
            p0 = [c[(0, d)][j] for d in delays] if 0 in phases else []
            rest = [c[(p, d)][j] for p in phases if p != 0 for d in delays]
            rec["p0_" + name] = float(np.mean(p0)) if p0 else None
            rec["rest_" + name] = float(np.mean(rest)) if rest else None
        out[b] = rec
    return out


# ---------- R2 ----------
def slot_time(u: int) -> int:
    return START_S + (u - 1440) * 1800


def daily_returns(slots: dict) -> dict:
    """slots: end time (s) -> 3 h simple return. Day D uses the 8 returns ending 03:00..24:00 UTC of D."""
    days = {}
    for t, r in slots.items():
        if t % (3 * 3600):
            continue
        day = (t - 1) // 86400          # a return ending at 24:00 belongs to the day it closes
        days.setdefault(day, []).append(r)
    out = {}
    for day, rs in days.items():
        if len(rs) == 8:
            out[datetime.fromtimestamp(day * 86400, timezone.utc).strftime("%Y-%m-%d")] = \
                (float(np.prod(1 + np.asarray(rs))) - 1) * 100
    return out


def btc_daily(rows) -> dict:
    close = {int(t): float(c) for t, c in np.asarray(rows)}
    out = {}
    days = sorted({(t + 300000) // 86400000 for t in close})
    for day in days:
        a, b = close.get(day * 86400000 - 300000), close.get((day + 1) * 86400000 - 300000)
        if a and b:
            out[datetime.fromtimestamp(day * 86400, timezone.utc).strftime("%Y-%m-%d")] = (b / a - 1) * 100
    return out


def is_leveraged(sym: str, universe) -> bool:
    if not sym.endswith("USDT"):
        return False
    base = sym[:-4]
    for a, b in (("UP", "DOWN"), ("BULL", "BEAR")):
        for x, y in ((a, b), (b, a)):
            if base.endswith(x) and base[: len(base) - len(x)] + y + "USDT" in universe:
                return True
    return False


def equity_diffs(daily) -> list:
    prev, out = 100.0, []
    for e in daily:
        out.append(float(e) - prev)
        prev = float(e)
    return out


def _date(i: int) -> str:
    return datetime.fromtimestamp(START_S + i * 86400, timezone.utc).strftime("%Y-%m-%d")


# ---------- R3 ----------
def extra_cost(orders, cost_bp: float) -> float:
    k = (cost_bp - 22) / 2 / 1e4
    return float(sum(abs(f[2]) * f[1] for o in orders for f in o["fills"]) * k)


# ---------- I/O ----------
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _journal(p: int, d: int, pol: str) -> dict:
    return json.load(gzip.open(V09 / f"time-{p}-{d}-{pol}.gz", "rt", encoding="utf-8"))


def _alt_factor(hashes: dict) -> tuple:
    names = json.loads(SYMBOLS.read_text(encoding="utf-8"))
    universe = set(names)
    per_day, used, h = {}, 0, hashlib.sha256()
    for sid, sym in enumerate(names):
        f = TIMING / f"s{sid}.npz"
        if not f.exists():
            continue
        h.update(_sha(f).encode())
        if is_leveraged(sym, universe):
            continue
        z = np.load(f)
        slots = {slot_time(int(u)): float(r) for u, r in zip(z["u"], z["r"])}
        dr = daily_returns(slots)
        if dr:
            used += 1
        for day, v in dr.items():
            per_day.setdefault(day, []).append(v)
    hashes["timing/s*.npz (chained)"] = h.hexdigest()
    alt = {day: float(np.mean(v)) for day, v in per_day.items() if len(v) >= MIN_PAIRS}
    return alt, used


def _regress(y_by_day: dict, alt: dict, btc: dict) -> dict:
    days = [d for d in sorted(y_by_day) if d in alt and d in btc]
    y = [y_by_day[d] for d in days]
    X = [[alt[d], btc[d]] for d in days]
    r = boot_ols(y, X)
    r["names"] = ["alpha_usdt_per_day", "b_alt_usdt_per_pct", "b_btc_usdt_per_pct"]
    r["alpha_verdict"] = verdict(r["lo"][0], r["hi"][0])
    r["alpha_usdt_total"] = r["coef"][0] * len(days)
    r["mean_y"] = float(np.mean(y))
    r["first_day"], r["last_day"] = days[0], days[-1]
    return r


def run() -> dict:
    hashes = {}
    wf = V09 / "timing-windows.csv"
    hashes[str(wf.relative_to(GPT))] = _sha(wf)
    rows = list(csv.DictReader(open(wf, encoding="utf-8")))
    res = {"spec": SPEC, "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "inputs_sha256": hashes}

    # R1
    cm = cell_means(rows, PHASES, (1,))
    blocks = sorted(cm)
    base = [cm[b]["base"] for b in blocks]
    h09 = [cm[b]["h09"] for b in blocks]
    r1 = {"blocks": len(blocks), "unit": "USDT per 14-day block from 100 USDT, mean of 6 phases at delay 5 min",
          "Clean35": boot_mean(base), "H09": boot_mean(h09),
          "H09_minus_Clean35": boot_mean(np.subtract(h09, base)),
          "phase0_minus_rest_Clean35": boot_mean([cm[b]["p0_base"] - cm[b]["rest_base"] for b in blocks]),
          "phase0_minus_rest_H09": boot_mean([cm[b]["p0_h09"] - cm[b]["rest_h09"] for b in blocks]),
          "per_phase_mean_same_blocks": {}}
    for p in PHASES:
        one = cell_means(rows, (p,), (1,))
        r1["per_phase_mean_same_blocks"][p * 30] = {
            "Clean35": float(np.mean([one[b]["base"] for b in blocks])),
            "H09": float(np.mean([one[b]["h09"] for b in blocks]))}
    cm36 = cell_means(rows, PHASES, DELAYS)
    b36 = sorted(cm36)
    r1["all_36_cells"] = {"blocks": len(b36), "Clean35": boot_mean([cm36[b]["base"] for b in b36]),
                          "H09": boot_mean([cm36[b]["h09"] for b in b36]),
                          "H09_minus_Clean35": boot_mean([cm36[b]["h09"] - cm36[b]["base"] for b in b36])}
    res["R1"] = r1

    # journals at delay 5 min, all phases
    J = {}
    for p in PHASES:
        for pol in ("Clean35", "H09"):
            J[(p, pol)] = _journal(p, 1, pol)
            hashes[f"exp02/validation09/time-{p}-1-{pol}.gz"] = _sha(V09 / f"time-{p}-1-{pol}.gz")

    # R3
    r3 = {"note": "fills re-priced, path effects (later sizes, daily gate, slot) ignored"}
    for c in COSTS:
        adj = {}
        for pol, key in (("Clean35", "base"), ("H09", "h09")):
            adj[pol] = [cm[b][key] - float(np.mean([extra_cost(J[(p, pol)]["strict"][b]["orders"], c)
                                                      for p in PHASES])) for b in blocks]
        r3[f"{c}bp"] = {"Clean35": boot_mean(adj["Clean35"]), "H09": boot_mean(adj["H09"]),
                        "H09_minus_Clean35": boot_mean(np.subtract(adj["H09"], adj["Clean35"]))}
    res["R3"] = r3

    # R2
    btc_rows = np.load(TIMING / "btc.npy")
    hashes["exp02/timing/btc.npy"] = _sha(TIMING / "btc.npy")
    hashes["exp01-economic/h04-results/symbols.json"] = _sha(SYMBOLS)
    btc = btc_daily(btc_rows)
    alt, used = _alt_factor(hashes)
    r2 = {"alt_pairs_used": used, "alt_days": len(alt), "btc_days": len(btc), "series": {}}
    for pol in ("Clean35", "H09"):
        y0 = equity_diffs(J[(0, pol)]["carry"]["daily"])
        r2["series"][f"{pol}_phase0"] = _regress({_date(i): v for i, v in enumerate(y0)}, alt, btc)
        ys = np.mean([equity_diffs(J[(p, pol)]["carry"]["daily"]) for p in PHASES], axis=0)
        r2["series"][f"{pol}_mean6phases"] = _regress({_date(i): float(v) for i, v in enumerate(ys)}, alt, btc)
    res["R2"] = r2

    # R4
    r4 = []
    for d in DELAYS:
        for pol in ("Clean35", "H09"):
            j = _journal(4, d, pol)["carry"]
            eq = np.asarray(j["daily"], dtype=float)
            buys = [o for o in j["orders"] if o["bought"] > 0]
            r4.append({"delay_min": d * 5, "policy": pol, "net": float(eq[-1] - 100), "buys": len(buys),
                       "min_equity": float(eq.min()), "min_day": _date(int(eq.argmin())),
                       "first_day_below_20": next((_date(i) for i, e in enumerate(eq) if e < 20), None),
                       "final_equity": float(eq[-1]),
                       "worst_trade": float(min((o["net"] for o in buys), default=0.0)),
                       "sum_losses": float(sum(o["net"] for o in buys if o["net"] < 0)),
                       "sum_gains": float(sum(o["net"] for o in buys if o["net"] > 0))})
    res["R4"] = r4
    return res


def main(argv=None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import trader_config as TC
    out = TC.RUNTIME / "experiments" / "GPT_EXP02_REVIEW.json"
    res = run()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
