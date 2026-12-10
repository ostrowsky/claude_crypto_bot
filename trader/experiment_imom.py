"""IMOM train run (imom-intraday-momentum-1210-spec.md §4-§8). Usage: ..\\pyembed\\python.exe experiment_imom.py train

Train 2023-03-01..2025-12-31 only; 2023-01/02 feed the threshold; nothing at or after 2026-01-01 is loaded.
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import imom as I                 # noqa: E402
import n_common as N             # noqa: E402
import pbo as P                  # noqa: E402
import provenance as PV          # noqa: E402
import trader_config as TC       # noqa: E402

OUT = TC.RUNTIME / "experiments" / "IMOM_TRAIN.json"
DOCS = HERE.parent / "docs" / "audit" / "results" / "IMOM_TRAIN.json"
K = 8
SEEDS = 500


def _ms(d: str) -> int:
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _days(a: str, b: str) -> list:
    return list(range(_ms(a), _ms(b) + 1, I.DAY_MS))


def _year(ms: int) -> int:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).year


def _ci(x, alpha):
    c = N.ci(np.asarray(x) * 100, alpha=alpha, block=20)
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items()}


def summarize(legs, days, key="net"):
    daily = I.portfolio([lg[key] for lg in legs])
    tr = np.concatenate([lg["traded"] for lg in legs])
    gross = np.concatenate([lg["gross"] for lg in legs])[tr]
    net = np.concatenate([lg[key] for lg in legs])[tr]
    yrs = {}
    for y in (2023, 2024, 2025):
        m = np.array([_year(d) == y for d in days])
        yrs[str(y)] = round(float(daily[m].mean() * 100), 5)
    return daily, {
        "R_pct_day": round(float(daily.mean() * 100), 5),
        "ci95": _ci(daily, 0.05), "ci_adj": _ci(daily, 0.05 / K),
        "trades": int(tr.sum()), "gross_bp": round(float(gross.mean() * 1e4), 3) if len(gross) else None,
        "net_bp": round(float(net.mean() * 1e4), 3) if len(net) else None,
        "hit_rate": round(float((gross > 0).mean()), 4) if len(gross) else None,
        "years": yrs, "years_pos": int(sum(v > 0 for v in yrs.values())),
        "liquidations": int(sum(lg["liq"] for lg in legs)) if key == "net" else None,
    }


def run() -> dict:
    PV.require_clean()
    data = {s: I.load(s) for s in I.SYMS}
    for s, (b, f) in data.items():
        assert (b.t < I.T_TEST).all() and (f["t"] < I.T_TEST).all(), s
    warm = _days("2023-01-01", "2023-02-28")
    days = _days(*I.TRAIN)
    res, mats = {}, []
    for cand in I.candidates():
        r = {"s": list(cand.s), "h": list(cand.h), "thr": cand.thr}
        legs_by_cost = {}
        for cost in (I.TAKER, I.MAKER, I.STRESS):
            legs = [I.leg_series(*data[s], cand, days, cost, warm_days=warm) for s in I.SYMS]
            legs_by_cost[cost.name] = legs
            daily, st = summarize(legs, days)
            r[cost.name] = st
            if cost is I.TAKER:
                mats.append(daily)
        legs = legs_by_cost["taker"]
        rnd = I.random_sign_means(legs, SEEDS) * 100
        r["random_sign"] = {"seeds": SEEDS, "p95": round(float(np.percentile(rnd, 95)), 5),
                            "median": round(float(np.median(rnd)), 5)}
        rev = [{**lg, "rev": np.where(lg["dir"] > 0, lg["net_short"], np.where(lg["dir"] < 0, lg["net_long"], 0.0))}
               for lg in legs]
        r["reverse_sign_R"] = round(float(I.portfolio([lg["rev"] for lg in rev]).mean() * 100), 5)
        al = [np.where(np.isfinite(lg["r_h"]), lg["r_h"] - 2 * (I.TAKER.fee + I.TAKER.slip), 0.0) for lg in legs]
        r["always_long_R_no_funding"] = round(float(I.portfolio(al).mean() * 100), 5)
        r["always_long_on_schedule_R"] = round(float(I.portfolio([lg["net_long"] for lg in legs]).mean() * 100), 5)
        r["oos_r2"] = {s: round(I.oos_r2(lg["s"], lg["r_h"]), 5) for s, lg in zip(I.SYMS, legs)}
        res[cand.name] = r
    M = np.vstack(mats).T
    pbo_v = P.cscv_pbo(M, 8)
    app, distinct = P.applicable(M)
    best = max(res, key=lambda k: res[k]["taker"]["R_pct_day"])
    b = res[best]
    st = {"lo_adj": b["taker"]["ci_adj"]["lo"], "R": b["taker"]["R_pct_day"], "rand_p95": b["random_sign"]["p95"],
          "pbo": pbo_v, "years_pos": b["taker"]["years_pos"]}
    out = {"name": "IMOM_TRAIN", "spec": "docs/specs/features/imom-intraday-momentum-1210-spec.md",
           "window": list(I.TRAIN), "n_days": len(days), "k": K,
           "costs": {c.name: {"fee": c.fee, "slip": c.slip} for c in (I.TAKER, I.MAKER, I.STRESS)},
           "candidates": res, "pbo": round(pbo_v, 4), "pbo_applicable": app, "pbo_distinct": distinct,
           "best": best, "criterion_inputs": st, **I.verdict(st),
           "test_opened": False, "provenance": PV.block(window=list(I.TRAIN))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    shutil.copyfile(OUT, DOCS)
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["train"]:
        sys.exit("usage: experiment_imom.py train")
    o = run()
    for k, v in o["candidates"].items():
        t = v["taker"]
        print(k, t["gross_bp"], t["net_bp"], t["R_pct_day"], t["ci_adj"]["lo"], t["ci_adj"]["hi"], v["random_sign"]["p95"],
              t["years"], t["hit_rate"], v["oos_r2"], v["maker"]["R_pct_day"], v["reverse_sign_R"])
    print("PBO", o["pbo"], o["pbo_applicable"], o["pbo_distinct"], "best", o["best"], o["verdict"], o["fails"])
