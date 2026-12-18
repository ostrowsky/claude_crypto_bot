"""AS -- long BTC, short an equal-weight basket of alts, weekly (altshort-as-1218-spec.md). Exploration 2023-25 only.

  (from trader/) ../pyembed/python.exe -B -u altshort.py explore
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hype_short as H        # noqa: E402

SPEC = "altshort-as-1218-spec.md"
REBALANCE, ALPHA, MAX_DD = 7, 0.025, -35.0
MAIN_RUNTIME = Path("D:/Projects/claude_crypto_bot/trader/runtime")
OUT = Path(__file__).resolve().parents[1] / "docs" / "audit" / "results" / "AS_EXPLORE.json"


def basket_beta(p: H.Panel, uni: list, btc: int, i: int) -> float:
    lo = max(0, i - H.BETA_DAYS)
    c = p.close[lo:i + 1]
    r = c[1:] / c[:-1] - 1
    ok = np.isfinite(r[:, uni])
    n = ok.sum(1)
    b = np.where(ok, r[:, uni], 0.0).sum(1) / np.maximum(n, 1)
    return H.beta_past(np.where(n > 0, b, np.nan), r[:, btc])


def run(p: H.Panel, btc: int, kind: str, costs, start: int = 0, end=None) -> dict:
    end = len(p.days) if end is None else end
    b = H._Book(p, costs)
    series, weights, prev, eq_min = [], [], b.equity, b.equity
    for i in range(start, end):
        b.mark(i)
        for key in [k for k in b.pos if i >= p.last[k] and k != btc]:
            b.trade(key, key, 0.0, i)
        if (i - start) % REBALANCE == 0:
            uni = [j for j in H.universe(p, i) if j != btc and np.isfinite(p.close[i, j]) and p.last[j] > i]
            target, E = {}, b.equity
            if uni and E > 0:
                beta = basket_beta(p, uni, btc, i) if kind == "BETA" else 1.0
                long, short = beta / (1 + beta), 1 / (1 + beta)
                target = {j: -short * E / len(uni) / p.close[i, j] for j in uni}
                target[btc] = long * E / p.close[i, btc]
                weights.append({"i": i, "long": long, "short": short, "n_short": len(uni), "beta": beta})
            for j in set(b.pos) | set(target):
                b.trade(j, j, target.get(j, 0.0), i)
        eq_min = min(eq_min, b.equity)
        series.append((i, (b.equity / prev - 1) * 100 if prev > 0 else 0.0))
        prev = b.equity
    return {"series": series, "weights": weights, "equity_min": eq_min, "final_equity": b.equity, "pnl": b.pnl,
            "funding": b.fund, "fund_long": b.fund_long, "fund_short": b.fund_short, "costs": b.cost,
            "conservation_ok": b.conservation_ok()}


def explore() -> dict:
    import provenance as PV
    PV.require_clean()
    if not H.TC.RUNTIME.exists():                                  # run from a worktree: the data lives in the main checkout
        H.TC.RUNTIME = MAIN_RUNTIME
    p = H.build_panel("recent", *H.EXPLORE)
    a, e = H._window(p, *H.EXPLORE)
    btc, costs = p.syms.index("BTCUSDT"), H.cost_fn(p)
    out = {"spec": SPEC, "stage": "exploration", "window": H.EXPLORE, "n_perps": len(p.syms), "candidates": {}}
    for kind in ("EQ", "BETA"):
        r = run(p, btc, kind, costs, a, e)
        s = H._summary(r, p, ALPHA)
        g, n = s["agg"], e - a
        s.update(fund_long_pct_day=r["fund_long"] * 100 / n, fund_short_pct_day=r["fund_short"] * 100 / n,
                 mean_beta=float(np.mean([w["beta"] for w in r["weights"]])),
                 sensitivity={f"flat_{x}bp": H._summary(run(p, btc, kind, H.cost_fn(p, x), a, e), p, ALPHA)["agg"]["mean_pct"]
                              for x in (8, 20)})
        x = np.array([v for _, v in r["series"]])
        bt = p.close[a:e, btc] / p.close[a - 1:e - 1, btc] - 1
        s["corr_btc"] = float(np.corrcoef(x, bt)[0, 1])
        z = NormalDist().inv_cdf(1 - ALPHA / 2)
        se = (g["hi95"] - g["lo95"]) / 2 / z * (n / 914) ** 0.5                  # 2020-07..2022-12 has 914 days
        s["power_2020_22_at_half_effect"] = NormalDist().cdf(g["mean_pct"] / 2 / se - z)
        s["passes"] = bool(g["lo95"] > 0 and min(s["r_by_year"].values()) > 0 and g["max_dd_pct"] >= MAX_DD)
        out["candidates"]["AS_" + kind] = s
    out["verdict"] = "ASK_OPERATOR_FOR_2020_22" if any(c["passes"] for c in out["candidates"].values()) else "STOP"
    out["provenance"] = PV.block()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:] == ["explore"]:
        res = explore()
        res.pop("provenance")
        print(json.dumps(res, indent=1, default=str))
    else:
        print(__doc__)
