"""The bot's signals without the highest risers of 24 h (extended-coin-filter-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 extended_filter.py run
Reads the bot's journal, its immutable label store and the 15m archive; writes docs/audit/results/EXTENDED_FILTER.json.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import patient_exit as PX         # noqa: E402
import quiet_riser as Q           # noqa: E402

P, LEVEL, DRAWS, TOP = Q.P, .80, 1000, 20


def leaders(records, watch: set) -> dict:
    """{(day, coin): open} of the exchange's top 20 of the day that are on the watchlist; days with few pairs are left out."""
    d = collections.defaultdict(list)
    for r in records:
        if r.get("eod_return_pct") is not None:
            d[r["utc_day"]].append(r)
    need, out = max(TOP, .5 * max(map(len, d.values()))), {}
    for day, v in d.items():
        if len(v) >= need:
            for r in sorted(v, key=lambda r: -float(r["eod_return_pct"]))[:TOP]:
                if r["symbol"] in watch:
                    out[(day, r["symbol"])] = float(r["open"])
    return out


def reach(target, keep) -> int:
    return len({x for x, k in zip(target, keep) if k and x})


def random_keep(month, gone, rng) -> np.ndarray:
    k = np.ones(len(month), bool)
    for m in np.unique(month):
        i = np.flatnonzero(month == m)
        k[rng.choice(i, int(gone[i].sum()), replace=False)] = False
    return k


def verdict(r: dict) -> str:
    if r["p_money"] < LEVEL or r["early_kept"] < r["early_all"]:
        return "NOT_PASSED"
    return "SHADOW_WORTH" if r["leaders_lost"] <= r["leaders_lost_random"] else "TRADE_OFF"


def store(first: str, last: str) -> list:
    import experiment_p6_newdata as E
    out = []
    with open(E.DATA.parents[1] / ".runtime/labels/move_events_v1.jsonl", encoding="utf-8") as f:
        for x in f:
            r = json.loads(x)
            if first <= r["utc_day"] <= last and r.get("complete"):
                out.append(r)
    return out


def gap(v, gone, month) -> dict:
    """Mean of the kept against the removed, months drawn at random."""
    keep = ~gone
    _, i = np.unique(month, return_inverse=True)
    n = int(i.max()) + 1
    z = np.random.default_rng(1230).integers(0, n, (PX.BOOT, n))
    ok = np.isfinite(v)
    a, b, ca, cb = (np.bincount(i[ok & k], w, n) for k, w in ((keep, v[ok & keep]), (gone, v[ok & gone]), (keep, None), (gone, None)))
    d = a[z].sum(1) / ca[z].sum(1) - b[z].sum(1) / cb[z].sum(1)
    return {"kept": float(v[ok & keep].mean()), "removed": float(v[ok & gone].mean()), "gap": float(v[ok & keep].mean() - v[ok & gone].mean()), "gap_80": PX.interval(d), "p": float((d > 0).mean())}


def study() -> dict:
    S, rises = Q.signals()
    g = np.array([s["fifth"] for s in S])
    r = measure(S, rises, g == 5, g)
    r["verdict"] = verdict(r)
    return r


def measure(S: list, rises: int, gone, g, last: str = PX.LAST, first: str = PX.FROM) -> dict:
    """Quality and reach of the signals that are kept against those that are removed; g = groups 1..5 for the table."""
    watch = set(PX.Y.coins())
    L = leaders(store(first, last), watch)
    day = [str(np.datetime64(int(s["t"]), "ms"))[:10] for s in S]
    lead = np.array([f"{d} {s['coin']}" if (d, s["coin"]) in L else "" for d, s in zip(day, S)], object)
    early_lead = np.array([x if x and s["price"] <= 1.025 * L[(d, s["coin"])] else "" for x, d, s in zip(lead, day, S)], object)
    trend = np.array([s["rise"] for s in S], object)
    month = P.months(np.array([s["t"] for s in S], np.int64))
    net, money, early = (np.array([s[k] for s in S], float) for k in ("net", "money", "early"))
    keep, n = ~gone, len(np.unique(month))

    R = [random_keep(month, gone, np.random.default_rng((1230, q))) for q in range(DRAWS)]

    def lost(target):
        a, b = reach(target, np.ones(len(S), bool)), reach(target, keep)
        r = np.array([a - reach(target, k) for k in R])
        return {"now": a, "after": b, "lost": a - b, "lost_random_10_50_90": [float(v) for v in np.percentile(r, [10, 50, 90])]}

    r = {"signals": len(S), "removed": int(gone.sum()), "months": n, "money_exit_b": gap(money, gone, month), "net_bot_exit": gap(net, gone, month), "early_trend_pct": gap(100 * early, gone, month), "leader_pct": gap(100. * (lead != ""), gone, month), "early_leader_pct": gap(100. * (early_lead != ""), gone, month),
         "trends_total": rises, "leaders_total": len(L), "trends_early": lost(trend), "leaders_any": lost(lead), "leaders_early": lost(early_lead),
         "by_fifth": {k: {"signals": int((g == k).sum()), "early_trend": round(100 * float(np.nanmean(early[g == k])), 1), "leader": round(100 * float((lead[g == k] != "").mean()), 1), "early_leader": round(100 * float((early_lead[g == k] != "").mean()), 1)} for k in range(1, 6) if (g == k).any()}}
    r |= {"p_money": r["money_exit_b"]["p"], "early_kept": r["early_trend_pct"]["kept"], "early_all": 100 * float(np.nanmean(early)), "leaders_lost": r["leaders_early"]["lost"], "leaders_lost_random": r["leaders_early"]["lost_random_10_50_90"][1]}
    return r


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    r = study()
    (E.RES / "EXTENDED_FILTER.json").write_text(json.dumps({"spec": "extended-coin-filter-1227-spec.md", "result": r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
