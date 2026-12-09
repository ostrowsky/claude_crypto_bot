"""RSI-divergence hold (rule fixed 2026-10-05) on days neither its choice nor its test saw,
plus how often that exit cuts day-leaders. Criteria: weak-exits-fresh-1209-spec.md.
Engine, trades and verdict are _backtest_weak_exits.py's and exit_validator's, unchanged.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FRESH_FROM = "2026-10-06"
RULE = ("rsi_divergence", 0.5)
OUT = HERE.parent / ".runtime" / "weak_exits_fresh_1209.json"


def selected(feat, rule=RULE) -> bool:
    """The fixed rule: an RSI-divergence exit with profit >= +0.5% at the weakness bar."""
    return feat is not None and feat["cat"] == rule[0] and feat["profit"] >= rule[1]


def in_fresh(day: str) -> bool:
    return day >= FRESH_FROM


def projected_days(changed: int, days: int, need: int):
    """Days still needed at the observed accrual rate; None if nothing accrued yet."""
    if changed <= 0 or days <= 0:
        return None
    return max(0.0, (need - changed) / (changed / days))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import config
    import exit_validator as EV
    import _backtest_weak_exits as W
    grid = EV.load_grid(int(getattr(config, "ATR_PERIOD", 14)))
    trades = W.load_trades_with_reason(grid, EV.SINCE_DEFAULT)
    rockets, winners = EV.day_labels()
    last_day = max(t["day"] for t in trades)
    feats, pairs = {}, {}
    for i, t in enumerate(trades):
        c = W.category(t["reason"])
        if c is None:
            continue
        x, y = W.at_bar(grid, t), W.hold_on_trail(grid, t, EV.floor_of(t["mode"], config))
        if x is None or y is None or t["ix"] >= grid.N:
            continue
        pairs[i] = (x, y)
        feats[i] = {"cat": c, "profit": x}

    def rows(pred_day):
        out = []
        for i, t in enumerate(trades):
            if not pred_day(t["day"]):
                continue
            use = selected(feats.get(i))
            x, y = pairs[i] if use else (0.0, 0.0)
            out.append((t, x, y))
        return out

    fresh = W.stats(rows(in_fresh), rockets, winners)
    n_fresh = sum(1 for t in trades if in_fresh(t["day"]))
    print("15m trades since %s: %d; fresh slice %s .. %s: %d trades" % (EV.SINCE_DEFAULT, len(trades), FRESH_FROM, last_day, n_fresh))
    print("\nFRESH (rule fixed 2026-10-05, days unseen by its choice and test), plain P-1 engine:")
    print("  verdict %s, changed %d" % (fresh["verdict"], fresh["changed_trades"]))
    print("  rocket-days %s" % fresh["rocket_day_diff_pp"])
    print("  winner-days %s" % fresh["winner_day_diff_pp"])
    print("  all trades  %s" % fresh["all_trades_diff_pp"])
    print("  months agree %.0f%% of %d: %s" % (100 * fresh["month_agreement"], fresh["months_scored"], fresh["rocket_months"]))

    # descriptive: how often the RSI-divergence exit cuts leaders (whole period)
    desc = {}
    for lab, S in (("winner-days", winners), ("rocket-days", rockets)):
        on = [i for i, t in enumerate(trades) if (t["day"], t["sym"]) in S]
        rsi = [i for i in on if i in feats and feats[i]["cat"] == "rsi_divergence"]
        sel = [i for i in rsi if selected(feats[i])]
        ex = [pairs[i][0] for i in sel]
        ho = [pairs[i][1] for i in sel]
        desc[lab] = {"trades": len(on), "rsi_div_exits": len(rsi), "share": round(len(rsi) / len(on), 3) if on else None,
                     "rule_selected": len(sel), "exit_mean": round(sum(ex) / len(ex), 3) if ex else None,
                     "hold_mean": round(sum(ho) / len(ho), 3) if ho else None}
        print("\n%s (since %s): %d trades, RSI-div exits %d (%.1f%%), rule-selected %d: exit %+.2f%% -> hold %+.2f%%" % (
            lab, EV.SINCE_DEFAULT, len(on), len(rsi), 100 * len(rsi) / max(1, len(on)), len(sel),
            desc[lab]["exit_mean"] or 0.0, desc[lab]["hold_mean"] or 0.0))

    # the live readout's accrual
    acc = None
    p = HERE.parent / ".runtime" / "pipeline" / "readouts" / "WEAK-HOLD-SHADOW.json"
    if p.exists():
        r = json.loads(p.read_text(encoding="utf-8"))["result"]
        ch, days = int(r.get("changed_rocket_day_trades") or 0), int(r.get("days") or 0)
        acc = {"days": days, "changed_rocket_day_trades": ch, "need": 40,
               "projected_more_days": projected_days(ch, days, 40)}
        print("\nlive readout WEAK-HOLD-SHADOW: %d changed rocket-day trades in %d days, needs 40 -> ~%s more days" % (
            ch, days, "%.0f" % acc["projected_more_days"] if acc["projected_more_days"] is not None else "n/a"))
    OUT.write_text(json.dumps({"fresh_from": FRESH_FROM, "last_day": last_day, "fresh": fresh, "descriptive": desc,
                               "readout_accrual": acc}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
