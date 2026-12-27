"""The coin model as a filter of the bot's signals (coin-rating-filter-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 coin_rating_filter.py run
Reads the bot's journal, its label store and the 15m archive; writes docs/audit/results/COIN_RATING_FILTER.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import extended_filter as X       # noqa: E402
import regime_cascade as R        # noqa: E402

YEAR, LAST, END = 2026, "2026-11-04", "2027-01-01"


def rating(p, q, own, year: int) -> np.ndarray:
    """Place of the coin by the forecast inside the list, 0..1, for every day of the year; nan without a rating."""
    M, D = R.M, R.prepare(p, q)
    w = R.solve(D["A"], D["b"], R.train_days(len(p), year) & D["use"])
    ok = D["X"][M.NAMES.index("turn30")] >= M.TURNOVER             # without the known result, which the last days do not have
    ok &= ok.sum(1, keepdims=True) >= M.MIN_COINS
    first = R._day(f"{year}-01-01")
    F = R.ranks([x[first:] for x in D["X"]], ok[first:])
    out = np.full(p.shape, np.nan)
    for d in range(len(F)):
        j = np.flatnonzero(ok[first + d] & own)
        if len(j) >= M.MIN_COINS:
            out[first + d, j] = (np.argsort(np.argsort(F[d, j] @ w, kind="stable")) + .5) / len(j)
    return out


def removed(place) -> np.ndarray:
    return np.asarray(place, float) < .5


def verdict(r: dict) -> str:
    if r["p_money"] < X.LEVEL or r["net_gap"] <= 0 or r["months_up"] < 2 / 3 or r["early_kept"] < r["early_all"]:
        return "NOT_PASSED"
    return "SHADOW_WORTH" if r["leaders_lost"] <= r["leaders_lost_random"] else "TRADE_OFF"


def places(S: list) -> np.ndarray:
    """Rating of the coin of every signal at 00 UTC of its day."""
    names = set(X.PX.Y.coins())
    z = [(s, R.joined(b, 0, END)) for s, b in R._bars(END).items()]
    p, q = (np.column_stack([a[i] for _, a in z]) for i in (0, 1))
    name = np.concatenate([[s] * a[0].shape[1] for s, a in z])
    top = R._day(LAST) + 1                                         # nothing after the archive of all pairs
    a, col = rating(p[:top], q[:top], np.isin(name, sorted(names)), YEAR), {}
    for i, s in enumerate(name):
        col.setdefault(str(s), []).append(i)
    out = []
    for s in S:
        v = a[int(s["t"]) // R.M.DAY - R.D0, col[s["coin"]]] if s["coin"] in col else np.array([np.nan])
        v = v[np.isfinite(v)]
        out.append(v[0] if len(v) else np.nan)
    return np.array(out)


def study() -> dict:
    S, rises = X.Q.signals()
    S = [s for s in S if s["t"] < R.M.ms(LAST)]
    a = places(S)
    gone, five = removed(a), np.array([s["fifth"] for s in S])
    r = X.measure(S, rises, gone, np.where(np.isfinite(a), np.minimum((a * 5), 4).astype(float) + 1, 0).astype(int), last="2026-11-03")
    money, month = np.array([s["money"] for s in S], float), X.P.months(np.array([s["t"] for s in S], np.int64))
    ok = np.isfinite(money)
    gaps = {int(m) % 12 + 1: round(float(money[ok & ~gone & (month == m)].mean() - money[ok & gone & (month == m)].mean()), 2) for m in np.unique(month)}
    zk = X.PX.draws(money[ok & ~gone], month[ok & ~gone])
    r |= {"without_rating": int(np.isnan(a).sum()), "gap_by_month": gaps, "months_up": float(np.mean([v > 0 for v in gaps.values()])), "net_gap": r["net_bot_exit"]["gap"], "kept_money_80": X.PX.interval(zk),
          "outside_highest_24h": X.gap(money[five < 5], gone[five < 5], month[five < 5]), "removed_among_highest_24h": float(gone[five == 5].mean()), "removed_among_others": float(gone[five < 5].mean())}
    r["verdict"] = verdict(r)
    return r


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    r = study()
    (E.RES / "COIN_RATING_FILTER.json").write_text(json.dumps({"spec": "coin-rating-filter-1227-spec.md", "result": r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
