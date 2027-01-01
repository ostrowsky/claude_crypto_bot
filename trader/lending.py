"""Coins borrowed in lending protocols (lending-borrow-0101-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 lending.py run
Reads trader/runtime/lending/ and the bench, writes docs/audit/results/LENDING.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import supply as S                # noqa: E402

E, T, P, BPD = S.E, S.T, S.P, S.BPD
KIND, WAIT, DRAWS = {"RATE": "rate>=20%", "RISE": "rise 3x usual >=2%"}, 3_600_000, 100
SHIFTS = [s * d for d in range(60, 235, 7) for s in (-1, 1)]


def table(name: str) -> list:
    with open(E.folder().parent / "lending" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bar(read: str) -> int:
    """Bar before the first 4h open that comes an hour or more after the reading."""
    h, m = map(int, read[11:16].split(":"))
    t = T.ms(read[:10]) + (h * 60 + m) * 60_000 + WAIT - T.ms(T.START)
    return int(-(-t // P.BAR_MS)) - 1


def events(rows: list, kind: str, names: list) -> list:
    at = {s: i for i, s in enumerate(names)}
    return [(bar(r["read_at_utc"]), at[r["coin"] + "USDT"]) for r in rows if r["trigger"] == KIND[kind] and r["coin"] != "BNB" and r["coin"] + "USDT" in at]


def moved(ev: list, days: int) -> list:
    return [(j + days * BPD, c) for j, c in ev if E.at("2020-01-01") <= j + days * BPD < E.N - 1]


def judge(kind: str, t: dict, luck: list) -> dict:
    """RISE is a warning: the same conditions on the mirrored excess, without the condition on net."""
    sign = 1 if kind == "RATE" else -1
    x = {**t, "excess": sign * t["excess"], "net": t["net"] if sign > 0 else -t["excess"]}
    s, z = S.judge_event(x), [sign * v for v in luck]
    return {**s, "net": float(t["net"].mean()), "median": float(np.median(t["net"])), "won": 100 * float((t["net"] > 0).mean()), "excess": float(t["excess"].mean()),
            "above": int(sum(s["gain"] > v for v in z)), "verdict": "PASSED" if S.passed(s, z) else "NOT_PASSED"}


def run() -> None:
    import provenance as PV
    PV.require_clean()
    D, cache = E.load(), {}
    names, rows = [str(s) for s in D["names"]], table("triggers.csv")
    at = {s: i for i, s in enumerate(names)}
    lent = {}
    for r in table("borrow_daily.csv"):
        if float(r["borrowed_coins"]) > 0 and r["coin"] != "BNB" and r["coin"] + "USDT" in at:
            lent.setdefault(r["date"], set()).add(at[r["coin"] + "USDT"])
    day = (T.ms(T.START) + np.arange(E.N, dtype=np.int64) * P.BAR_MS).astype("datetime64[ms]").astype("datetime64[D]").astype(str)

    def buy(ev):
        m = np.zeros(D["ok"].shape, bool)
        for j, c in ev:
            m[j, c] = True
        return S.play(D, m & D["ok"], cache)
    out = {}
    for kind in KIND:
        ev = [(j, c) for j, c in events(rows, kind, names) if 0 <= j < E.N - 1 and D["ok"][j, c]]
        t, luck = buy(ev), []
        for i in range(DRAWS):
            r, pick = np.random.default_rng(700 + i), []
            for j, c in ev:
                w = [x for x in sorted(lent.get(day[j], ())) if x != c and D["ok"][j, x]]
                pick += [(j, int(r.choice(w)))] if w else []
            luck.append(float(buy(pick)["excess"].mean()))
        far = [float(buy(moved(ev, d))["excess"].mean()) for d in SHIFTS]
        out[kind] = {**judge(kind, t, luck), "luck": luck, "moved": far, "above_moved": [int(sum(t["excess"].mean() > v for v in far)), len(far)],
                     "without_best_1pct": S.C.without_best(t["excess"]), "trades": [[names[int(c)], int(y), round(float(n), 2), round(float(x), 2)] for c, y, n, x in zip(t["c"], t["year"], t["net"], t["excess"])]}
        print(kind, json.dumps({a: b for a, b in out[kind].items() if a not in ("luck", "moved", "trades")}), "\n luck", np.percentile(luck, [10, 50, 90]).round(2), "moved", np.percentile(far, [10, 50, 90]).round(2), flush=True)
    (T.RES / "LENDING.json").write_text(json.dumps({"spec": "lending-borrow-0101-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    if list(sys.argv[1:] if argv is None else argv) == ["run"]:
        run()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
