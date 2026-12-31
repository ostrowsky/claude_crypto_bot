"""Events whose date is known in advance (dated-events-0101-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 dated_events.py run
Reads trader/dated_events.json and the bench, writes docs/audit/results/DATED_EVENTS.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402

E, T, P, BPD = C.E, C.T, C.P, C.BPD
HOUR, WEEK = 3_600_000, 7 * BPD
YEARS, KINDS, EXITS = (2019, 2020, 2021, 2022, 2023), ("HOLD", "SWAP", "FED"), ("DATE", "B")
WEEKS = [w for w in range(-26, 27) if abs(w) >= 2]
TABLE = HERE / "dated_events.json"
LEVEL, LEAST, ABOVE = .8, 8, 40
MEETINGS = ("2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11 2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16 "
            "2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 "
            "2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13").split()


# ------------------------------------------------------------------ time
def bars(release: int, deadline: int):
    """Purchase = first 4h open at least five minutes after the release, sale = last open at or before the deadline; None if less than 12 h lie between."""
    z = T.ms(T.START)
    e = -((z - release - 300_000) // P.BAR_MS)
    return (int(e), int((deadline - z) // P.BAR_MS)) if deadline - (z + e * P.BAR_MS) >= 12 * HOUR else None


def statement(day: str) -> int:
    """14:00 New York in ms UTC."""
    d = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    sunday = lambda m, k: (lambda f: f + timedelta(days=(6 - f.weekday()) % 7 + 7 * (k - 1)))(datetime(d.year, m, 1, tzinfo=timezone.utc))     # noqa: E731
    return int((d + timedelta(hours=18 if sunday(3, 2) <= d < sunday(11, 1) else 19)).timestamp() * 1000)


def fed_bars(t: int) -> tuple:
    """Last open a day before the statement, last open before it, first open after it."""
    z = T.ms(T.START)
    return int((t - 24 * HOUR - z) // P.BAR_MS), int((t - z) // P.BAR_MS), int(-((z - t - 300_000) // P.BAR_MS))


# ------------------------------------------------------------------ trades
def _sold(D: dict, j: int, c: int, cache: dict) -> int:
    k = ("B", j, c)
    if k not in cache:
        cache[k] = max(max(C.sale(D, j, c, "B")), j + 1)
    return cache[k]


def _pack(out: list, D: dict) -> dict:
    q = ("j", "c", "x", "net", "excess")
    t = {k: np.array(v) for k, v in zip(q, zip(*out))} if out else {k: np.zeros(0) for k in q}
    j = t["j"].astype(int)
    return {**t, "year": D["year"][j], "month": D["month"][j] - (YEARS[0] - 1970) * 12}


def trades(D: dict, events: list, exit_: str, weeks: int, cache: dict) -> dict:
    at, n, free, out = {str(s): i for i, s in enumerate(D["names"])}, len(D["px"]), {}, []
    for v in sorted(events, key=lambda v: v["release"]):
        c, b = at.get(v["coin"] + "USDT"), bars(v["release"], v["deadline"])
        if c is None or b is None:
            continue
        e, x = (i + weeks * WEEK for i in b)
        if e < 1 or x >= n or D["year"][e - 1] not in YEARS or not D["ok"][e - 1, c] or e < free.get(c, 0):
            continue
        x = min(x, int(D["last"][e - 1, c]) - 1) if exit_ == "DATE" else _sold(D, e - 1, c, cache)
        free[c] = x
        k = (e, x)
        if k not in cache:
            cache[k] = C.ordinary(D, e, x)
        net = 100 * (float(D["px"][x, c]) / float(D["px"][e, c]) * P.KEEP - 1)
        out.append((e - 1, c, x, net, net - cache[k]))
    return _pack(out, D)


def fed(D: dict, exit_: str, weeks: int, cache: dict) -> dict:
    """{meeting: (bar, net of all eligible coins)}"""
    out = {}
    for d in MEETINGS:
        e, x, b = (i + weeks * WEEK for i in fed_bars(statement(d)))
        if e < 1 or b >= len(D["px"]) - 1 or D["year"][e - 1] not in YEARS or D["year"][b - 1] not in YEARS:
            continue
        if exit_ == "DATE":
            out[d] = e - 1, C.ordinary(D, e, x)
        else:
            w = np.flatnonzero(D["ok"][b - 1])
            s = np.array([_sold(D, b - 1, int(c), cache) for c in w])
            out[d] = b - 1, 100 * float((D["px"][s, w] / D["px"][b, w]).mean() * P.KEEP - 1)
    return out


# ------------------------------------------------------------------ judgement
def score(t: dict) -> dict:
    n = len(t["j"])
    if n < 5:
        return {"n": n, "z": -99., "p": 0., "net": -99., "excess": -99., "cut3": -99., "80": [-99., -99.], "years": {}, "size": {}}
    size = 12 * len(YEARS)
    d = C.draws(np.bincount(t["month"], t["excess"], size)[None], np.bincount(t["month"], minlength=size)[None].astype(float))[:, 0]
    k = {y: t["year"] == y for y in YEARS}
    return {"n": n, "z": float(t["excess"].mean() / d.std()), "p": float((d > 0).mean()), "net": float(t["net"].mean()), "excess": float(t["excess"].mean()), "cut3": float(np.sort(t["excess"])[:-3].mean()),
            "80": np.percentile(d, [10, 90]).round(3).tolist(), "sees": round(float(1.683 * d.std()), 3), "median": float(np.median(t["net"])), "won": 100 * float((t["net"] > 0).mean()),
            "years": {y: float(t["excess"][v].mean()) for y, v in k.items() if v.any()}, "size": {y: int(v.sum()) for y, v in k.items()}}


def passed(s: dict, luck: list) -> bool:
    y = [s["years"][k] for k, n in s["size"].items() if n >= LEAST]
    return bool(s["p"] >= LEVEL and len(y) >= 3 and sum(v <= 0 for v in y) <= 1 and s["net"] > 0 and s["cut3"] > 0 and sum(s["z"] > v for v in luck) >= ABOVE)


def table() -> list:
    ms = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)       # noqa: E731
    return [{**e, "release": ms(e["release"]), "deadline": ms(e["deadline"])} for e in json.loads(TABLE.read_text(encoding="utf-8"))["events"]]


def run() -> None:
    import provenance as PV
    PV.require_clean()
    D, ev, cache, R = E.load(), table(), {}, {}
    F = {x: {w: fed(D, x, w, cache) for w in (0, *WEEKS)} for x in EXITS}
    print(time.strftime("%H:%M"), "FED ready", flush=True)
    for w in (0, *WEEKS):
        for x in EXITS:
            for k in ("HOLD", "SWAP"):
                R[w, f"{k}|{x}"] = trades(D, [e for e in ev if e["kind"] == k], x, w, cache)
            usual = {d: np.mean([F[x][v][d][1] for v in WEEKS if d in F[x][v]]) for d in MEETINGS}
            R[w, f"FED|{x}"] = _pack([(j, -1, 0, net, net - usual[d]) for d, (j, net) in F[x][w].items()], D)
    S = {k: score(t) for k, t in R.items()}
    names = [f"{k}|{x}" for k in KINDS for x in EXITS]
    luck = [max(S[w, n]["z"] for n in names) for w in WEEKS]
    out = {n: {**S[0, n], "above": sum(S[0, n]["z"] > v for v in luck), "above_own": sum(S[0, n]["z"] > S[w, n]["z"] for w in WEEKS), "moved_mean": float(np.mean([S[w, n]["excess"] for w in WEEKS])),
               "verdict": "PASSED" if passed(S[0, n], luck) else "NOT_PASSED"} for n in names}
    t = R[0, "HOLD|DATE"]
    bnb = [str(s) for s in D["names"]].index("BNBUSDT")
    out["HOLD parts"] = {g: score({q: v[k] for q, v in t.items()}) for g, k in (("BNB", t["c"] == bnb), ("others", t["c"] != bnb))}
    (T.RES / "DATED_EVENTS.json").write_text(json.dumps({"spec": "dated-events-0101-spec.md", "events": len(ev), "luck": luck, "result": out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    if list(sys.argv[1:] if argv is None else argv) == ["run"]:
        run()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
