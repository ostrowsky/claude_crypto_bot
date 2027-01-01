"""BNB held from the notice of a Launchpool to the start of farming, one look at 2024-26 (bnb-launches-look-0101-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 bnb_launches.py parity   the light price table against the bench on 2019-23, no new price
                                              bnb_launches.py look     once
Writes trader/runtime/championship/bnb_parity.json and docs/audit/results/BNB_LAUNCHES.json.
"""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dated_events as M          # noqa: E402

C, E, T, P, BPD = M.C, M.E, M.T, M.P, M.BPD
YEARS, TABLE, PARTS = (2024, 2025, 2026), HERE / "bnb_launches.json", ("2024H1", "2024H2", "2025-26")


@contextmanager
def years():
    old, M.YEARS = M.YEARS, YEARS
    try:
        yield
    finally:
        M.YEARS = old


def events() -> list:
    ms = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)       # noqa: E731
    return [{**e, "release": ms(e["release"]), "deadline": ms(e["deadline"])} for e in json.loads(TABLE.read_text(encoding="utf-8"))["events"]]


def part(month: int) -> str:
    return PARTS[min(month // 6, 2)]


def buyable() -> dict:
    """Purchases by part from the dates alone: twelve hours to the deadline, never two at once."""
    n, free = dict.fromkeys(PARTS, 0), 0
    for v in events():
        b = M.bars(v["release"], v["deadline"])
        if b and b[0] >= free:
            free = b[1]
            d = datetime.fromtimestamp(v["release"] / 1000, timezone.utc)
            n[part((d.year - YEARS[0]) * 12 + d.month - 1)] += 1
    return n


# ------------------------------------------------------------------ prices: opens and the eligibility of the bench, nothing else
def _coin(a):
    import experiment_p6_newdata as X
    sym, core, end = a
    b, out = X.own_bars(sym), []
    if not len(b["t"]):
        return out
    k = (b["t"] >= T.ms(T.START)) & (b["t"] < T.ms(end))
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        if len(g["t"]) < 100 * BPD:
            continue
        s = P.prepare(g)
        ok = np.isfinite(s["sd"]) & (np.asarray(s["low"]) >= 0) & (core | (np.nan_to_num(T._roll(g["q"], 20 * BPD, np.mean) * BPD) >= E.TURN))
        ok[-1] = False
        out.append((int((g["t"][0] - T.ms(T.START)) // P.BAR_MS), np.asarray(s["o"]), ok))
    return out


def prices(end: str) -> dict:
    import experiment_p6_newdata as X
    core = json.loads((HERE.parent / "files/watchlist.json").read_text(encoding="utf-8"))
    names = core + sorted(set(X.own_pairs()) - set(core))
    n = (T.ms(end) - T.ms(T.START)) // P.BAR_MS
    o, ok, last = np.full((n, len(names)), np.nan, np.float32), np.zeros((n, len(names)), bool), np.zeros((n, len(names)), np.int32)
    with Pool(4) as p:
        for c, parts in enumerate(p.imap(_coin, [(s, s in core, end) for s in names], 2)):
            for i, v, k in parts:
                o[i:i + len(v), c], ok[i:i + len(v), c], last[i:i + len(v), c] = v, k, i + len(v)
    f = np.maximum.accumulate(np.where(np.isfinite(o), np.arange(n)[:, None], -1), 0)
    px = np.where(f >= 0, np.take_along_axis(o.astype(float), np.maximum(f, 0), 0), np.nan)
    m = (T.ms(T.START) + np.arange(n, dtype=np.int64) * P.BAR_MS).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    return {"px": px, "ok": ok, "last": last, "names": np.array(names), "month": m, "year": m // 12 + 1970}


# ------------------------------------------------------------------ judgement
def judge(t: dict, moved: list) -> dict:
    with years():
        s = M.score(t)
    w = np.array([part(int(m)) for m in t["month"]])
    s["parts"] = {q: [int((w == q).sum()), float(t["excess"][w == q].mean())] for q in PARTS if (w == q).any()}
    s["cut1"] = float(np.sort(t["excess"])[:-1].mean())
    s["above"] = sum(s["z"] > v for v in moved)
    good = s["p"] >= M.LEVEL and s["net"] > 0 and s["cut1"] > 0 and sum(v > 0 for _, v in s["parts"].values()) >= 2 and s["above"] >= M.ABOVE
    return {**s, "verdict": "PASSED" if good else "NOT_PASSED"}


def refuse(taken: bool, same: bool):
    if taken:
        return "the look was already taken"
    return None if same else "parity comes first"


def _parity_file() -> Path:
    return C.folder() / "bnb_parity.json"


def parity() -> None:
    """The light table must give the published trades of 2019-23."""
    ev, out = [e for e in M.table() if e["kind"] == "HOLD" and e["coin"] == "BNB"], []
    for D in (E.load(), prices(E.END)):
        t = M.trades(D, ev, "DATE", 0, {})
        out.append((len(t["j"]), t["excess"]))
    same = out[0][0] == out[1][0] == 61 and bool(np.allclose(out[0][1], out[1][1], atol=1e-3))
    _parity_file().write_text(json.dumps({"same": same, "n": [v[0] for v in out], "mean": [float(v[1].mean()) for v in out]}), encoding="utf-8")
    print(_parity_file().read_text(encoding="utf-8"))


def look() -> None:
    import provenance as PV
    f, g = T.RES / "BNB_LAUNCHES.json", _parity_file()
    why = refuse(f.exists(), g.exists() and json.loads(g.read_text(encoding="utf-8"))["same"])
    if why:
        sys.exit(why)
    D, ev, cache = prices("2027-01-01"), events(), {}
    with years():
        R = {w: M.trades(D, ev, "DATE", w, cache) for w in (0, *M.WEEKS)}
    Z = [judge(R[w], []) for w in M.WEEKS]
    r, t = judge(R[0], [z["z"] for z in Z]), R[0]
    at = lambda j: str(np.datetime64(int(T.ms(T.START) + (int(j) + 1) * P.BAR_MS), "ms"))[:16]     # noqa: E731
    out = {"spec": "bnb-launches-look-0101-spec.md", **r, "moved_mean": float(np.mean([z["excess"] for z in Z])), "moved_net": float(np.mean([z["net"] for z in Z])),
           "trades": [[at(j), int(x - j - 1) * 4, round(float(n), 2), round(float(e), 2)] for j, x, n, e in zip(t["j"], t["x"], t["net"], t["excess"])], "provenance": PV.block()}
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))


def main(argv=None) -> int:
    import provenance as PV
    a, jobs = sys.argv[1:] if argv is None else argv, {"parity": parity, "look": look}
    if len(a) != 1 or a[0] not in jobs:
        print(__doc__)
        return 0
    PV.require_clean()
    jobs[a[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
