"""Histories in which nothing is predictable, and the verdicts judged again with them (shuffle-defect-1226-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -X utf8 fair_game.py market | entry | picker | cascade | wide
Reads the 15m archive; writes trader/runtime/fair_game/ and docs/audit/results/FAIR_GAME_*.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

FIRST_WORLD, _M = 1001, []


def folder() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "fair_game"
    d.mkdir(exist_ok=True)
    return d


def market():
    """(first slot, mean log return of all pairs at every 4h slot)."""
    if not _M:
        with np.load(folder() / "market.npz") as z:
            _M.append((int(z["first"]), z["m"]))
    return _M[0]


def build_market() -> None:
    import experiment_p6_newdata as E
    a, b = (int(np.datetime64(d, "ms").astype(np.int64) // P.BAR_MS) for d in ("2017-08-01", "2026-01-01"))
    s, n = np.zeros(b - a), np.zeros(b - a)
    for sym in E.own_pairs():
        x = E.own_bars(sym)
        if len(x["t"]) < 2:
            continue
        k = x["t"] // P.BAR_MS - a
        g = np.flatnonzero((np.diff(k) == 1) & (k[1:] >= 0) & (k[1:] < b - a)) + 1
        s[k[g]] += np.log(x["c"][g] / x["c"][g - 1])
        n[k[g]] += 1
    np.savez(folder() / "market.npz", first=a, m=np.where(n >= 5, s / np.maximum(n, 1), 0.))
    print("slots", b - a, "with a market", int((n >= 5).sum()))


def _lncosh(x):
    x = np.abs(x)
    return x + np.log1p(np.exp(-2 * x)) - np.log(2)


def fair(b: dict, world: int, mk=None) -> dict:
    """Random sign for the market part and for the own part of every bar; expected simple return of each bar is zero.
    Worlds 2001-2999 keep the real market part, 3001-3999 the real own part (predictability-map-1227-spec.md)."""
    first, m = market() if mk is None else mk
    k = b["t"] // P.BAR_MS - first
    size, m = len(m), m[k]
    r = np.log(b["c"] / np.r_[b["o"][0], b["c"][:-1]])
    e = r - m
    own = int.from_bytes(hashlib.sha256(b["c"][:50].tobytes() + b["t"][:1].tobytes()).digest()[:8], "big")
    common = np.random.default_rng((world, 77)).integers(0, 2, size)[k] * 2 - 1
    x = common * m + (np.random.default_rng((world, own)).integers(0, 2, len(r)) * 2 - 1) * e
    drift_m, drift_e = _lncosh(m), _lncosh(e)
    if world // 1000 == 2:
        x, drift_m = x + (1 - common) * m, 0.
    elif world // 1000 == 3:
        x, drift_e = common * m + e, 0.
    top, bot = np.log(b["h"] / np.maximum(b["o"], b["c"])), np.log(np.minimum(b["o"], b["c"]) / b["l"])
    turned = (x < 0) != (r < 0)
    top, bot = np.maximum(np.where(turned, bot, top), 0), np.maximum(np.where(turned, top, bot), 0)
    c = b["o"][0] * np.exp(np.cumsum(x - drift_m - drift_e))
    o = np.r_[b["o"][0], c[:-1]]
    return {"t": b["t"], "q": b["q"], "o": o, "c": c, "h": np.maximum(o, c) * np.exp(top), "l": np.minimum(o, c) * np.exp(-bot)}


# ------------------------------------------------------------------ judged again
def save(name: str, out: dict) -> None:
    import experiment_p6_newdata as E
    import provenance as PV
    (E.RES / f"FAIR_GAME_{name}.json").write_text(json.dumps({"spec": "shuffle-defect-1226-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(name, json.dumps(out), flush=True)


def recorded(name: str) -> dict:
    import experiment_p6_newdata as E
    return json.loads((E.RES / f"{name}.json").read_text(encoding="utf-8"))


def entry() -> None:
    from multiprocessing import Pool
    import entry_model as M
    V = []
    with Pool(5) as p:
        for w in range(FIRST_WORLD, FIRST_WORLD + 5):
            M.build(w, p)
    for w in range(FIRST_WORLD, FIRST_WORLD + 5):
        D = M.load(w)
        e, g = [], []
        for y in M.YEARS:
            i = np.flatnonzero((D["t"] >= M.ms(f"{y}-01-01")) & (D["t"] < M.ms(f"{y + 1}-01-01")))
            g.append(i)
            e.append(np.mean([M.fit(D, y, s).predict(D["X"][i]) for s in (1, 2, 3)], 0))
        i, s = np.concatenate(g), np.concatenate(e)
        k = M.pick(D["t"][i] // P.BAR_MS, D["coin"][i], D["end"][i] // P.BAR_MS, s)
        V.append(float(M.minus_day(D["t"][i], D["net"][i])[k].mean()))
        print(w, V[-1], flush=True)
    se = float(np.std(V, ddof=1) / len(V) ** .5)
    save("ENTRY", {"edge": V, "mean": float(np.mean(V)), "se": se, "fair": bool(abs(np.mean(V)) <= 2 * se)})


def picker() -> None:
    import trend_picker as T
    R = []
    for w in range(5):
        T.WINDOWS[f"fair{w}"] = ("2026-01-01", (2024, 2025), FIRST_WORLD + w)
        T.build(f"fair{w}")
        r = T.judge(T.load(f"fair{w}"), "START", (2024, 2025))
        R.append({k: r[k] for k in ("n", "early_minus", "money", "p_money", "net")})
        print(w, R[-1], flush=True)
    real = recorded("TREND_PICKER_LOOK")["result"]["money"]
    save("PICKER", {"real_money": real, "fair": R, "above": sum(real > r["money"] for r in R)})


def cascade() -> None:
    import alert_cascade as A
    R = [A.judge_world(0)]
    for w in range(FIRST_WORLD, FIRST_WORLD + 5):
        A.build(w)
        R.append(A.judge_world(w))
    save("CASCADE", {"answers": A.answers(R), "gain_cycles": [r["keep_50"]["cycles_kept"] - r["keep_50"]["cycles_random"] for r in R]})


def wide() -> None:
    from multiprocessing import Pool
    import wide_hold as W
    with Pool(5) as p:
        R = [W.world(w, p) for w in range(FIRST_WORLD, FIRST_WORLD + 20)]
    real = recorded("WIDE_HOLD")["real"]
    save("WIDE", {k: {"real": real[k], "fair": [r[k] for r in R], "rank": float(np.mean([real[k] > r[k] for r in R]))} for k in ("money", "money_minus_B", "net", "net_B")})


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    jobs = {"market": build_market, "entry": entry, "picker": picker, "cascade": cascade, "wide": wide}
    if len(a) != 1 or a[0] not in jobs:
        print(__doc__)
        return 0
    PV.require_clean()
    jobs[a[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
