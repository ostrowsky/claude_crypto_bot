"""Aggressive spot buying as an input of START (spot-demand-start-1228-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 spot_demand.py fetch    missing months of the public archive
                                              spot_demand.py run      real history, five shifted demands, five fair histories
Writes trader/runtime/spot_demand/ and docs/audit/results/SPOT_DEMAND.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_features as F           # noqa: E402
import strict_floor as SF         # noqa: E402
import task_ensemble as E         # noqa: E402
import trend_picker as T          # noqa: E402
import trend_wide as W            # noqa: E402

P, YEARS = T.P, E.YEARS
NAMES = ("buy12h", "buy1d", "buy3d", "buy_dev", "buy_dev_down", "trades", "buy1d_market", "buy_dev_market")


def folder() -> Path:
    import experiment_p6_newdata as Q
    d = Q.DATA / "spot_demand"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ data
def fetch() -> None:
    import n_common as N
    names = E.load()["names"].tolist()
    old = F.OUT / "taker"
    with ThreadPoolExecutor(16) as ex, ThreadPoolExecutor(4) as outer:
        def one(s):
            f = folder() / f"{s}.npz"
            m = f.with_name(f.name + ".months.json")
            if not m.exists() and (old / m.name).exists() and (old / f.name).exists():
                shutil.copy(old / f.name, f)
                shutil.copy(old / m.name, m)
            return s, N.fetch_months(f"data/spot/monthly/klines/{s}/4h/", f, F.parse_taker, ("c", "qv", "tq", "n"), ex, "2017-11", "2023-12")
        for n, (s, r) in enumerate(outer.map(one, names), 1):
            if n % 50 == 0 or r["missing"]:
                print(n, s, r, time.strftime("%H:%M"), flush=True)


def of_coin(z: dict, bar) -> np.ndarray:
    """Six numbers known at the close of `bar` (the purchase is at the next open)."""
    return F.taker(z, T.ms(T.START) + (np.asarray(bar, np.int64) + 1) * P.BAR_MS)


def shifted(x, rng) -> np.ndarray:
    n, gap = len(x), 180 * E.BPD
    return np.roll(x, int(rng.integers(gap, n - gap + 1)) if n >= 2 * gap else n // 2, axis=0)


def with_market(x, bar) -> np.ndarray:
    out = [x]
    for k in (1, 3):
        ok = np.isfinite(x[:, k])
        s, n = (np.bincount(bar[ok], w, bar.max() + 1) for w in (x[ok, k], None))
        out.append((s / np.where(n > 0, n, np.nan))[bar][:, None])
    return np.concatenate(out, 1)


def demand(D: dict, shift: int = 0) -> np.ndarray:
    x, rng = np.full((len(D["bar"]), 6), np.nan, np.float32), np.random.default_rng(shift)
    for c in np.unique(D["coin"]):
        k, z = np.flatnonzero(D["coin"] == c), F._npz(folder() / f"{D['names'][c]}.npz")
        if z is not None and len(z["t"]):
            k = k[np.argsort(D["bar"][k])]
            v = of_coin(z, D["bar"][k])
            x[k] = shifted(v, rng) if shift else v
    return with_market(x, D["bar"]).astype(np.float32)


# ------------------------------------------------------------------ models
def scores(D: dict, X):
    """Score of every row and the floor of every bar; mean of five seeds, in-year forecasts only."""
    bar, coin, C = D["bar"], D["coin"], len(D["names"])
    S, floor, top = np.full((E.N, C), np.nan, np.float32), np.full(E.N, np.nan), {}
    for y in YEARS:
        a, lo, hi = E.at(f"{y}-01-01") - T.FLOOR_DAYS * E.BPD, E.at(f"{y}-01-01"), E.at(f"{y + 1}-01-01")
        k = (coin < D["core"]) & W.train_rows(bar, y) & np.isfinite(D["early"])
        r = np.flatnonzero((bar >= a) & (bar < hi))
        M = [E.model(False, X[k], D["early"][k], s) for s in E.SEEDS]
        v = E._fill(np.full((hi - a, C), np.nan), bar[r] - a, coin[r], np.mean([m.predict_proba(X[r])[:, 1] for m in M], 0))
        S[lo:hi], floor[lo:hi] = v[lo - a:], E.floors(v[:, :D["core"]], 1.5)[lo - a:]
        top[y] = np.mean([m.feature_importances_ for m in M], 0)
    return S, floor, top


def picks(U: dict, S, floor) -> list:
    span = (np.arange(E.N) >= E.at(f"{YEARS[0]}-01-01"))[:, None] & U["ok"]
    with np.errstate(invalid="ignore"):
        return E.take(span & (S >= floor[:, None]), U["stop"])


def ic(U: dict, S) -> np.ndarray:
    """Rank correlation of score and money inside every sixth bar, NaN below 30 coins."""
    out = np.full(E.N, np.nan)
    for j in range(E.at(f"{YEARS[0]}-01-01"), E.N, E.BPD):
        k = U["ok"][j] & np.isfinite(S[j])
        if k.sum() >= 30:
            out[j] = np.corrcoef(S[j, k].argsort().argsort(), U["money"][j, k].argsort().argsort())[0, 1]
    return out


def compare(U: dict, now: tuple, new: tuple) -> dict:
    r = SF.result({"net": U["net"], "early": U["early"]}, {SF.NOW: picks(U, *now), SF.STRICT: picks(U, *new)}, U["core"])
    a, b = ic(U, new[0]), ic(U, now[0])
    k = np.isfinite(a) & np.isfinite(b)
    return {"gain": r["gain"], "demand": r["strict"], "now": r["now"], "all_removed": r["all_removed"], "false_removed": r["false_removed"],
            "ic": {"demand": float(a[k].mean()), "now": float(b[k].mean()), "gain": E.gain((a - b)[k], U["month"][k], U["year"][k])}}


def passes(r: dict, fair: list, shift: list) -> bool:
    g = r["gain"]
    return (g["p"] >= T.LEVEL and sum(v > 0 for v in g["years"].values()) >= 3 and all(sum(g["gain"] > v for v in z) >= 4 for z in (fair, shift))
            and r["demand"]["p"] >= T.LEVEL and r["demand"]["net"] > 0)


def history(world: int, shifts=()) -> tuple:
    D = E.rows(world)
    X, Z = D["X"], demand(D)
    print("world", world, "rows", len(X), "with demand", round(float(np.isfinite(Z[:, 1]).mean()), 3), flush=True)
    now, new = scores(D, X)[:2], scores(D, np.column_stack([X, Z]))
    other = [scores(D, np.column_stack([X, demand(D, s)]))[:2] for s in shifts]
    del D["X"]
    U = E.unpack(D)
    names = [*T.OWN, *T.MARKET, *NAMES]
    top = {y: [[names[i], round(float(v[i]), 1)] for i in np.argsort(-v)[:10]] + [["all eight", round(float(v[-8:].sum()), 1)]] for y, v in new[2].items()}
    return compare(U, now, new[:2]), [compare(U, now, q) for q in other], top


def run() -> None:
    import provenance as PV
    r, S, top = history(0, (1, 2, 3, 4, 5))
    print("real history done", flush=True)
    short = lambda q: {**q["gain"], "ic": q["ic"]["gain"]["gain"]}                        # noqa: E731
    fair = [short(history(w)[0]) for w in E.WORLDS]
    a, b = [q["gain"] for q in fair], [q["gain"]["gain"] for q in S]
    out = {"verdict": "PASSED" if passes(r, a, b) else "NOT_PASSED", "above_fair": sum(r["gain"]["gain"] > v for v in a), "above_shifted": sum(r["gain"]["gain"] > v for v in b),
           "real": r, "top": top, "fair": fair, "shifted": [short(q) for q in S]}
    (T.RES / "SPOT_DEMAND.json").write_text(json.dumps({"spec": "spot-demand-start-1228-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a == ["fetch"]:
        fetch()
    elif a == ["run"]:
        PV.require_clean()
        run()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
