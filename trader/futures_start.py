"""Futures positioning as an input of START (futures-start-1230-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 futures_start.py fetch    missing days of the public archive, 2021-12..2023-12
                                              futures_start.py table    six numbers for every bar of every pair
                                              futures_start.py run      real history, five shifted ones, five fair ones
Writes trader/runtime/futures_start/ and docs/audit/results/FUTURES_START.json. Nothing after 2023 is read.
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

import p6_features as F           # noqa: E402
import strict_floor as SF         # noqa: E402
import task_ensemble as E         # noqa: E402
import trend_picker as T          # noqa: E402

P, FROM = T.P, E.at("2021-12-09")
KEYS = ("oi", "top_pos", "ls_all", "taker")
NAMES = ("oi1d", "oi3d", "funding3d", "top1d", "accounts", "taker1d", "oi1d_market", "funding_market")


def folder() -> Path:
    import experiment_p6_newdata as Q
    d = Q.DATA / "futures_start"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ data
def days(bar) -> set:
    """Archive days needed for these bars: their own and eight before, 2021-12-01..2023-12-31."""
    base = datetime.fromtimestamp(T.ms(T.START) / 1000, timezone.utc).date()
    d = {(base + timedelta(int(x) - k)).isoformat() for x in np.unique(np.asarray(bar)[np.asarray(bar) >= FROM] // E.BPD) for k in range(9)}
    return {x for x in d if "2021-12-01" <= x <= "2023-12-31"}


def _stores() -> list:
    return [F.OUT.parent / "metrics_um", F.OUT / "metrics_um", folder() / "metrics_um"]


def fetch() -> None:
    import metrics_store as MS
    with np.load(E.folder() / "w0.npz") as z:
        bar, coin, names = z["bar"], z["coin"], z["names"].tolist()
    perp, jobs = F.perps(), {}
    for c, s in enumerate(names):
        if s in perp:
            have = set()
            for q in _stores():
                f = q / f"{perp[s]}.days.json"
                have |= set(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else set()
            d = days(bar[coin == c]) - have
            if d:
                jobs[perp[s]] = sorted(d)
    print("perps", len(jobs), "days", sum(map(len, jobs.values())), flush=True)
    MS.STORE = _stores()[2]
    print(MS.fetch(jobs, workers=32, log=lambda *a: print(*a, flush=True)))


def of_coin(m, f, bar) -> np.ndarray:
    """Six numbers known at the close of `bar` (the purchase is at the next open)."""
    return F.futures(m, f, T.ms(T.START) + (np.asarray(bar, np.int64) + 1) * P.BAR_MS)


def table() -> None:
    names = E.load()["names"].tolist()
    perp, Z = F.perps(), np.full((E.N - FROM, len(names), 6), np.nan, np.float32)
    for c, s in enumerate(names):
        if s not in perp:
            continue
        m = None
        for q in _stores():
            m = F._join(m, F._npz(q / f"{perp[s]}.npz"), KEYS)
        with np.errstate(all="ignore"):
            Z[:, c] = of_coin(m, F._npz(F.OUT / "funding" / f"{perp[s]}.npz"), np.arange(FROM, E.N))
        if c % 50 == 0:
            print(c, s, time.strftime("%H:%M"), flush=True)
    Z[~np.isfinite(Z)] = np.nan
    np.savez(folder() / "table.npz", Z=Z, names=np.array(names))
    print("known", np.isfinite(Z).mean((0, 1)).round(3).tolist())


def shifted(x, rng) -> np.ndarray:
    """The known rows move in time, the unknown stay unknown."""
    k, y, gap = np.flatnonzero(np.isfinite(x).any(1)), x.copy(), 180 * E.BPD
    if len(k):
        n = len(k)
        y[k] = np.roll(x[k], int(rng.integers(gap, n - gap + 1)) if n >= 2 * gap else n // 2, axis=0)
    return y


def with_market(x, bar) -> np.ndarray:
    out = [x]
    for k in (0, 2):
        ok = np.isfinite(x[:, k])
        s, n = np.bincount(bar[ok], x[ok, k], bar.max() + 1), np.bincount(bar[ok], None, bar.max() + 1)
        with np.errstate(all="ignore"):
            out.append((s / np.where(n > 0, n, np.nan))[bar][:, None])
    return np.concatenate(out, 1)


def inputs(D: dict, Q: dict, shift: int = 0) -> np.ndarray:
    x, rng, at = np.full((len(D["bar"]), 6), np.nan, np.float32), np.random.default_rng(shift), {s: i for i, s in enumerate(Q["names"].tolist())}
    for c, s in enumerate(D["names"].tolist()):
        k = np.flatnonzero((D["coin"] == c) & (D["bar"] >= FROM))
        if len(k) and s in at:
            z = Q["Z"][:, at[s]]
            x[k] = (shifted(z, rng) if shift else z)[D["bar"][k] - FROM]
    return with_market(x, D["bar"]).astype(np.float32)


# ------------------------------------------------------------------ models
def quarters() -> list:
    e = ("2022-10-01", "2023-01-01", "2023-04-01", "2023-07-01", "2023-10-01")
    b = [*map(E.at, e), E.N]
    return list(zip(b, b[1:]))


def train_rows(bar, lo: int) -> np.ndarray:
    return (bar < lo - T.PURGE * E.BPD) & (bar % 3 == 0)


def scores(D: dict, X):
    """Score of every row and the floor of every bar; mean of five seeds, forecasts of the quarter only."""
    bar, coin, C = D["bar"], D["coin"], len(D["names"])
    S, floor, top = np.full((E.N, C), np.nan, np.float32), np.full(E.N, np.nan), []
    for lo, hi in quarters():
        a = lo - T.FLOOR_DAYS * E.BPD
        k, r = (coin < D["core"]) & train_rows(bar, lo) & np.isfinite(D["early"]), np.flatnonzero((bar >= a) & (bar < hi))
        M = [E.model(False, X[k], D["early"][k], s) for s in E.SEEDS]
        v = E._fill(np.full((hi - a, C), np.nan), bar[r] - a, coin[r], np.mean([m.predict_proba(X[r])[:, 1] for m in M], 0))
        f = E.floors(v[:, :D["core"]], 1.5)
        f = np.r_[f, np.full(hi - a - len(f), np.nan)]
        S[lo:hi], floor[lo:hi] = v[lo - a:], f[lo - a:]
        top.append(np.mean([m.feature_importances_ for m in M], 0))
    return S, floor, top


def picks(U: dict, S, floor) -> list:
    span = (np.arange(E.N) >= quarters()[0][0])[:, None] & U["ok"]
    with np.errstate(invalid="ignore"):
        return E.take(span & (S >= floor[:, None]), U["stop"])


def ic(U: dict, S) -> np.ndarray:
    """Rank correlation of score and money inside every sixth bar, NaN below 30 coins."""
    out = np.full(E.N, np.nan)
    for j in range(quarters()[0][0], E.N, E.BPD):
        k = U["ok"][j] & np.isfinite(S[j])
        if k.sum() >= 30:
            out[j] = np.corrcoef(S[j, k].argsort().argsort(), U["money"][j, k].argsort().argsort())[0, 1]
    return out


def compare(U: dict, now: tuple, new: tuple) -> dict:
    p, q = picks(U, *new), picks(U, *now)
    r = SF.result({"net": U["net"], "early": U["early"]}, {SF.STRICT: p, SF.NOW: q}, U["core"])

    def cols(v):                                                  # quarters in the place of years
        m = SF.W.months(np.array(v)[:, 0])
        return T.against(U["net"], v).astype(float), m, m // 3 - 211 + 1                    # 2022 Q4 -> 1
    a, b = ic(U, new[0]), ic(U, now[0])
    k = np.isfinite(a) & np.isfinite(b)
    return {"gain": E.gain(*cols(p), cols(q)), "futures": r["strict"], "now": r["now"], "all_removed": r["all_removed"], "false_removed": r["false_removed"],
            "ic": {"futures": float(a[k].mean()), "now": float(b[k].mean()), "gain": E.gain((a - b)[k], U["month"][k], U["year"][k])}}


def passes(r: dict, fair: list, shift: list) -> bool:
    g = r["gain"]
    return (g["p"] >= T.LEVEL and sum(v > 0 for v in g["years"].values()) >= 3 and all(sum(g["gain"] > v for v in z) >= 4 for z in (fair, shift))
            and r["futures"]["p"] >= T.LEVEL and r["futures"]["net"] > 0)


def history(world: int, Q: dict, shifts=()) -> tuple:
    D = E.rows(world)
    X, Z = D["X"], inputs(D, Q)
    late = D["bar"] >= FROM
    known = [round(float(np.isfinite(Z[late, i]).mean()), 3) for i in range(6)]
    print("world", world, "rows", len(X), "known since 2021-12", known, time.strftime("%H:%M"), flush=True)
    now, new = scores(D, X)[:2], scores(D, np.column_stack([X, Z]))
    other = [scores(D, np.column_stack([X, inputs(D, Q, s)]))[:2] for s in shifts]
    del D["X"]
    U = E.unpack(D)
    names = [*T.OWN, *T.MARKET, *NAMES]
    top = [[[names[i], round(float(v[i]), 1)] for i in np.argsort(-v)[:10]] + [["all eight", round(float(v[-8:].sum()), 1)]] for v in new[2]]
    return compare(U, now, new[:2]), [compare(U, now, q) for q in other], top, known


def run() -> None:
    import provenance as PV
    Q = F._npz(folder() / "table.npz")
    r, S, top, known = history(0, Q, (1, 2, 3, 4, 5))
    print("real history done", flush=True)
    short = lambda q: {**q["gain"], "ic": q["ic"]["gain"]["gain"]}                        # noqa: E731
    fair = [short(history(w, Q)[0]) for w in E.WORLDS]
    a, b = [q["gain"] for q in fair], [q["gain"]["gain"] for q in S]
    out = {"verdict": "PASSED" if passes(r, a, b) else "NOT_PASSED", "above_fair": sum(r["gain"]["gain"] > v for v in a), "above_shifted": sum(r["gain"]["gain"] > v for v in b),
           "real": r, "known": known, "top": top, "fair": fair, "shifted": [short(q) for q in S]}
    (T.RES / "FUTURES_START.json").write_text(json.dumps({"spec": "futures-start-1230-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(out))


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    jobs = {"fetch": fetch, "table": table, "run": run}
    if len(a) != 1 or a[0] not in jobs:
        print(__doc__)
        return 0
    if a[0] == "run":
        PV.require_clean()
    jobs[a[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
