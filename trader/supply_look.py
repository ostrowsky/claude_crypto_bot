"""Coins with new supply left out of START, one look at 2024-26 (supply-look-0101-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 supply_look.py data     supply table and its identity check, no outcome is read
                                              supply_look.py look     once
Reads trader/runtime/supply/raw2426/, writes trader/runtime/supply/look.npz and docs/audit/results/SUPPLY_LOOK.json.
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

import strict_floor as F          # noqa: E402
import supply as S                # noqa: E402

E, T, T26, W, P, BPD = S.E, S.T, F.T26, F.W, S.P, S.BPD
DAY0, DAYS, MAIN, SECOND, YEARS, NEED = "2023-06-04", 1302, .05, 2., F.YEARS, 2


def folder() -> Path:
    return E.folder().parent / "supply"


# ------------------------------------------------------------------ data without outcomes
def panel(names: list) -> dict:
    """Opens of the 4h bars and the end of every contiguous series."""
    import experiment_p6_newdata as X
    T26.use_new_store()
    n = E.at(T26.TO)
    o, last = np.full((n, len(names)), np.nan), np.zeros((n, len(names)), np.int32)
    for c, s in enumerate(names):
        b = X.own_bars(s)
        k = (b["t"] >= T.ms(T.START)) & (b["t"] < T.ms(T26.TO))
        for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
            if len(g["t"]) >= 100 * BPD:
                i = int((g["t"][0] - T.ms(T.START)) // P.BAR_MS)
                o[i:i + len(g["t"]), c], last[i:i + len(g["t"]), c] = g["o"], i + len(g["t"])
    return {"o": o, "last": last}


def choose(names: list, assets: list, price, opens, supply) -> tuple:
    """Supply of every coin: of the assets with its ticker the one that agrees with its price on most common days; other days are empty."""
    out, who = np.full((len(price), len(names)), np.nan), {}
    for c, s in enumerate(names):
        best = 0
        for i, a in enumerate(assets):
            if S.OTHER.get(a, a.split("_")[0].upper()) + "USDT" != s:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                same = np.abs(np.log(price[:, i] / opens[:, c])) <= .15
            if same.sum() > max(best, .5 * (np.isfinite(price[:, i]) & np.isfinite(opens[:, c])).sum()):
                best, who[s] = int(same.sum()), a
                out[:, c] = np.where(same | (np.isfinite(supply[:, i]) & ~np.isfinite(opens[:, c])), supply[:, i], np.nan)
    return out, who


def source() -> tuple:
    X = collections.defaultdict(dict)
    for f in sorted((folder() / "raw2426").glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8"))["data"]:
            a, p = float(r.get("CapMrktEstUSD") or 0), float(r.get("PriceUSD") or 0)
            k = int((T.ms(r["time"][:10]) - T.ms(DAY0)) // S.DAY)
            if a > 0 and p > 0 and 0 <= k < DAYS:
                X[r["asset"]][k] = (a / p, p)
    A = sorted(X)
    s, p = np.full((DAYS, len(A)), np.nan), np.full((DAYS, len(A)), np.nan)
    for i, a in enumerate(A):
        for k, v in X[a].items():
            s[k, i], p[k, i] = v
    return A, s, p


def data() -> None:
    names = T26.coins() + W.outside()
    B = panel(names)
    A, s, p = source()
    bar = E.at(DAY0) + BPD * (np.arange(DAYS) + 1)
    opens = np.where((bar < len(B["o"]))[:, None], B["o"][np.minimum(bar, len(B["o"]) - 1)], np.nan)
    d, who = choose(names, A, p, opens, s)
    np.savez_compressed(folder() / "look.npz", names=np.array(names), daily=d, **B)
    w = S.weekly(d)
    q = S.numbers(w)
    trade = np.isfinite(opens[::7])
    known = np.isfinite(q["i4"]) & trade
    print("assets", len(A), "coins with a supply", len(who), "renamed", {k: v for k, v in who.items() if v.upper() + "USDT" != k})
    for y in YEARS:
        r = slice(*(int((T.ms(f"{v}-01-01") - T.ms(DAY0)) // (7 * S.DAY)) + 1 for v in (y, y + 1)))
        k = known[r]
        with np.errstate(invalid="ignore"):
            print(y, "traded coin-weeks", int(trade[r].sum()), "known", round(100 * k.sum() / trade[r].sum(), 1), "jump", round(100 * (q["bad"][r] & k).sum() / k.sum(), 1),
                  *(f">={t}: {100 * ((q['i4'][r] >= t) & ~q['bad'][r] & k).sum() / k.sum():.1f}" for t in (MAIN, SECOND)), "no step in 16 weeks", round(100 * ((q["steps"][r] == 0) & k).sum() / k.sum(), 1))


# ------------------------------------------------------------------ the look
def start(V: dict, D: dict, O: dict, own: dict, liquid) -> np.ndarray:
    """Every bar and coin at which the live rule would buy: the scores and the floor of strict_floor.py."""
    n, c0 = len(D["net"]), D["net"].shape[1]
    hit = np.zeros(V["net"].shape, bool)
    for y in YEARS:
        a, b = E.at(f"{y}-01-01") - T.FLOOR_DAYS * BPD, min(E.at(f"{y + 1}-01-01"), n)
        k = W.train_rows(own["bar"], y) & np.isfinite(own["early"])
        m = W.fit("START", own["X"][k], own["early"][k])
        Z = np.full((b - a, V["net"].shape[1]), np.nan)
        g = np.isfinite(D["net"][a:b])
        Z[:, :c0][g] = W.predict("START", m, D["X"][a:b][g])
        r = np.flatnonzero(liquid & (O["bar"] >= a) & (O["bar"] < b))
        Z[O["bar"][r] - a, c0 + O["coin"][r]] = W.predict("START", m, O["X"][r])
        with np.errstate(invalid="ignore"):
            hit[a:b] |= Z >= F.floor(Z[:, :c0], F.NOW)[:, None]
        print("scored", y, flush=True)
    return hit


def bench(V: dict, names: list, z) -> dict:
    """The dictionary championship.play reads, from the 2024-26 tables."""
    n = min(len(V["net"]), len(z["o"]))
    if np.isfinite(V["net"][n:]).any():
        raise SystemExit("outcomes after the last candle")
    V = {k: v[:n] for k, v in V.items()}
    if [str(s) for s in z["names"]] != names:
        raise SystemExit("the supply table has other coins")
    o = z["o"][:n]
    f = np.maximum.accumulate(np.where(np.isfinite(o), np.arange(n)[:, None], -1), 0)
    ok = np.isfinite(V["net"]) & np.isfinite(np.r_[o[1:], o[:1]])
    ok[-1] = False
    m = W.months(np.arange(n))
    return {"ok": ok, "px": np.where(f >= 0, np.take_along_axis(o, np.maximum(f, 0), 0), np.nan), "last": z["last"][:n], "stop": V["stop"], "early": V["early"], "month": m, "year": m // 12 + 1970}


def refuse(taken: bool):
    return "the look was already taken" if taken else None


def judge(a: dict, k: dict, skipped, luck: list) -> dict:
    s = {**S.judge_filter(a, k, skipped), "need": NEED}
    return {**s, "above": sum(s["gain"] > v for v in luck), "luck": luck, "verdict": "PASSED" if S.passed(s, luck) else "NOT_PASSED"}


def look() -> None:
    import provenance as PV
    PV.require_clean()
    f = T.RES / "SUPPLY_LOOK.json"
    if refuse(f.exists()):
        sys.exit(refuse(True))
    D0, O, own = W.load(0)
    V, liquid = F.table(D0, O)
    with np.load(folder() / "look.npz") as z:
        D, daily = bench(V, [str(s) for s in D0["coins"]] + [str(s) for s in O["names"]], z), z["daily"]
    hit = start(V, D0, O, own, liquid)[:len(D["ok"])] & D["ok"]
    w = S.weekly(daily)
    q, wb, cache = S.numbers(w), S.week_of_bar(len(hit), DAY0), {}
    a = S.play(D, hit, cache)
    j, c = a["j"].astype(int), a["c"].astype(int)
    parity = float(np.nanmax(np.abs(a["net"] - V["net"][j, c])))
    print("START trades", len(j), "largest difference of net from the table", round(parity, 3), flush=True)
    spread = lambda H: np.where((wb >= 0)[:, None], H[np.maximum(wb, 0)], False)        # noqa: E731
    first, cover = np.argmax(np.isfinite(D["px"]), 0), np.isfinite(q["i4"]).any(0)
    early, known = D["early"][j, c], spread(np.isfinite(q["i4"]) & ~q["bad"])[j, c]
    one = lambda v: {"n": int(v.sum()), "excess": float(a["excess"][v].mean()), "net": float(a["net"][v].mean()), "median": float(np.median(a["net"][v])), "early": 100 * float(np.nanmean(early[v])),
                     "without_best_1pct": S.C.without_best(a["excess"][v])} if v.any() else {"n": 0}      # noqa: E731
    out = {"trades": len(j), "parity": parity, "all": one(np.ones(len(j), bool)), "unknown": one(~known)}
    for name, t in (("main", MAIN), ("second", SECOND)):
        with np.errstate(invalid="ignore"):
            H = (q["i4"] >= t) & ~q["bad"]
        k, v = S.play(D, hit & ~spread(H), cache), spread(H)[j, c]
        luck = [float(S.play(D, hit & ~spread(H[:, S.swap(first, cover, i)]), cache)["excess"].mean() - a["excess"].mean()) for i in range(S.DRAWS)]
        out[name] = {"threshold": t, **judge(a, k, a["excess"][v], luck), "false_removed": 100 * float(v[early == 0].mean()), "starts_removed": 100 * float(v[early == 1].mean()),
                     "kept_without_best_1pct": S.C.without_best(k["excess"]), "skipped_group": one(v), "known_kept": one(known & ~v)}
        print(name, json.dumps({x: y for x, y in out[name].items() if x != "luck"}), "luck 10/50/80", np.percentile(luck, [10, 50, 80]).round(2), flush=True)
    f.write_text(json.dumps({"spec": "supply-look-0101-spec.md", **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print("all", out["all"], "unknown", out["unknown"])


def main(argv=None) -> int:
    a, jobs = sys.argv[1:] if argv is None else argv, {"data": data, "look": look}
    if len(a) != 1 or a[0] not in jobs:
        print(__doc__)
        return 0
    jobs[a[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
