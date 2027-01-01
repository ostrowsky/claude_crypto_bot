"""Coins newly put into circulation, as a filter of START and as a reason to buy (supply-0101-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 supply.py run
Reads trader/runtime/supply/daily.npz (Coin Metrics community data, CC BY-NC 4.0) and the bench, writes docs/audit/results/SUPPLY.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402

E, T, P, BPD = C.E, C.T, C.P, C.BPD
DAY0, DAY, STALE, HEAVY, DRAWS, LEVEL, ABOVE = "2019-09-01", 86_400_000, 7, 2., 100, .80, 80
OTHER = {"gram": "TON"}
LEFT = {"quick_new"}


# ------------------------------------------------------------------ the source
def daily(D: dict) -> np.ndarray:
    """days x coins of the bench; a day on which the source and the bench disagree on the price by 15% belongs to another coin and is empty."""
    with np.load(E.folder().parent / "supply/daily.npz") as z:
        A, S, Q = [str(a) for a in z["assets"]], z["supply"], z["price"]
    names = {str(s): i for i, s in enumerate(D["names"])}
    out = np.full((len(S), len(names)), np.nan)
    bar = (T.ms(DAY0) + DAY - T.ms(T.START)) // P.BAR_MS + BPD * np.arange(len(S))
    k = bar < E.N
    for i, a in enumerate(A):
        c = names.get(OTHER.get(a, a.split("_")[0].upper()) + "USDT")
        if c is None or a in LEFT:
            continue
        px = np.full(len(S), np.nan)
        px[k] = np.where(D["live"][bar[k], c], D["px"][bar[k], c], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            off = np.abs(np.log(Q[:, i] / px)) > .15
        out[:, c] = np.where(off, np.nan, S[:, i])
    return out


def weekly(d: np.ndarray) -> np.ndarray:
    """Every Sunday: median of that day and the two before; a value stays alive for a week. Day 0 is a Sunday."""
    i = np.where(np.isfinite(d), np.arange(len(d))[:, None], -10**6)
    f = np.maximum.accumulate(i, 0)
    live = np.arange(len(d))[:, None] - f < STALE
    x = np.where(live, np.take_along_axis(d, np.maximum(f, 0), 0), np.nan)
    w = np.arange(0, len(d), 7)
    return np.stack([np.median(x[max(0, k - 2):k + 1], 0) for k in w])


def week_of_bar(n: int = 0, day0: str = DAY0) -> np.ndarray:
    """Last week whose Sunday ended a whole day before the open that follows the bar; -1 before the first."""
    t = T.ms(T.START) + (np.arange(n or E.N, dtype=np.int64) + 1) * P.BAR_MS
    return np.maximum((t - T.ms(day0) - 2 * DAY) // (7 * DAY), -1)


def numbers(w: np.ndarray) -> dict:
    n, x = len(w), np.full(w.shape, np.nan)
    i4, i12 = x.copy(), x.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        i4[16:] = 100 * (w[16:] / w[12:-4] - 1)
        i12[16:] = 100 * (w[12:-4] / w[:-16] - 1)
        s = np.r_[x[:1], np.log(w[1:] / w[:-1])]
    near = lambda v, m: np.stack([v[max(0, k - m + 1):k + 1].sum(0) for k in range(n)])      # noqa: E731
    a = np.abs(np.nan_to_num(s))
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.stack([a[max(0, k - 15):k + 1].max(0) for k in range(n)]) / near(a, 16)
    return {"i4": i4, "i12": i12, "bad": near(a > np.log(1.3), 16) > 0, "fall": near(np.nan_to_num(s) < -.02, 16) > 0, "steps": near(a > 1e-5, 16), "moving": near(a > 1e-5, 4), "share": share}


def heavy(q: dict) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (q["i4"] >= HEAVY) & ~q["bad"]


def slowed(q: dict) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        m = (q["i12"] >= 3) & (q["i4"] / 4 < .5 * q["i12"] / 12) & ~q["bad"] & ~q["fall"] & (q["steps"] >= 13) & (q["share"] < .25) & (q["moving"] >= 3)
    out = np.zeros(m.shape, bool)
    for c in np.flatnonzero(m.any(0)):
        last = -99
        for k in np.flatnonzero(m[:, c]):
            if k - last > 12:
                out[k, c], last = True, k
    return out


# ------------------------------------------------------------------ judgement
def play(D: dict, m, cache: dict) -> dict:
    t = C.play(D, m, "B", cache)
    j = t["j"].astype(int)
    return {**t, "month": D["month"][j], "year": D["year"][j]}


def judge_filter(a: dict, k: dict, skipped) -> dict:
    g = E.gain(k["excess"], k["month"], k["year"], (a["excess"], a["month"], a["year"]))
    rest = np.sort(skipped)[3:]
    both = np.r_[k["excess"], rest]
    return {**g, "kind": "filter", "net": float(k["net"].mean()), "net_all": float(a["net"].mean()), "excess_all": float(a["excess"].mean()), "skipped": len(skipped), "skipped_mean": float(np.mean(skipped)),
            "cut3": float(k["excess"].mean() - both.mean()), "parts": list(g["years"].values()), "need": 3, "false_removed": None}


def judge_event(t: dict) -> dict:
    g = E.gain(t["excess"], t["month"], t["year"])
    y = [t["year"] <= 2021, t["year"] == 2022, t["year"] == 2023]
    return {**g, "kind": "event", "net": float(t["net"].mean()), "median": float(np.median(t["net"])), "won": 100 * float((t["net"] > 0).mean()), "cut3": float(np.sort(t["excess"])[:-3].mean()),
            "parts": [float(t["excess"][v].mean()) for v in y if v.any()], "need": 2}


def passed(s: dict, luck: list) -> bool:
    return bool(s["p"] >= LEVEL and s["net"] > 0 and s["cut3"] > 0 and sum(v > 0 for v in s["parts"]) >= s["need"] and sum(s["gain"] > v for v in luck) >= ABOVE)


def swap(first, cover, seed: int, groups: int = 4) -> np.ndarray:
    """Every covered coin gets the supply of another coin that came to the bench at about the same time."""
    q, r = np.arange(len(first)), np.random.default_rng(seed)
    for g in np.array_split(np.flatnonzero(cover)[np.argsort(first[cover], kind="stable")], groups):
        q[g] = r.permutation(g)
    return q


# ------------------------------------------------------------------ the run
def link(D: dict, q: dict, j, keep) -> dict:
    """Return of 28 days after each week: coins with heavy issue minus the other covered ones of the same week. Described, not judged."""
    H, known, d, m = heavy(q), np.isfinite(q["i4"]) & ~q["bad"], [], []
    for w in np.flatnonzero(keep):
        e = j[w] + 1
        if e + 28 * BPD >= E.N:
            continue
        k = D["ok"][j[w]] & known[w]
        a, b = np.flatnonzero(k & H[w]), np.flatnonzero(k & ~H[w])
        if len(a) >= 3 and len(b) >= 20:
            r = lambda c: 100 * np.minimum(D["px"][np.minimum(e + 28 * BPD, D["last"][j[w], c] - 1), c] / D["px"][e, c] - 1, 3.).mean()      # noqa: E731
            d.append(r(a) - r(b))
            m.append(D["month"][j[w]])
    m = np.array(m)
    return E.gain(np.array(d), m, 1970 + m // 12)


def run() -> None:
    import provenance as PV
    PV.require_clean()
    D, cache = E.load(), {}
    w = weekly(daily(D))
    q, wb = numbers(w), week_of_bar()
    year = (D["year"] >= 2020)[:, None]
    start = E.mask(D, "START")
    a = play(D, start, cache)
    spread = lambda H: np.where((wb >= 0)[:, None], H[np.maximum(wb, 0)], False)        # noqa: E731
    first, cover = np.argmax(D["ok"], 0), np.isfinite(q["i4"]).any(0)
    print("covered", int(cover.sum()), "START trades", len(a["j"]), flush=True)

    def sift(H, full=False):
        h = spread(H)
        k = play(D, start & ~h, cache)
        if not full:
            return float(k["excess"].mean() - a["excess"].mean())
        v = h[a["j"].astype(int), a["c"].astype(int)]
        s = judge_filter(a, k, a["excess"][v])
        known = spread(np.isfinite(q["i4"]))[a["j"].astype(int), a["c"].astype(int)]
        s["known"] = int(known.sum())
        early = D["early"][a["j"].astype(int), a["c"].astype(int)]
        s["false_removed"] = 100 * float(v[early == 0].mean())
        s["all_removed"] = 100 * float(v.mean())
        return s
    F = sift(heavy(q), True)
    lf = [sift(heavy(q)[:, swap(first, cover, i)]) for i in range(DRAWS)]
    n, shifts = len(w), []
    for v in [x for x in range(-50, 51) if abs(x) >= 26]:
        H = np.zeros(w.shape, bool)
        H[max(0, v):n + min(0, v)] = heavy(q)[max(0, -v):n - max(0, v)]
        shifts.append(sift(H))
    print("filter ready", flush=True)

    j = np.array([int(np.flatnonzero(wb == k)[0]) if (wb == k).any() else -1 for k in range(n)])      # the bar before Tuesday 00:00 UTC
    keep = (j >= 0) & (D["year"][np.maximum(j, 0)] >= 2020)

    def buy(V):
        m = np.zeros(D["ok"].shape, bool)
        m[j[keep]] = V[keep]
        return play(D, m & D["ok"] & year, cache)
    ev = slowed(q)
    t = buy(ev)
    G = judge_event(t)
    with np.errstate(invalid="ignore"):
        pool = (q["i12"] >= 3) & ~q["bad"] & ~ev
    le = []
    for i in range(DRAWS):
        r, V = np.random.default_rng(900 + i), np.zeros(w.shape, bool)
        for k in np.flatnonzero(keep & ev.any(1)):
            need, c = int((ev[k] & D["ok"][j[k]]).sum()), np.flatnonzero(pool[k] & D["ok"][j[k]])
            V[k, r.choice(c, min(need, len(c)), replace=False)] = True
        le.append(float(buy(V)["excess"].mean()))
    out = {"filter": {**F, "above": sum(F["gain"] > v for v in lf), "above_shifts": [sum(F["gain"] > v for v in shifts), len(shifts)], "luck": lf, "verdict": "PASSED" if passed(F, lf) else "NOT_PASSED"},
           "slow": {**G, "above": sum(G["gain"] > v for v in le), "luck": le, "verdict": "PASSED" if passed(G, le) else "NOT_PASSED",
                    "trades": [[str(D["names"][int(c)]), int(y), round(float(x), 2), round(float(e), 2)] for c, y, x, e in zip(t["c"], t["year"], t["net"], t["excess"])]},
           "link": link(D, q, j, keep)}
    (T.RES / "SUPPLY.json").write_text(json.dumps({"spec": "supply-0101-spec.md", "covered": int(cover.sum()), **out, "provenance": PV.block()}, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, json.dumps({a: b for a, b in v.items() if a not in ("luck", "trades")}), flush=True)
    print("luck", np.percentile(lf, [10, 50, 80, 90]).round(3), np.percentile(shifts, [10, 50, 90]).round(3), np.percentile(le, [10, 50, 80, 90]).round(2))


def main(argv=None) -> int:
    if list(sys.argv[1:] if argv is None else argv) == ["run"]:
        run()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
