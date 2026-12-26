"""Patience as a rule: random entries, 8-ATR trail, a limited book (wide-hold-1226-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 wide_hold.py run
Reads the 15m archive; writes docs/audit/results/WIDE_HOLD.json. Nothing after 2023.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hold_model as H            # noqa: E402
import p6_core as P               # noqa: E402
import trend_picker as T          # noqa: E402

ms, DAY = T.ms, T.DAY
FIRST, END, YEARS, WORLDS = "2018-01-01", "2024-01-01", tuple(range(2018, 2024)), 21
PER_DAY, SLOTS, BOOKS, TURNOVER, BLOCK, BOOT, LEVEL = 2, 20, 100, 1e6, 3, 20_000, .80


# ------------------------------------------------------------------ candidates
def _coin(a):
    import experiment_p6_newdata as E
    import gpt_models as G
    import p6_depth as D
    sym, world = a
    b, out = E.own_bars(sym), []
    if not len(b["t"]):
        return out
    k = (b["t"] >= ms("2017-08-01")) & (b["t"] < ms(END))
    for g in T.mend({x: v[k] for x, v in b.items()}) if k.any() else []:
        n = len(g["t"])
        if n < 100 * P.BPD:
            continue
        s = P.prepare(G.shuffle(g, world))
        e = np.arange(1, n - 1)
        e = e[((g["t"][e] // P.BAR_MS + P._seed("hold", sym) % H.EVERY) % H.EVERY == 0) & np.isfinite(s["sd"][e - 1]) & (g["t"][e] >= ms(FIRST))]
        rows = []
        for i in e.tolist():
            if not P.liquid(s, i, TURNOVER):
                continue
            x, q = H.path(s, i)[0], D.exit_b(s, i)
            y = q["x"] if q["x"] > 0 else n - 1
            rows.append((i, x, y, 100 * (s["o"][x] / s["o"][i] * P.KEEP - 1), 100 * (q["net"] if q["x"] > 0 else q["last"])))
        out.append((g["t"], s["o"], np.array(rows, float).reshape(-1, 5)))
    return out


def candidates(world: int, p) -> dict:
    import experiment_p6_newdata as E
    import p6_depth as D
    opens, R, C, S = {}, [], [], []
    for c, parts in enumerate(p.imap(_coin, [(s, world) for s in E.own_pairs()], 4)):
        for t, o, r in parts:
            R.append(np.column_stack([r, np.full(len(r), t[0])]))
            C.append(np.full(len(r), c))
            S.append(np.full(len(r), len(opens)))
            opens[len(opens)] = (t, o)
    mk = D.Market(opens)
    r, c, s = np.concatenate(R), np.concatenate(C), np.concatenate(S)
    i0 = mk.bar(r[:, 5].astype(np.int64)) + r[:, 0].astype(int)
    o = np.argsort(i0, kind="stable")
    r, c, s, i0 = r[o], c[o], s[o], i0[o]
    day0 = mk.t0 // P.BAR_MS % P.BPD                              # bars of the first day before the first bar
    z = {"bar": i0 + day0, "end": i0 + day0 + (r[:, 1] - r[:, 0]).astype(int), "end_b": i0 + day0 + (r[:, 2] - r[:, 0]).astype(int), "coin": c, "series": s,
         "net": r[:, 3], "net_b": r[:, 4], "t": mk.t0 + i0 * P.BAR_MS, "market": mk, "day0": day0, "first_day": mk.t0 // DAY}
    return z


# ------------------------------------------------------------------ a book
def book(bar, coin, end, seed: int) -> np.ndarray:
    """Candidates taken: random order inside a day, at most PER_DAY a day, SLOTS positions, one a coin. Entries of a day are drawn first
    and then taken in the order of time, so that nothing later in the day is known."""
    rng = np.random.default_rng((1226, seed))
    order = np.lexsort((rng.random(len(bar)), bar // P.BPD))
    d = (bar // P.BPD)[order]
    live, out = {}, []                                             # coin -> bar of the sale
    for g in np.split(order, np.flatnonzero(np.diff(d)) + 1):
        taken = []
        first = int(bar[g].min()) // P.BPD * P.BPD
        busy = {c: e for c, e in live.items() if e > first}
        for i in g.tolist():
            if len(taken) == PER_DAY:
                break
            c, b = int(coin[i]), int(bar[i])
            if busy.get(c, -1) > b or any(coin[j] == c for j in taken):
                continue
            if sum(e > b for e in busy.values()) + len(taken) >= SLOTS:
                continue
            taken.append(i)
        for i in taken:
            busy[int(coin[i])] = int(end[i])
        live = busy
        out += sorted(taken, key=lambda i: bar[i])
    return np.array(out, int)


def marks(px, a: int, b: int, day0: int = 0):
    """(days, % of the position added on each day) for a purchase at the open of bar a and a sale at the open of bar b, costs included."""
    days = np.arange((a + day0) // P.BPD, (b + day0) // P.BPD + 1)
    at = np.minimum((days + 1) * P.BPD - day0, b)                  # the first open of the next day, or the sale
    v = 100 * (px[at] / px[a] * P.KEEP - 1)
    return days, np.diff(np.r_[0., v])


# ------------------------------------------------------------------ judgement
def draws(d, month, block: int = BLOCK) -> np.ndarray:
    _, i = np.unique(month, return_inverse=True)
    n = i.max() + 1
    s, c = np.bincount(i, d, n), np.bincount(i, minlength=n).astype(float)
    a = np.random.default_rng(1226).integers(0, n, (BOOT, -(-n // block)))
    ix = ((a[:, :, None] + np.arange(block)) % n).reshape(BOOT, -1)[:, :n]
    return s[ix].sum(1) / c[ix].sum(1)


def world(w: int, p) -> dict:
    Z = candidates(w, p)
    mk = Z["market"]
    K = [book(Z["bar"], Z["coin"], Z["end"], s) for s in range(BOOKS)]
    use, count = np.unique(np.concatenate(K), return_counts=True)
    a = Z["bar"][use] - Z["day0"]
    top = len(mk.level) - 1
    base, base_b = (100 * mk.held(a, np.minimum(Z[q][use] - Z["day0"], top)) for q in ("end", "end_b"))
    net, net_b = Z["net"][use], Z["net_b"][use]
    money, money_b = net - base, net_b - base_b
    x = lambda v: np.repeat(v, count)                              # noqa: E731
    month = P.months(Z["t"][use])
    yr = month // 12 + 1970
    out = {"candidates": len(Z["bar"]), "trades_a_book": float(count.sum() / BOOKS), "net": float(x(net).mean()), "money": float(x(money).mean()),
           "money_minus_B": float(x(money - money_b).mean()), "net_B": float(x(net_b).mean())}
    if w:
        return out
    q = {"net": draws(x(net), x(month)), "money": draws(x(money), x(month)), "money_minus_B": draws(x(money - money_b), x(month))}
    for k, v in q.items():
        out[f"p_{k}"], out[f"{k}_80"] = float((v > 0).mean()), [float(z) for z in np.percentile(v, [10, 90])]
    # the books day by day
    n = int(Z["end"].max()) // P.BPD + 1
    where = {int(u): i for i, u in enumerate(use)}
    M = [marks(mk.px[:, int(Z["series"][u])], int(Z["bar"][u] - Z["day0"]), int(min(Z["end"][u] - Z["day0"], top)), Z["day0"]) for u in use]
    E = np.zeros((BOOKS, n))
    for b, k in enumerate(K):
        for u in k.tolist():
            d, v = M[where[u]]
            E[b, d] += v / SLOTS
    dy = ((Z["first_day"] + np.arange(n)) * DAY).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    curve = np.cumsum(E, 1)
    fall = (np.maximum.accumulate(np.maximum(curve, 0), 1) - curve).max(1)
    basket = np.diff(np.log(mk.level[::P.BPD]), prepend=0)[:n]
    held = (Z["end"] - Z["bar"])[use]
    years = {}
    for y in YEARS:
        k, by = yr == y, E[:, dy == y].sum(1)
        years[y] = {"net_trade": float(np.average(net[k], weights=count[k])), "money_trade": float(np.average(money[k], weights=count[k])),
                    "book": float(by.mean()), "book_10_90": [float(v) for v in np.percentile(by, [10, 90])],
                    "basket_rebalanced": 100 * float(np.exp(basket[dy[:len(basket)] == y].sum()) - 1)}
    tot = {y: float((net * count)[yr == y].sum()) for y in YEARS}
    best = max(tot, key=tot.get)
    k = yr != best
    cut = np.sort(x(net))[:-max(1, count.sum() // 100)]
    out.update(best_year=best, net_without_best=float(np.average(net[k], weights=count[k])), money_without_best=float(np.average(money[k], weights=count[k])),
               years=years, median=float(np.median(x(net))), won=100 * float((x(net) > 0).mean()), days_held=float(x(held).mean() / P.BPD),
               entries_a_day=float(count.sum() / BOOKS / sum(np.isin(dy, YEARS))), net_without_best_1pct=float(cut.mean()),
               book_total=float(curve[:, -1].mean()), book_total_10_90=[float(v) for v in np.percentile(curve[:, -1], [10, 90])],
               worst_fall=float(np.median(fall)), books_in_profit=float((curve[:, -1] > 0).mean()))
    return out


def passes(r: dict) -> bool:
    return min(r["p_net"], r["p_money"], r["p_money_minus_B"], r["rank_shuffled"]) >= LEVEL and min(r["net_without_best"], r["money_without_best"]) > 0


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    R = []
    with Pool(3) as p:
        for w in range(WORLDS):
            R.append(world(w, p))
            print(w, json.dumps(R[-1], indent=None if w else 1), flush=True)
    r = R[0]
    r["rank_shuffled"] = float(np.mean([r["money"] > q["money"] for q in R[1:]]))
    r["verdict"] = "PASSED" if passes(r) else "NOT_PASSED"
    (E.RES / "WIDE_HOLD.json").write_text(json.dumps({"spec": "wide-hold-1226-spec.md", "real": r, "shuffled": R[1:], "provenance": PV.block()}, indent=1), encoding="utf-8")
    print("rank", r["rank_shuffled"], r["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
