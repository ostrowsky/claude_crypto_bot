"""The quiet riser: a lagging coin that starts to rise without a jump (quiet-riser-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 quiet_riser.py run | bot
Reads the 15m archive (run: nothing after 2023) and the bot's journal (bot); writes docs/audit/results/QUIET_RISER.json and QUIET_RISER_BOT.json.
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

import p6_core as P               # noqa: E402

DAY, BPD, TURNOVER, MIN_COINS = 86_400_000, P.BPD, 1e6, 20
YEARS, WORLDS, BOOKS, LEVEL = (2019, 2020, 2021, 2022, 2023), 20, 100, .80
FROM = int(np.datetime64("2019-01-01", "ms").astype(np.int64))


# ------------------------------------------------------------------ the rule
def fifth(day, x) -> np.ndarray:
    """1..5 = equal groups of the day by x; 0 without a value or with fewer than MIN_COINS coins that day."""
    day, x = np.asarray(day), np.asarray(x, float)
    out, k = np.zeros(len(x), int), np.flatnonzero(np.isfinite(x))
    k = k[np.lexsort((x[k], day[k]))]
    _, a, c = np.unique(day[k], return_index=True, return_counts=True)
    i, n = np.arange(len(k)) - np.repeat(a, c), np.repeat(c, c)
    out[k] = np.where(n >= MIN_COINS, i * 5 // n + 1, 0)
    return out


def rule(day_group, lag_group) -> np.ndarray:
    return (np.asarray(day_group) == 4) & (np.asarray(lag_group) == 2)


def without_best(x, control: list, share: float = .02):
    cut = lambda v: float(np.mean(np.sort(v)[:len(v) - max(1, round(share * len(v)))]))      # noqa: E731
    return cut(np.asarray(x)), float(np.mean([cut(np.asarray(c)) for c in control]))


def passes(r: dict) -> bool:
    return bool(min(r["p_money"], r["rank_books"]) >= LEVEL and r["net"] > 0 and r["above_fair"] >= 16 and r["years_up"] >= 4 and r["money_without_best"] > 0)


# ------------------------------------------------------------------ one history
def _coin(a):
    import gpt_models as G
    import p6_depth as D
    segs, world = a
    out = []
    for g in segs:
        s = P.prepare(G.shuffle(g, world))
        t, o, n, lab, rows = g["t"], s["o"], len(g["t"]), P.labels(s), []
        for e in np.flatnonzero((t % DAY == 0) & (t >= FROM)).tolist():
            if e < 31 * BPD or e >= n - 1 or not np.isfinite(s["sd"][e - 1]) or not P.liquid(s, e, TURNOVER):
                continue
            q = D.exit_b(s, e)
            v = q["net"] if q["x"] > 0 else q["last"]
            y = P.grade(s, lab, e, {"x": q["x"], "net": v})
            at = lambda k: o[e - k] if e >= k and t[e] - t[e - k] == k * P.BAR_MS else np.nan      # noqa: E731
            rows.append((int(t[e]), int(t[q["x"]]) if q["x"] > 0 else int(t[-1]), 100 * v, np.log(o[e] / at(BPD)), np.log(o[e] / at(60 * BPD)), y["early"] if y["known"] else np.nan))
        out.append((t, o, np.array(rows, float).reshape(-1, 6)))
    return out


def history(world: int, p) -> dict:
    import gpt_models as G
    R, C, S, opens = [], [], [], {}
    for c, parts in enumerate(p.imap(_coin, [(v, world) for v in G._bars().values()], 4)):
        for t, o, r in parts:
            R.append(r)
            C.append(np.full(len(r), c))
            S.append(np.full(len(r), len(opens)))
            opens[len(opens)] = (t, o)
    r, c, s = np.concatenate(R), np.concatenate(C), np.concatenate(S)
    k = np.argsort(r[:, 0], kind="stable")
    r, c, s = r[k], c[k], s[k]
    day = r[:, 0].astype(np.int64) // DAY
    z = {"t": r[:, 0].astype(np.int64), "end": r[:, 1].astype(np.int64), "net": r[:, 2], "early": r[:, 5], "coin": c, "series": s, "day": day,
         "g1": fifth(day, r[:, 3]), "g60": fifth(day, r[:, 4]), "opens": opens}
    u, i, n = np.unique(day, return_inverse=True, return_counts=True)
    z["money"] = np.where(n[i] >= MIN_COINS, z["net"] - (np.bincount(i, z["net"]) / n)[i], np.nan)
    return z


def books(z: dict, cand) -> list:
    import entry_model as M
    bar, end, out = z["t"] // P.BAR_MS, z["end"] // P.BAR_MS, []
    j = np.flatnonzero(cand & np.isfinite(z["money"]))
    for q in range(BOOKS):
        out.append(j[M.pick(bar[j], z["coin"][j], end[j], np.random.default_rng((1228, q)).random(len(j)) + 1e-9)])
    return out


def mean_money(z: dict, B: list) -> float:
    return float(np.mean(z["money"][np.concatenate(B)]))


def study() -> dict:
    import entry_model as M
    import p6_depth as D
    import wide_hold as W
    with Pool(5) as p:
        z = history(0, p)
        cand = rule(z["g1"], z["g60"])
        B = books(z, cand)
        fair = []
        for w in range(1001, 1001 + WORLDS):
            y = history(w, p)
            fair.append(mean_money(y, books(y, rule(y["g1"], y["g60"]))))
            print(w, round(fair[-1], 3), flush=True)
    a = np.concatenate(B)
    month, net, money = P.months(z["t"][a]), z["net"][a], z["money"][a]
    yr = month // 12 + 1970
    zm, zn = W.draws(money, month), W.draws(net, month)
    of_day = {int(d): z["net"][z["day"] == d] for d in np.unique(z["day"][a])}
    cut, cut_day = without_best(net, [of_day[int(d)] for d in z["day"][a]])
    e = np.isfinite(z["early"])
    u, i = np.unique(z["day"][e], return_inverse=True)
    early_day = dict(zip(u.tolist(), (np.bincount(i, z["early"][e]) / np.bincount(i)).tolist()))
    # portfolios
    mk = D.Market(z["opens"])
    lo, top = int((FROM - mk.t0) // P.BAR_MS), len(mk.px) - 1
    a0, x0 = ((z[q] - mk.t0) // P.BAR_MS - lo for q in ("t", "end"))
    px = mk.px[lo:]
    x0 = np.minimum(x0, top - lo)
    cap = lambda k: M.capital(a0[k].astype(int), x0[k].astype(int), z["series"][k], px)      # noqa: E731
    own = [cap(k) for k in B[:50]]
    bar, end, every = z["t"] // P.BAR_MS, z["end"] // P.BAR_MS, np.flatnonzero(np.isfinite(z["money"]))
    rnd = []
    for q in range(BOOKS):
        k = B[q % len(B)]
        n = dict(zip(*[v.tolist() for v in np.unique(bar[k], return_counts=True)]))
        rnd.append(cap(every[M.pick(bar[every], z["coin"][every], end[every], np.random.default_rng((1229, q)).random(len(every)) + 1e-9, n)]))
    g, gr = np.array([v[0][-1] for v in own]), np.array([v[0][-1] for v in rnd])
    f = float(np.mean([v[1].mean() for v in own]))
    lv = mk.level[lo:][::BPD]
    basket = np.cumprod(1 + f * np.r_[0, lv[1:] / lv[:-1] - 1])
    year_money = {y: round(float(money[yr == y].mean()), 2) for y in YEARS if (yr == y).any()}
    alone = {k: mean_money(z, books(z, c)) for k, c in (("moderate_riser", z["g1"] == 4), ("moderate_laggard", z["g60"] == 2), ("highest_riser", z["g1"] == 5))}
    days = (np.datetime64("2024-01-01") - np.datetime64("2019-01-01")).astype(int)
    r = {"candidates_a_day": float(cand.sum() / days), "trades_a_book": len(a) / BOOKS, "signals_a_day": len(a) / BOOKS / days, "net": float(net.mean()), "p_net": float((zn > 0).mean()), "median": float(np.median(net)),
         "won": 100 * float((net > 0).mean()), "coins_of_the_day": float((net - money).mean()), "money": float(money.mean()), "money_80": [float(v) for v in np.percentile(zm, [10, 90])], "p_money": float((zm > 0).mean()),
         "years": year_money, "net_years": {y: round(float(net[yr == y].mean()), 2) for y in year_money}, "years_up": sum(v > 0 for v in year_money.values()), "money_without_best": cut - cut_day, "net_without_best": cut,
         "fair": fair, "above_fair": sum(float(money.mean()) > v for v in fair), "alone": alone, "early": 100 * float(np.nanmean(z["early"][a])), "early_day": 100 * float(np.nanmean([early_day.get(int(d), np.nan) for d in z["day"][a]])),
         "days_held": float((z["end"] - z["t"])[a].mean() / DAY), "growth_10_50_90": [float(v) for v in np.percentile(g, [10, 50, 90])], "random_growth_10_50_90": [float(v) for v in np.percentile(gr, [10, 50, 90])],
         "rank_books": float((np.median(g) > gr).mean()), "fall": float(np.median([M.deepest(v[0]) for v in own])), "random_fall": float(np.median([M.deepest(v[0]) for v in rnd])), "invested": f,
         "basket_same_share": float(basket[-1]), "basket_fall": M.deepest(basket)}
    r["verdict"] = "ASK_FOR_THE_LOOK" if passes(r) else "NOT_PASSED"
    return r


# ------------------------------------------------------------------ the bot's signals by the coin's 24-hour return
def signals() -> tuple:
    """The bot's signals with the fifth of the coin's 24-hour return, and the number of multi-day rises of the watchlist."""
    import execution_replay as R
    import experiment_p6_newdata as E
    import patient_exit as X
    T, Y = X.T, X.Y
    ms = lambda d: int(d.timestamp() * 1000)                       # noqa: E731
    tr, _ = R.load_events(X.FROM, path=E.DATA.parents[1] / "files" / "bot_events.jsonl")
    N = [(x["sym"], ms(x["ts"]), x["price"], ms(x["exit_ts"]), x["exit_price"], f"{x['mode']} {x['tf']}") for x in tr if x["price"] and x["exit_price"] and ms(x["ts"]) < T.ms(X.LAST)]
    up = lambda t: -(-t // P.BAR_MS) * P.BAR_MS                    # noqa: E731
    want, watch = sorted({up(x[1]) for x in N}), Y.coins()
    with Pool(5) as p:
        Z = {s: z for s, z in p.imap_unordered(X._coin, [(s, want) for s in sorted(set(watch) | {x[0] for x in N})], 2) if z}
    O = {s: dict(zip(z[0].tolist(), z[1].tolist())) for s, z in Z.items()}
    rows, mean = [], {}
    for t in want:
        v = [Z[s][3][t] for s in watch if s in Z and t in Z[s][3]]
        mean[t] = np.mean([100 * (q[1] / q[2] * P.KEEP - 1) for q in v]) if len(v) >= MIN_COINS else np.nan
    for s, t, a, _, b, kind in N:
        f = t // P.BAR_MS * P.BAR_MS
        ret = {c: O[c][f] / O[c][f - DAY] - 1 for c in set(watch) | {s} if c in O and f in O[c] and f - DAY in O[c]}
        if s not in ret or len(ret) < MIN_COINS or up(t) not in Z[s][3]:
            continue
        g = 1 + min(4, int(5 * sum(v < ret[s] for c, v in ret.items() if c != s) / len(ret)))
        q = Z[s][3][up(t)]
        rise = next((f"{s} {x}" for x, y in Z[s][4] if x <= up(t) <= y), "") if q[3] == 1 else ""
        rows.append({"coin": s, "t": t, "price": a, "fifth": g, "net": 100 * (b / a * P.KEEP - 1), "money": 100 * (q[1] / q[2] * P.KEEP - 1) - mean[up(t)], "early": q[3], "rise": rise, "kind": kind})
    return rows, sum(len(Z[s][4]) for s in watch if s in Z)


def bot() -> dict:
    import patient_exit as X
    r = np.array([[x[k] for k in ("fifth", "t", "net", "money")] for x in signals()[0]], float)
    r = r[np.isfinite(r[:, 3])]
    out = {}
    for g in range(1, 6):
        k = r[:, 0] == g
        m = P.months(r[k, 1].astype(np.int64))
        a, b = X.draws(r[k, 2], m), X.draws(r[k, 3], m)
        out[g] = {"signals": int(k.sum()), "share": round(100 * float(k.mean()), 1), "net_bot_exit": round(float(r[k, 2].mean()), 3), "net_80": X.interval(a), "money_exit_b": round(float(r[k, 3].mean()), 3), "money_80": X.interval(b)}
    return {"signals": len(r), "by_fifth_of_24h_return": out}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    jobs = {"run": (study, "QUIET_RISER"), "bot": (bot, "QUIET_RISER_BOT")}
    if len(a) != 1 or a[0] not in jobs:
        print(__doc__)
        return 0
    PV.require_clean()
    r = jobs[a[0]][0]()
    (E.RES / f"{jobs[a[0]][1]}.json").write_text(json.dumps({"spec": "quiet-riser-1227-spec.md", "result": r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
