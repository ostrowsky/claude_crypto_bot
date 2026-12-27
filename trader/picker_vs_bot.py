"""The trend picker against the present bot on the same days (picker-vs-bot-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 picker_vs_bot.py run
Reads the bot's journal, the 15m archive and the table of the picker; writes docs/audit/results/PICKER_VS_BOT.json.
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

import patient_exit as X          # noqa: E402

T, P, LEVEL = X.T, X.P, .80


def caught(trades: list, grid, px: dict, rises: dict) -> dict:
    """Share of the growth of all rises earned in position, coin-days in position and the first for 100 of the second."""
    ix = lambda t: int(np.clip((t - grid[0]) // P.BAR_MS, 0, len(grid) - 1))     # noqa: E731
    K = X.one_a_coin([x[0] for x in trades], [x[1] for x in trades], [x[3] for x in trades])
    h, num, den = {}, 0., 0.
    for x in (trades[i] for i in K):
        h.setdefault(x[0], []).append((ix(x[1]), ix(x[3]), np.log(x[2]), np.log(x[4])))
    for s, R in rises.items():
        lg = np.log(px[s])
        for a, b in R:
            a, b = ix(a), ix(b)
            if np.isfinite(lg[a:b + 1]).all() and lg[b] > lg[a]:
                num += X.kept(lg, a, b, h.get(s, [])) * (lg[b] - lg[a])
                den += lg[b] - lg[a]
    d = sum(trades[i][3] - trades[i][1] for i in K) / T.DAY
    return {"share": 100 * num / den, "days_in": d, "per_100_days": 100 * 100 * num / den / d}


def verdict(r: dict) -> str:
    return "REPLACE" if r["p_net"] >= LEVEL and r["p_early"] >= LEVEL and r["per_day_ratio"] > 1 else "KEEP"


def picks() -> list:
    """(coin, moment of the purchase) of the picker, from its saved table of 2026."""
    D = T.load("look2026")
    (_, a, S, _), = T.scores(D, "START", (2026,))
    stop = np.where(D["stop"][a:a + len(S)] >= 0, D["stop"][a:a + len(S)] - a, -1)
    return [(str(D["coins"][c]), T.ms(T.START) + (j + a + 1) * P.BAR_MS) for j, c in T.pick(S, T.floors(S), stop)]


def study() -> dict:
    import execution_replay as R
    import experiment_p6_newdata as E
    import extended_filter as F
    ms = lambda d: int(d.timestamp() * 1000)                       # noqa: E731
    up = lambda t: -(-t // P.BAR_MS) * P.BAR_MS                    # noqa: E731
    tr, _ = R.load_events(X.FROM, path=E.DATA.parents[1] / "files" / "bot_events.jsonl")
    N = [(x["sym"], ms(x["ts"]), x["price"], ms(x["exit_ts"]), x["exit_price"], f"{x['mode']} {x['tf']}") for x in tr if x["price"] and x["exit_price"] and ms(x["ts"]) < T.ms(X.LAST)]
    Q = [q for q in picks() if T.ms(X.FROM) <= q[1] < T.ms(X.LAST)]
    watch = X.Y.coins()
    want = sorted({up(x[1]) for x in N} | {q[1] for q in Q})
    with Pool(5) as p:
        Z = {s: z for s, z in p.imap_unordered(X._coin, [(s, want) for s in sorted(set(watch) | {x[0] for x in N})], 2) if z}
    grid = np.arange(T.ms(X.FROM), max(int(z[0][-1]) for z in Z.values()) + 2 * P.BAR_MS, P.BAR_MS)
    px = {}
    for s, (t, o, c, _, _) in Z.items():
        v = np.full(len(grid), np.nan)
        v[(t - grid[0]) // P.BAR_MS] = o
        v[(int(t[-1]) - grid[0]) // P.BAR_MS + 1:] = c
        px[s] = v
    rises = {s: Z[s][4] for s in watch if s in Z}
    held = lambda s, t: (s, t, Z[s][3][t][2], *Z[s][3][t][:2])     # noqa: E731
    pic = [held(s, t) for s, t in Q if s in Z and t in Z[s][3]]
    N = [x for x in N if x[0] in Z and up(x[1]) in Z[x[0]][3]]
    rng = np.random.default_rng(1233)
    rnd = [held(s, t) for _, t in Q for s in rng.choice([s for s in watch if s in Z and t in Z[s][3]], 20, replace=False)]
    L = F.leaders(F.store(X.FROM, X.LAST), set(watch))
    day = lambda t: str(np.datetime64(int(t), "ms"))[:10]          # noqa: E731

    def side(trades, book=True):
        net = np.array([100 * (x[4] / x[2] * P.KEEP - 1) for x in trades])
        e = 100 * np.array([Z[x[0]][3][up(x[1])][3] for x in trades])
        m = P.months(np.array([x[1] for x in trades], np.int64))
        r = {"signals": len(trades), "a_day": len(trades) / ((T.ms(X.LAST) - T.ms(X.FROM)) / T.DAY), "net": float(net.mean()), "median": float(np.median(net)), "won": 100 * float((net > 0).mean()), "early": float(np.nanmean(e)),
             "net_without_5_best": float(np.sort(net)[:-5].mean()), "leader": 100 * float(np.mean([(day(x[1]), x[0]) in L for x in trades])),
             "months_net": {int(q) % 12 + 1: round(float(net[m == q].mean()), 2) for q in np.unique(m)}}
        if book:
            r["caught"] = caught(trades, grid, px, rises)
            eq, inv, took = X.book(trades, grid, px)
            r |= {"growth": float(eq[-1]), "fall": 100 * float((1 - eq / np.maximum.accumulate(eq)).max()), "invested": float(inv.mean())}
        return r, net, e, m
    A, B = side([x[:5] for x in N]), side(pic)
    u = np.unique(np.r_[A[3], B[3]])
    z = np.random.default_rng(1233).integers(0, len(u), (X.BOOT, len(u)))

    def p(k):
        f = lambda s: (np.array([np.nansum(s[k][s[3] == q]) for q in u]), np.array([np.isfinite(s[k][s[3] == q]).sum() for q in u]))      # noqa: E731
        (a, ca), (b, cb) = f(A), f(B)
        d = b[z].sum(1) / np.maximum(cb[z].sum(1), 1) - a[z].sum(1) / np.maximum(ca[z].sum(1), 1)
        return float((d > 0).mean()), X.interval(d)
    A2 = np.array([px[s] for s in watch if s in px])
    with np.errstate(invalid="ignore"):
        step = np.r_[0, np.nanmean(A2[:, 1:] / A2[:, :-1] - 1, axis=0)]
    r = {"bot": A[0], "picker": B[0], "bot_without_impulse_15m": side([x[:5] for x in N if x[5] != "impulse 15m"])[0], "random_at_picker_bars": side(rnd, False)[0],
         "basket_of_all_coins": float(np.prod(1 + step)), "p_net": p(1)[0], "net_gap_80": p(1)[1], "p_early": p(2)[0], "early_gap_80": p(2)[1],
         "per_day_ratio": B[0]["caught"]["per_100_days"] / A[0]["caught"]["per_100_days"]}
    r["verdict"] = verdict(r)
    return r


def main(argv=None) -> int:
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    r = study()
    (T.RES / "PICKER_VS_BOT.json").write_text(json.dumps({"spec": "picker-vs-bot-1227-spec.md", "result": r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
