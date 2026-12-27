"""The bot's own signals held to the end of the rise (bot-signals-patient-exit-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 patient_exit.py run
Reads the bot's journal and the 15m archive; writes docs/audit/results/PATIENT_EXIT.json.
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

import trend_picker_2026 as Y     # noqa: E402

T, P = Y.T, Y.P
FROM, LAST, SLOTS, RANDOM, BOOT, LEVEL = "2026-03-01", "2026-12-19", 20, 200, 20_000, .80


# ------------------------------------------------------------------ small parts
def first_bar(t, ms: int) -> int:
    i = int(np.searchsorted(t, ms, side="left"))
    return i if i < len(t) else -1


def one_a_coin(coin, start, end) -> list:
    """Trades in the order of time, those of a coin that is still held are skipped."""
    free, out = {}, []
    for i in np.argsort(start, kind="stable").tolist():
        if start[i] >= free.get(coin[i], -1):
            free[coin[i]] = end[i]
            out.append(i)
    return out


def book(trades: list, grid, px: dict, slots: int = SLOTS):
    """trades: (coin, bought ms, price, sold ms, price). (capital, share invested) at every grid moment and the trades taken."""
    ev = sorted([(x[1], 1, i) for i, x in enumerate(trades)] + [(x[3], 0, i) for i, x in enumerate(trades)])
    cash, live, out, eq, inv, took, k = 1., {}, set(), np.ones(len(grid)), np.zeros(len(grid)), [], 0

    def worth(g):
        return sum(q * float(px[trades[i][0]][g]) for i, q in live.items())
    last = 1.
    for g, now in enumerate(np.asarray(grid).tolist()):
        while k < len(ev) and ev[k][0] <= now:
            _, buy, i = ev[k]
            k += 1
            c, p = trades[i][0], trades[i][2]
            if not buy:
                if i in live:
                    cash += live.pop(i) * trades[i][4] * P.KEEP
                    out.discard(c)
            elif len(live) < slots and c not in out:
                pay = min(last / slots, cash)
                cash -= pay
                live[i] = pay / p
                out.add(c)
                took.append(i)
        v = worth(g)
        last = eq[g] = cash + v
        inv[g] = v / last
    return eq, inv, took


def kept(lg, a: int, b: int, holds: list) -> float:
    """Share of the log gain of the rise a..b earned while in position; holds are (bar in, bar out[, log price in, log price out])
    without overlap; a purchase or a sale inside a..b counts at its own price."""
    s = 0.
    for x, y, *q in holds:
        p, r = q or (lg[x], lg[y])
        if y >= a and x <= b and (x, y) != (b, b):
            s += float((r if y < b else lg[b]) - (p if x >= a else lg[a]))
    return s / float(lg[b] - lg[a])


def answers(r: dict) -> dict:
    return {"EXIT": bool(r["net"] > 0 and r["p_book"] >= LEVEL and r["fall"] <= r["fall_current"] + 10),
            "SIGNAL": bool(r["p_money"] >= LEVEL and r["rank_random"] >= LEVEL)}


# ------------------------------------------------------------------ one coin
def _coin(a):
    """For the bars asked: (sale ms, sale price without costs, purchase price at the open, early, full), and the bars of the coin."""
    import experiment_p6_newdata as E
    import p6_depth as D
    sym, want = a
    Y.use_new_store()
    b = E.own_bars(sym)
    if not len(b["t"]):
        return sym, None
    g = T.mend(b)[-1]
    if g["t"][-1] < T.ms(FROM):
        return sym, None
    s = P.prepare(g)
    lab, out, end = P.labels(s), {}, int(g["t"][-1]) + P.BAR_MS
    for t in want:
        e = first_bar(g["t"], t)
        if e < 60 or g["t"][e] != t or e >= len(g["t"]) - 1 or not np.isfinite(s["sd"][e - 1]):
            continue
        q = D.exit_b(s, e)
        done = q["x"] > 0
        y = P.grade(s, lab, e, {"x": q["x"], "net": q["net"] if done else q["last"]})
        out[t] = (int(g["t"][q["x"]]) if done else end, float(s["o"][q["x"]] if done else s["c"][-1]), float(s["o"][e]),
                  float(y["early"]) if y["known"] else np.nan, float(y["full"]) if y["known"] else np.nan, done)
    k = g["t"] >= T.ms(FROM)
    rises = [(int(g["t"][r["t0"]]) + P.BAR_MS, int(g["t"][r["t1"]]) + P.BAR_MS) for r in lab["rises"]]
    return sym, (g["t"][k], s["o"][k], float(s["c"][-1]), out, [r for r in rises if r[0] >= T.ms(FROM)])


def draws(x, month) -> np.ndarray:
    _, i = np.unique(month, return_inverse=True)
    n = i.max() + 1
    s, c = np.bincount(i, x, n), np.bincount(i, minlength=n)
    z = np.random.default_rng(1227).integers(0, n, (BOOT, n))
    return s[z].sum(1) / c[z].sum(1)


def interval(v) -> list:
    return [round(float(q), 3) for q in np.percentile(v, [10, 90])]


# ------------------------------------------------------------------ the study
def study() -> dict:
    import execution_replay as R
    import experiment_p6_newdata as E
    tr, _ = R.load_events(FROM, path=E.DATA.parents[1] / "files" / "bot_events.jsonl")   # the live journal of the main checkout
    ms = lambda d: int(d.timestamp() * 1000)                       # noqa: E731
    N = [(x["sym"], ms(x["ts"]), x["price"], ms(x["exit_ts"]), x["exit_price"]) for x in tr if x["price"] and x["exit_price"] and ms(x["ts"]) < T.ms(LAST)]
    bar = lambda t: -(-t // P.BAR_MS) * P.BAR_MS                   # noqa: E731
    want = sorted({bar(x[1]) for x in N})
    watch = Y.coins()
    syms = sorted(set(watch) | {x[0] for x in N})
    with Pool(5) as p:
        Z = {s: z for s, z in p.imap_unordered(_coin, [(s, want) for s in syms], 2) if z}
    grid = np.arange(T.ms(FROM), max(int(z[0][-1]) for z in Z.values()) + 2 * P.BAR_MS, P.BAR_MS)
    px = {}
    for s, (t, o, c, _, _) in Z.items():
        v = np.full(len(grid), np.nan)
        v[(t - grid[0]) // P.BAR_MS] = o
        v[(int(t[-1]) - grid[0]) // P.BAR_MS + 1:] = c
        px[s] = v
    use = [x for x in N if x[0] in Z and bar(x[1]) in Z[x[0]][3]]
    pat = [(x[0], x[1], x[2], *Z[x[0]][3][bar(x[1])][:2]) for x in use]
    K = one_a_coin([x[0] for x in pat], [x[1] for x in pat], [x[3] for x in pat])
    net = np.array([100 * (pat[i][4] / pat[i][2] * P.KEEP - 1) for i in K])
    cur = np.array([100 * (use[i][4] / use[i][2] * P.KEEP - 1) for i in K])
    cur_all = np.array([100 * (x[4] / x[2] * P.KEEP - 1) for x in use])
    month = P.months(np.array([pat[i][1] for i in K]))
    # against ordinary coins of the same bar
    ordinary = {}
    for t in want:
        v = [100 * (Z[s][3][t][1] / Z[s][3][t][2] * P.KEEP - 1) for s in watch if s in Z and t in Z[s][3]]
        ordinary[t] = (float(np.mean(v)), v) if len(v) >= 20 else (np.nan, v)
    g = [Z[pat[i][0]][3][bar(pat[i][1])] for i in K]
    at_open = np.array([100 * (q[1] / q[2] * P.KEEP - 1) for q in g])
    base = np.array([ordinary[bar(pat[i][1])][0] for i in K])
    ok = np.isfinite(base)
    zn, zm, zd = draws(net, month), draws((at_open - base)[ok], month[ok]), draws(net - cur, month)
    # books
    eq, inv, took = book(pat, grid, px)
    eq_c, inv_c, took_c = book(use, grid, px)
    fall = lambda e: 100 * float((1 - e / np.maximum.accumulate(e)).max())      # noqa: E731
    lr = np.diff(np.log(eq)) - np.diff(np.log(eq_c))
    zb = draws(lr, P.months(grid[1:]))
    A = np.array([px[s] for s in watch if s in px])
    with np.errstate(invalid="ignore"):
        step = np.r_[0, np.nanmean(A[:, 1:] / A[:, :-1] - 1, axis=0)]
    basket = lambda f: np.cumprod(1 + f * step)                    # noqa: E731
    G = []
    for q in range(RANDOM):
        rng, live, rnd = np.random.default_rng((1227, q)), {}, []
        for i in took:
            t, b = pat[i][1], bar(pat[i][1])
            live = {s: e for s, e in live.items() if e > t}
            free = [s for s in watch if s in Z and b in Z[s][3] and s not in live]
            if not free:
                continue
            s = free[rng.integers(len(free))]
            e, pe, po = Z[s][3][b][:3]
            live[s] = e
            rnd.append((s, b, po, e, pe))
        e, _, _ = book(rnd, grid, px)
        G.append((e[-1], fall(e)))
    G = np.array(G)
    # multi-day rises
    ix = lambda t: int(np.clip((t - grid[0]) // P.BAR_MS, 0, len(grid) - 1))     # noqa: E731
    share = {}
    for name, tl in (("current", [use[i] for i in one_a_coin([x[0] for x in use], [x[1] for x in use], [x[3] for x in use])]), ("patient", [pat[i] for i in K])):
        h, num, den = {}, 0., 0.
        for x in tl:
            h.setdefault(x[0], []).append((ix(x[1]), ix(x[3]), np.log(x[2]), np.log(x[4])))
        for s in watch:
            if s not in Z:
                continue
            lg = np.log(px[s])
            for a, b in Z[s][4]:
                a, b = ix(a), ix(b)
                if np.isfinite(lg[a:b + 1]).all() and lg[b] > lg[a]:
                    num += kept(lg, a, b, h.get(s, [])) * (lg[b] - lg[a])
                    den += lg[b] - lg[a]
        share[name] = 100 * num / den
    early = np.array([q[3] for q in g])
    same_early = np.array([np.nanmean([Z[s][3][bar(pat[i][1])][3] for s in watch if s in Z and bar(pat[i][1]) in Z[s][3]] or [np.nan]) for i in K])
    order = np.sort(net)
    r = {"signals": len(N), "usable": len(use), "patient_trades": len(K), "net": float(net.mean()), "net_80": interval(zn), "p_net": float((zn > 0).mean()), "median": float(np.median(net)),
         "won": 100 * float((net > 0).mean()), "net_without_best_2pct": float(order[:-max(1, round(.02 * len(order)))].mean()), "days_held": float(np.mean([(pat[i][3] - pat[i][1]) / T.DAY for i in K])),
         "open_at_the_end": sum(not q[5] for q in g), "current_same_trades": float(cur.mean()), "current_all_trades": float(cur_all.mean()), "patient_minus_current": float((net - cur).mean()),
         "patient_minus_current_80": interval(zd), "at_open": float(at_open.mean()), "ordinary": float(base[ok].mean()), "money": float((at_open - base)[ok].mean()), "money_80": interval(zm), "p_money": float((zm > 0).mean()),
         "months": {int(m) % 12 + 1: {"trades": int((month == m).sum()), "net": round(float(net[month == m].mean()), 2), "current": round(float(cur[month == m].mean()), 2),
                                      "money": round(float((at_open - base)[ok & (month == m)].mean()), 2)} for m in np.unique(month)},
         "growth": float(eq[-1]), "growth_current": float(eq_c[-1]), "p_book": float((zb > 0).mean()), "fall": fall(eq), "fall_current": fall(eq_c), "book_trades": len(took), "book_trades_current": len(took_c),
         "invested": float(inv.mean()), "invested_current": float(inv_c.mean()), "basket_patient_share": float(basket(inv.mean())[-1]), "basket_current_share": float(basket(inv_c.mean())[-1]), "basket_full": float(basket(1.)[-1]),
         "basket_fall_patient_share": fall(basket(inv.mean())), "random_books_10_50_90": [float(v) for v in np.percentile(G[:, 0], [10, 50, 90])], "random_fall_median": float(np.median(G[:, 1])), "rank_random": float((eq[-1] > G[:, 0]).mean()),
         "rise_kept_pct": share, "rises": sum(len(Z[s][4]) for s in watch if s in Z), "early": 100 * float(np.nanmean(early)), "early_ordinary": 100 * float(np.nanmean(same_early))}
    r["answers"] = answers(r)
    return r


def main(argv=None) -> int:
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    r = study()
    (T.RES / "PATIENT_EXIT.json").write_text(json.dumps({"spec": "bot-signals-patient-exit-1227-spec.md", "result": r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
