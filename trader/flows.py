"""Do multi-day trades earn more after a week of exchange outflows? (exchange-flows-1222-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -u flows.py gate | codes | look [--recheck]
gate reads prices only, codes reads transfers only; look joins them and runs only behind an open gate.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import holders as H               # noqa: E402
import low_turnover as L          # noqa: E402
import p6_core as P               # noqa: E402

NEVER, MIN_TOKENS, PAST, PAST_MIN, MIN_WEEK, BOUND = 10 ** 6, 2, 26, 12, 9, 2.0
WINDOW = ("2020-01-01", "2023-01-01", "2023-07-01")       # entries from, entries before, last bar for exits
FIELDS = ("coin", "src", "t", "sd", "pos", "age", "turn", "x", "net")


# ------------------------------------------------------------------ flows
def exchange_from(z: dict, n: int, code) -> np.ndarray:
    """First week in which each address is known as an exchange, else NEVER."""
    hub, touch = np.full(n, NEVER), []
    for i in np.unique(z["tok"]):
        k = z["tok"] == i
        w, a, b = z["week"][k], z["src"][k].astype(np.int64), z["dst"][k].astype(np.int64)
        for v in range(int(w.min()), int(w.max()) + 1):
            q = slice(*np.searchsorted(w, (v - H.HUB_WEEKS + 1, v + 1)))
            p = np.unique(np.r_[a[q] * n + b[q], b[q] * n + a[q]]) // n
            u, c = np.unique(p, return_counts=True)
            u = u[c >= H.HUB_PEERS]
            hub[u] = np.minimum(hub[u], v)
        f = np.full(n, NEVER)
        np.minimum.at(f, np.r_[a, b], np.r_[w, w])
        u = np.flatnonzero(f < NEVER)
        touch.append(np.c_[u, f[u]])
    t = np.concatenate(touch)
    t = t[np.lexsort((t[:, 1], t[:, 0]))]
    u, first, c = np.unique(t[:, 0], return_index=True, return_counts=True)
    many = np.full(n, NEVER)
    ok = c >= MIN_TOKENS
    many[u[ok]] = t[first[ok] + MIN_TOKENS - 1, 1]
    out = np.maximum(hub, many)
    out[np.asarray(code)] = NEVER
    return out


def net_in(z: dict, ex, n: int, burn: int, tokens: int, weeks: int) -> np.ndarray:
    """(tokens, weeks): received by exchanges from others minus sent to others; NaN before the first transfer of the token."""
    a, b, w = z["src"].astype(np.int64), z["dst"].astype(np.int64), z["week"].astype(np.int64)
    W = NEVER + 1
    key = np.r_[a * n + b, b * n + a]                     # address, peer
    u, first = np.unique(key, return_inverse=True)
    f = np.full(len(u), NEVER, np.int64)
    np.minimum.at(f, first, np.r_[w, w])
    who, peer = u // n, u % n
    met, met_ex = np.sort(who * W + f), np.sort(who * W + np.maximum(f, ex[peer]))

    def count(k, x, v):
        return np.searchsorted(k, x * W + v, "right") - np.searchsorted(k, x * W, "left")
    got, gave = np.full(n, NEVER, np.int64), np.full(n, NEVER, np.int64)
    np.minimum.at(got, b, np.maximum(w, ex[a]))
    np.minimum.at(gave, a, np.maximum(w, ex[b]))
    s, d = ex[a] <= w, ex[b] <= w
    k = np.flatnonzero((s ^ d) & (w < weeks))
    o, v = np.where(s[k], b[k], a[k]), w[k]
    sat = (got[o] <= v) & (gave[o] <= v) & (count(met, o, v) == count(met_ex, o, v))
    keep = (o >= burn) & ~sat
    k = k[keep]
    out = np.zeros((tokens, weeks))
    np.add.at(out, (z["tok"][k].astype(int), w[k]), np.where(d[k], z["amt"][k], -z["amt"][k]))
    for i in range(tokens):
        q = w[z["tok"] == i]
        out[i, :int(q.min()) if len(q) else weeks] = np.nan
    return out


def score(f) -> np.ndarray:
    out = np.full(f.shape, np.nan)
    for i in range(f.shape[0]):
        for w in range(PAST_MIN, f.shape[1]):
            p = f[i, max(0, w - PAST):w]
            p = p[np.isfinite(p)]
            if len(p) >= PAST_MIN and p.std(ddof=1) > 0:
                out[i, w] = -f[i, w] / p.std(ddof=1)
    return out


def select(week, s):
    """(selected, used): the best third of every week with at least MIN_WEEK scored tokens."""
    sel, ok = np.zeros(len(s), bool), np.zeros(len(s), bool)
    for w in np.unique(week):
        k = np.flatnonzero((week == w) & np.isfinite(s))
        if len(k) >= MIN_WEEK:
            ok[k] = True
            sel[k[np.argsort(-s[k], kind="stable")[:len(k) // 3]]] = True
    return sel, ok


def entry_ms(week: int) -> int:
    return ((week + 1) * H.WEEK + 4 * 3600) * 1000


# ------------------------------------------------------------------ gate and verdict
def detectable(week, v, draws: int = 2000) -> float:
    r, d = np.random.default_rng(29), []
    for _ in range(draws):
        sel, ok = select(week, r.random(len(v)))
        d.append(v[sel].mean() - v[ok & ~sel].mean())
    return 2.8 * float(np.std(d))


def gate(effect: float) -> str:
    return "OPEN" if effect <= BOUND else "STOP"


def verdict(c: dict) -> str:
    ok = c["diff_lo"] > 0 and c["matched"] > 0 and c["basket"] > 0 and sum(x > 0 for x in c["years"]) >= 2
    return "PASSED" if ok else "NOT_PASSED"


# ------------------------------------------------------------------ trades
def rows(coin: str, b: dict, lo: int, hi: int, gone: bool, weekly: bool) -> dict:
    """Weekly entries (src) if asked for, and control entries at every 11th other bar."""
    import p6_depth as D
    out, last = [], int(b["t"][-1])
    for g in P.split(b):
        n = len(g["t"])
        if n < P.SD_DAYS * P.BPD + 2:
            continue
        s, w = P.prepare(g), L.trailing(g["q"])
        for e in range(L.DAYS * P.BPD, n - 1):
            t = int(g["t"][e])
            src = weekly and (t // 1000 - 4 * 3600) % H.WEEK == 0
            if not lo <= t < hi or not src and (t // P.BAR_MS + P._seed("flows", coin) % L.EVERY) % L.EVERY:
                continue
            a = int(s["low"][e - 1])
            if a < 0 or not (np.isfinite(s["sd"][e - 1]) and np.isfinite(s["atr"][e - 1])):
                continue
            r = D.exit_b(s, e)
            x = r["x"] if r["x"] > 0 else n - 1
            ratio = (1 + (r["net"] if r["x"] > 0 else r["last"])) / P.KEEP
            if r["x"] < 0 and gone and int(g["t"][-1]) == last:
                ratio *= L.HIT
            sd = float(s["sd"][e - 1])
            out.append((coin, src, t, sd, math.log(float(s["o"][e]) / float(s["c"][a])) / sd, float(e - a), float(w[e]), int(g["t"][x]),
                        100 * float(L.net_of(ratio, L.side_cost(w[e]), L.side_cost(w[x])))))
    return {f: np.array([r[i] for r in out], dtype=bool if f == "src" else None) for i, f in enumerate(FIELDS)}


def _coin(a):
    import experiment_p6_newdata as E
    sym, weekly, last = a
    lo, hi, end = (L.ms(d) for d in WINDOW)
    b = E.own_bars(sym)
    if not len(b["t"]):
        return None
    gone, k = int(b["t"][-1]) < min(last - L.DEAD, end), b["t"] < end
    if not k.any():
        return None
    b = {x: v[k] for x, v in b.items()}
    return b["t"], b["o"], rows(sym, b, lo, hi, gone, weekly)


def trades(tokens) -> dict:
    """All entries with `held` = net minus the basket of all pairs over the same hours."""
    import experiment_p6_newdata as E
    import p6_depth as D
    import p6_null as U
    names, tokens = E.own_pairs(), set(tokens)
    with Pool(8) as p:
        last = max(p.map(E._last, names, 16))
        z = [q for q in p.map(_coin, [(s, s in tokens, last) for s in names], 4) if q]
    r = U.join([q[2] for q in z])
    m = D.Market({i: q[:2] for i, q in enumerate(z)})
    r["held"] = r["net"] - 100 * m.held(m.bar(r["t"]), m.bar(r["x"]))
    r["week"] = (r["t"] // 1000 // H.WEEK).astype(int) - 1                # the week whose flows are known at the entry
    return r


def eligible() -> list:
    """The 96 tokens the 30 were drawn from (holders-pilot-1222-spec.md)."""
    d = H.store().parent / "review_1222"
    q = json.loads((d / "density.json").read_text())
    return sorted(s for s in json.loads((d / "contracts.json").read_text()) if 5e4 <= q[s] <= 1e6)


def run_gate() -> dict:
    all96, mine = eligible(), list(H.pilot())
    r = trades(all96)
    out = {}
    for name, use in (("30_tokens", mine), ("96_tokens", all96)):
        k = r["src"] & np.isin(r["coin"], use)
        e = detectable(r["week"][k], r["held"][k])
        out[name] = {"trades": int(k.sum()), "weeks": int(len(np.unique(r["week"][k]))), "sd_of_a_trade_pp": float(r["held"][k].std()),
                     "detectable_pp": e, "gate": gate(e)}
    return {"bound_pp": BOUND, "median_hold_days": float(np.median((r["x"] - r["t"])[r["src"]]) / 86_400_000), **out}


# ------------------------------------------------------------------ transfers
def codes(workers: int = 6) -> int:
    z, names, *_ = H.load()
    f = H.store() / "codes.json"
    have = json.loads(f.read_text())
    c = np.flatnonzero(exchange_from(z, len(names), np.zeros(len(names), bool)) < NEVER)
    todo = [names[i] for i in c if names[i] not in have]
    print(len(c), "candidates for exchanges, to ask", len(todo), flush=True)

    def one(a):
        i, x = a
        for k in range(8):
            try:
                return x, len(H.call(H.NODES[H.node_of(i, k)][0], "eth_getCode", ["0x" + x, "latest"], 20)) > 2
            except (OSError, H.TooMany):
                time.sleep(1 + k)
        return x, None
    with ThreadPoolExecutor(workers) as p:
        have.update({x: v for x, v in p.map(one, enumerate(todo)) if v is not None})
    f.write_text(json.dumps(have))
    left = [names[i] for i in c if names[i] not in have]
    print("exchanges", sum(not have.get(names[i], True) for i in c), "contracts", sum(have.get(names[i], False) for i in c), "left", len(left))
    return len(left)


def look() -> dict:
    import experiment_p6_newdata as E
    import n_common as N
    import p6_null as U
    z, names, burn, w0, last = H.load()
    have = json.loads((H.store() / "codes.json").read_text())
    n = len(names)
    cand = exchange_from(z, n, np.zeros(n, bool)) < NEVER
    if any(names[i] not in have for i in np.flatnonzero(cand)):
        raise SystemExit("codes are not complete")
    ex = exchange_from(z, n, np.array([have.get(x, False) for x in names], bool))
    pairs = list(H.pilot())
    s = score(net_in(z, ex, n, burn, len(pairs), last))   # the last week is not complete
    r = trades(pairs)
    q, col = np.full(len(r["t"]), np.nan), {p: i for i, p in enumerate(pairs)}
    for j in np.flatnonzero(r["src"]):
        w = int(r["week"][j]) - w0
        if 0 <= w < s.shape[1]:
            q[j] = s[col[str(r["coin"][j])], w]
    sel, ok = np.zeros(len(q), bool), np.zeros(len(q), bool)
    k = np.flatnonzero(r["src"])
    sel[k], ok[k] = select(r["week"][k], q[k])
    rest, m, v = ok & ~sel, P.months(r["t"]), r["held"]
    d = E._diff_ci(v, sel, rest, m, .05, 20_000)
    y = r["t"].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    by = {int(u): float(v[sel & (y == u)].mean() - v[rest & (y == u)].mean()) for u in np.unique(y[ok])}

    def matched(g):
        c = {x: a[g | ~r["src"]] for x, a in r.items()}
        i, nb = U.neighbours(c)
        return {**U.compare(c, "held", i, nb), "balance_sd": U.balance(c, i, nb)}

    def ci(x, g):
        o = N.cluster_ci(x[g], m[g], boot=20_000)
        return {a: o[a] for a in ("mean", "lo", "hi", "n", "n_clusters")}
    mt = {"selected": matched(sel), "rest": matched(rest)}
    c = {"diff_lo": d["lo"], "matched": mt["selected"]["mean"], "basket": float(v[sel].mean()), "years": list(by.values())}
    return {"verdict": verdict(c), "exchanges": int((ex < NEVER).sum()), "selected_minus_rest": d, "by_year": by, "matched": mt,
            "minus_basket": {"selected": ci(v, sel), "rest": ci(v, rest)}, "net": {"selected": ci(r["net"], sel), "rest": ci(r["net"], rest)},
            "detectable_pp": detectable(r["week"][ok], v[ok])}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import p6_null as U
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["codes"]:
        return int(codes() > 0)
    if a[:1] not in (["gate"], ["look"]):
        print(__doc__)
        return 0
    PV.require_clean()
    f = E.RES / f"FLOWS_{a[0].upper()}.json"
    if a[0] == "look":
        if json.loads((E.RES / "FLOWS_GATE.json").read_text(encoding="utf-8"))["30_tokens"]["gate"] != "OPEN":
            sys.exit("the gate is closed")
        if f.exists() and "--recheck" not in a:
            sys.exit("the look was already taken")
    r = json.loads(json.dumps(run_gate() if a[0] == "gate" else look()))
    if "--recheck" in a:
        bad = U.differences(r, json.loads(f.read_text(encoding="utf-8")))
        print(f"DIFFERENT FROM THE FIRST RUN: {bad}" if bad else f"reproduced, {len(r)} fields")
        return 0
    f.write_text(json.dumps({"spec": "exchange-flows-1222-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
