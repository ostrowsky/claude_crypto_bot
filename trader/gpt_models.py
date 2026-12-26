"""GPT's models B, D, D+QVK, B via D+RV against shuffled worlds and same-position bars (gpt-models-null-1222-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -u gpt_models.py bars | run [--recheck]
Reads bars before 2024 only. No network, no order. D's score is a re-creation (spec section 2).
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402
import p6_null as N0              # noqa: E402

DAY, BLOCK, WORLDS = 86_400_000, 360, 20
LAGS = (0, 1, 2, 3, 6)
LO, HI, END = "2018-01-01", "2023-11-01", "2024-01-01"
YEARS = range(2018, 2024)
NF, PENALTY, MIN_FIT, MIN_CLASS = 25, 10., 500, 20
MODELS = ("B", "D", "D+QVK", "B via D+RV")
ALPHA = .05 / len(MODELS)


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


# ------------------------------------------------------------------ worlds
def shuffle(b: dict, world: int) -> dict:
    """World 0 is the real one. Otherwise bars are permuted inside 60-day calendar blocks, in the same order for every coin."""
    if world == 0:
        return b
    if world >= 1000:                                               # single bars moved about are predictable (shuffle-defect-1226-spec.md)
        import fair_game
        return fair_game.fair(b, world)
    slot = b["t"] // P.BAR_MS
    ix, blk = np.arange(len(slot)), slot // BLOCK
    for u in np.unique(blk):
        k = np.flatnonzero(blk == u)
        key = np.random.default_rng((world, int(u))).random(BLOCK)[slot[k] % BLOCK]
        ix[k] = k[np.argsort(key)]
    prev = np.r_[b["o"][0], b["c"][:-1]]
    c = b["o"][0] * np.cumprod((b["c"] / prev)[ix])
    p = np.r_[b["o"][0], c[:-1]]
    return {"t": b["t"], "q": b["q"][ix], "c": c, **{k: p * (b[k] / prev)[ix] for k in "ohl"}}


# ------------------------------------------------------------------ B and the checkpoints of D
def b_signals(s: dict, p6: list) -> list:
    c, l, sd, low = s["c"], s["l"], s["sd"], s["low"]
    j = np.arange(3, len(c) - 1)
    j = j[low[j] >= 0]
    age = j - low[j]
    with np.errstate(invalid="ignore"):
        rise = np.log(c[j] / c[low[j]]) / sd[j]
        ok = ((age >= 2) & (age <= 12) & (rise >= .25) & (rise <= 1) & (l[j] > l[j - 1]) & (l[j - 1] > l[j - 2])
              & (c[j] > c[j - 1]) & (c[j] > c[j - 2]) & (c[j] > c[j - 3]))
    p6, out, last, used = set(p6), [], -6, -1
    for k in j[ok]:
        e = int(k) + 1
        if low[k] == used or e - last < 6 or any(i in p6 for i in range(e - 5, e + 1)):
            continue
        last, used = e, low[k]
        out.append(e)
    return out


def ready(s: dict) -> np.ndarray:
    """Bar whose close resolves the label of a fill at bar i, -1 while unknown."""
    out, a = np.full(len(s["c"]), -1), 0
    for lo, pk in s["resets"]:
        j = pk + 1 + int(np.argmax(s["low"][pk + 1:] != lo))
        out[a:pk + 1] = j
        a = pk + 1
    return out


def features(s: dict, e: int, w: int, src: int, btc: dict) -> list:
    """Known at the open of bar e; w = bar of the first signal; src 0 quiet P6, 1 other P6, 2 B; btc = {time: log close}."""
    c, h, l, q, j = s["c"], s["h"], s["l"], s["q"], e - 1
    sd, a, p = float(s["sd"][j]), int(s["low"][j]), float(c[j])
    gain, peak = math.log(p / c[a]), math.log(c[a:e].max() / c[a])
    need = max(math.log(1.08), 4 * float(s["sd"][a]), 3 * peak)
    up = c[e - 6:e] > c[e - 7:e - 1]
    f, lo6 = q[e - 6:e], l[e - 6:e].min()
    span = h[e - 6:e].max() - lo6
    t = int(s["t"][j])
    b1, b0 = btc.get(t), btc.get(t - 6 * P.BAR_MS)
    miss = b1 is None or b0 is None
    m24 = math.log(p / c[j - 6])
    since = c[w - 1:e]
    return [src == 2, src == 0, sd, s["atr"][j] / p, *(math.log(p / c[j - n]) / sd for n in (1, 3, 6, 18, 42)), math.log1p(j - a),
            gain / sd, peak / sd, need / sd, (need - gain) / sd, f[up].sum() / max(f.sum(), 1e-15),
            math.log((1 + f.sum()) / (1 + q[e - 12:e - 6].sum())), span / p / sd, (p - lo6) / max(span, 1e-15),
            math.log(l[e - 3:e].min() / l[e - 6:e - 3].min()) / sd, math.log(p / c[e - 42:e].mean()) / sd,
            math.log(p / c[w - 1]) / sd, math.log(since.max() / p) / sd, 0. if miss else (m24 - (b1 - b0)) / sd, miss, e - w]


# ------------------------------------------------------------------ the score
def fit(x, y, penalty: float = PENALTY):
    mu, sg = x.mean(0), x.std(0)
    sg = np.where(sg > 1e-12, sg, 1)
    z, y = np.c_[np.ones(len(x)), (x - mu) / sg], np.asarray(y, float)
    w, reg = np.zeros(z.shape[1]), np.r_[0, np.full(x.shape[1], penalty)]
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        step = np.linalg.solve((z * (p * (1 - p))[:, None]).T @ z + np.diag(reg + 1e-9), z.T @ (y - p) - reg * w)
        w = w + step
        if abs(step).max() < 1e-8:
            break
    return mu, sg, w


def predict(m, x) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(m[2][0] + ((x - m[0]) / m[1]) @ m[2][1:], -30, 30)))


def percentile(ref, v) -> np.ndarray:
    return np.searchsorted(np.sort(ref), v, side="right") / len(ref)


def scores(x, y, t, resolved, group) -> np.ndarray:
    """Rank of each checkpoint among the earlier ones of its group; the model of a year sees labels resolved before it."""
    out = np.full(len(t), np.nan)
    for u in YEARS:
        a, b = ms(f"{u}-01-01"), ms(f"{u + 1}-01-01")
        tr, now, past = (resolved > 0) & (resolved < a), (t >= a) & (t < b), t < a
        if tr.sum() < MIN_FIT or min(y[tr].sum(), (~y[tr]).sum()) < MIN_CLASS or not now.any():
            continue
        p = predict(fit(x[tr], y[tr]), x)
        for g in np.unique(group[now]):
            r, k = past & (group == g), now & (group == g)
            if r.any():
                out[k] = percentile(p[r], p[k])
    return out


def plan(rank, is_b) -> np.ndarray:
    """Column of the purchase in [signals, LAGS], -1 when none; a missing score never buys."""
    ok = np.nan_to_num(rank, nan=-1.) >= 2 / 3
    ok[:, 0] = ~is_b & (np.nan_to_num(rank[:, 0], nan=-1.) >= 5 / 6)
    return np.where(ok.any(1), ok.argmax(1), -1)


# ------------------------------------------------------------------ filters, inside one stream sorted by time (bar numbers)
def rule_r(t, priority) -> np.ndarray:
    out = np.zeros(len(t), bool)
    for u in np.unique(t):
        k = np.flatnonzero(t == u)
        out[k[np.argsort(-priority[k], kind="stable")][:(len(k) + 1) // 2]] = True
    return out


def rule_q(t, x, n: int) -> np.ndarray:
    d = np.zeros(n + 2)
    np.add.at(d, t, 1)
    np.add.at(d, np.minimum(x, n), -1)
    act = np.cumsum(d)
    return np.array([b > 0 and act[b - 1] <= np.median(act[max(0, b - 180):b]) for b in t], bool)


def rule_k(t, x, coin, R, bars: int = 84, need: int = 42) -> np.ndarray:
    """No other coin with an open trade correlates above 0.5. R[bar] = the log return known at that bar's close."""
    out = np.ones(len(t), bool)
    for u in np.unique(t):
        i = np.flatnonzero(t == u)
        held = np.unique(coin[(t < u) & (x > u)])
        W = R[max(0, u - bars):u].astype(float)
        if not len(held) or not len(W):
            continue
        ok = np.isfinite(W)
        Z = np.where(ok, W, 0)
        A, B = Z[:, coin[i]], Z[:, held]
        a, b = ok[:, coin[i]].astype(float), ok[:, held].astype(float)
        n = np.maximum(a.T @ b, 1)
        ma, mb = A.T @ b / n, a.T @ B / n
        v = ((A ** 2).T @ b / n - ma ** 2) * (a.T @ B ** 2 / n - mb ** 2)
        r = np.where((n >= need) & (v > 0), (A.T @ B / n - ma * mb) / np.sqrt(np.maximum(v, 1e-30)), -1)
        r[coin[i][:, None] == held[None, :]] = -1
        out[i] = r.max(1) <= .5
    return out


# ------------------------------------------------------------------ one world
def _bars() -> dict:
    import experiment_p6_newdata as E
    f = E.DATA / "gpt_models" / "bars_before_2024.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    with Pool(7) as p:
        z = dict(zip(E.own_pairs(), p.map(E.own_bars, E.own_pairs(), 8)))
    end, out = ms(END), {}
    for s, b in z.items():
        k = b["t"] < end
        g = [x for x in P.split({a: v[k] for a, v in b.items()}) if len(x["t"]) >= P.SD_DAYS * P.BPD + P.BPD] if k.any() else []
        if g:
            out[s] = g
    f.parent.mkdir(exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def _entry(s, lab, rd, e) -> tuple:
    """(position facts, grade, trade) of a fill at bar e; exit B, a cut trade closes at the last close."""
    import p6_depth as D
    r, n, j, a = D.exit_b(s, e), len(s["c"]), e - 1, int(s["low"][e - 1])
    net, x = (r["net"], r["x"]) if r["x"] > 0 else (r["last"], n - 1)
    d = P.grade(s, lab, e, {"x": r["x"], "net": net})
    sd = float(s["sd"][j])
    return (int(s["t"][e]), sd, math.log(float(s["o"][e]) / float(s["c"][a])) / sd, float(e - a), float(s["q"][max(0, e - 180):e].mean()) * 6,
            d["known"], 100. * d["early"] if d["known"] else float("nan"), 100. * d["full"] if d["known"] else float("nan"), 100 * net, x - e)


COL = ("t", "sd", "pos", "age", "turn", "known", "early", "full", "net", "h")


def _table(rows, extra) -> dict:
    z = list(zip(*rows))
    return {f: np.array(z[i], bool if f == "known" else None) for i, f in enumerate(COL + extra)}


def collect(bars: dict, world: int):
    """Checkpoints of every signal, the control bars and the open prices of one world."""
    btc = {}
    for g in bars["BTCUSDT"]:
        g = shuffle(g, world)
        btc.update(zip(g["t"].tolist(), np.log(g["c"]).tolist()))
    ck, X, ctl, opens, lo, hi, sid = [], [], [], {}, ms(LO), ms(HI), 0
    for ci, sym in enumerate(sorted(bars)):
        segs = [shuffle(g, world) for g in bars[sym]]
        opens[ci] = (np.concatenate([g["t"] for g in segs]), np.concatenate([g["o"] for g in segs]))
        for g in segs:
            s = P.prepare(g)
            lab, rd, n = P.labels(s), ready(s), len(g["t"])
            quiet = P.setups(s)[0]
            p6 = [int(e) for e in P.entries(s)["signal"] if e < n]
            sig = sorted([(e, 0 if quiet[max(0, e - 4)] else 1) for e in p6] + [(e, 2) for e in b_signals(s, p6)])
            for w, src in sig:
                if s["low"][w - 1] < 0 or w < 60:
                    continue
                for c, k in enumerate(LAGS):
                    e = w + k
                    if e < n:
                        r = int(rd[e])
                        ck.append(_entry(s, lab, rd, e) + (ci, sid, src, c, int(g["t"][r]) + P.BAR_MS if r >= 0 and lab["first"] < e else -1))
                        X.append(features(s, e, w, src, btc))
                sid += 1
            z = np.arange(1, n)
            for e in z[((g["t"][z] // P.BAR_MS + P._seed("null", sym) % N0.EVERY) % N0.EVERY == 0)].tolist():
                if lo <= g["t"][e] < hi and s["low"][e - 1] >= 0 and s["sd"][e - 1] == s["sd"][e - 1]:
                    ctl.append(_entry(s, lab, rd, e) + (ci,))
    return _table(ck, ("coin", "sid", "src", "col", "resolved")), np.array(X, float), _table(ctl, ("coin",)), opens


def take(r: dict, k) -> dict:
    return {f: v[k] for f, v in r.items()}


def streams(ck: dict, X, opens: dict, m) -> dict:
    """The purchases of the four models, whole history."""
    rank = scores(X, np.nan_to_num(ck["early"]) > 0, ck["t"], ck["resolved"], ck["src"] * 5 + ck["col"])
    n = int(ck["sid"].max()) + 1
    M, where, isb = np.full((n, 5), np.nan), np.full((n, 5), -1), np.zeros(n, bool)
    M[ck["sid"], ck["col"]], where[ck["sid"], ck["col"]] = rank, np.arange(len(rank))
    isb[ck["sid"]] = ck["src"] == 2
    p = plan(M, isb)
    got = np.flatnonzero(p >= 0)
    d = where[got, p[got]]
    d = d[np.argsort(ck["t"][d], kind="stable")]
    D = {**take(ck, d), "rank": rank[d]}
    R = np.full((len(m.level) + 1, len(opens)), np.nan, np.float32)               # open to open, known at the next open
    for c, (t, o) in opens.items():
        b = m.bar(t)
        k = np.flatnonzero(np.diff(b) == 1)
        R[b[k], c] = np.log(o[k + 1] / o[k])
    t = m.bar(D["t"])
    x = t + D["h"].astype(int)
    qvk = (D["sd"] <= .04) & rule_q(t, x, len(m.level)) & rule_k(t, x, D["coin"], R)
    V = D["src"] == 2
    BD = take(D, V)
    return {"B": take(ck, np.flatnonzero((ck["src"] == 2) & (ck["col"] == 0))), "D": D, "D+QVK": take(D, qvk),
            "B via D+RV": take(BD, (BD["sd"] <= .04) & rule_r(t[V], BD["rank"]))}


def against(sig: dict, ctl: dict, m, boot: int) -> dict:
    """One model: signals of the window against same-position bars outside its own signals' next 6 bars."""
    import n_common as C
    sig = take(sig, (sig["t"] >= ms(LO)) & (sig["t"] < ms(HI)))
    busy = {(c, u + k) for c, u in zip(sig["coin"].tolist(), m.bar(sig["t"]).tolist()) for k in range(N0.AFTER + 1)}
    free = np.array([(c, u) not in busy for c, u in zip(ctl["coin"].tolist(), m.bar(ctl["t"]).tolist())])
    f = COL + ("coin", "held", "reb")
    r = {k: np.concatenate([sig[k], ctl[k][free]]) for k in f}
    r["src"] = np.arange(len(r["t"])) < len(sig["t"])
    i, nb = N0.neighbours(r)
    s = r["src"] & r["known"]
    out = {"signals": int(r["src"].sum()), "coins": int(len(np.unique(sig["coin"]))), "matched": round(len(i) / max(1, int(r["src"].sum())), 3),
           "balance_sd": N0.balance(r, i, nb), "early": float(r["early"][s].mean()), "full": float(r["full"][s].mean()),
           "early_control": N0.compare(r, "early", i, nb, boot=boot), "net": float(np.nanmean(r["net"][r["src"]]))}
    for name, v in (("money", "held"), ("money_rebalanced", "reb")):
        out[name] = N0.compare(r, v, i, nb, boot=boot)
    if boot > 1000:
        d = r["held"][i] - np.nanmean(r["held"][nb], 1)
        mon = P.months(r["t"])[i]
        c = C.cluster_ci(d, mon, alpha=ALPHA, boot=boot)
        out["money"].update(lo_adj=c["lo"], hi_adj=c["hi"])
        out["net_ci"] = {k: v for k, v in C.cluster_ci(r["net"][i], mon, boot=boot).items() if k in ("mean", "lo", "hi", "n")}
        y = r["t"][i].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
        out["money_by_year"] = {int(u): [int((y == u).sum()), round(float(d[y == u].mean()), 3)] for u in np.unique(y)}
    return out


def world(w: int) -> dict:
    import p6_depth as D
    ck, X, ctl, opens = collect(_bars(), w)
    m = D.Market(opens)
    S = streams(ck, X, opens, m)
    for r in (*S.values(), ctl):
        i0 = m.bar(r["t"])
        i1 = np.minimum(i0 + r["h"].astype(int), len(m.level) - 1)
        r["held"], r["reb"] = r["net"] - 100 * m.held(i0, i1), r["net"] - 100 * m.rebalanced(i0, i1)
    return {k: against(S[k], ctl, m, 20_000 if w == 0 else 200) for k in MODELS}


# ------------------------------------------------------------------ study
def verdict(money: float, lo_adj: float, lo95: float, null_money: list, early: float, null_early: list) -> str:
    if lo_adj is not None and lo_adj > 0 and money > max(null_money):
        return "KEEP"
    if (lo95 is None or lo95 <= 0) and early <= max(null_early):
        return "CLOSED"
    return "NOT_SHOWN"


def study() -> dict:
    t0, z = time.time(), {}
    with Pool(7, maxtasksperchild=3) as p:
        for w, r in p.imap_unordered(_world, range(WORLDS + 1)):
            z[w] = r
            print(f"world {w} done, {len(z)}/{WORLDS + 1}, {time.time() - t0:.0f} s", flush=True)
    out = {"window": [LO, HI], "worlds": WORLDS, "models": {}}
    for k in MODELS:
        r = z[0][k]
        nm, ne, nf = ([z[w][k][a]["mean"] if a == "money" else z[w][k][a] for w in range(1, WORLDS + 1)] for a in ("money", "early", "full"))
        c = r["money"]
        r["shuffled"] = {"early": [min(ne), float(np.mean(ne)), max(ne)], "full": [min(nf), float(np.mean(nf)), max(nf)],
                         "money": [min(nm), float(np.mean(nm)), max(nm)], "signals": float(np.mean([z[w][k]["signals"] for w in range(1, WORLDS + 1)]))}
        r["detectable"] = None if c["lo"] is None else 2.8 * (c["hi"] - c["lo"]) / 3.92
        r["verdict"] = verdict(c["mean"], c["lo_adj"], c["lo"], nm, r["early"], ne)
        out["models"][k] = r
    return out


def _world(w):
    return w, world(w)


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["bars"]:
        b = _bars()
        print(len(b), "pairs", sum(len(g["t"]) for v in b.values() for g in v), "bars")
        return 0
    if a[:1] != ["run"]:
        print(__doc__)
        return 0
    f = E.RES / "GPT_MODELS_NULL.json"
    if "--recheck" not in a:
        PV.require_clean()
        if f.exists():
            sys.exit("already run")
    r = json.loads(json.dumps(study()))
    if "--recheck" in a:
        bad = N0.differences(r, json.loads(f.read_text(encoding="utf-8")))
        print(f"DIFFERENT FROM THE FIRST RUN: {bad}" if bad else f"reproduced, {len(r)} fields")
        return 0
    f.write_text(json.dumps({"spec": "gpt-models-null-1222-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
