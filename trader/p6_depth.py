"""P6 with exit B, two market measures and the coin's own futures order book (p6-own-depth-1220-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -u p6_depth.py build | power | measures | fetch i/n | look [--recheck]
Data live in the main checkout's trader/runtime (a worktree has none). Public GET only, no order, no key.
"""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

BAR, DAY, HOUR = P.BAR_MS, 86_400_000, 3_600_000
NAMES = ("bid_norm", "ask_norm", "net_1d", "net_3d", "skew", "recovery")
BACK = (0, 1, 2, 3, 4, 7, 14, 21, 28)
LAMBDAS = (10., 100., 1000., 10000.)
START, VALID, LOOK, END = "2023-02-01", "2024-01-01", "2025-01-01", "2026-01-01"
GAP = 30 * DAY


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


# ------------------------------------------------------------------ exit B
def exit_b(s: dict, e: int) -> dict:
    """p6_core.exit_from with the trail widened to 6 ATR after three rising closes and +2 ATR (spec section 1)."""
    c, atr, sd, o, n = s["c"], s["atr"], s["sd"], s["o"], len(s["c"])
    px, a0, k = float(o[e]), float(atr[e - 1]), 4
    pk, fl = px, px - 4 * a0
    arm, be = px * max(1.08, math.exp(4 * float(sd[e - 1]))), px / P.KEEP
    for j in range(e, n - 1):
        x = float(c[j])
        pk = max(pk, x)
        if k == 4 and j >= e + 2 and c[j] > c[j - 1] > c[j - 2] and x >= px + 2 * a0:
            k = 6
        fl = max(fl, pk - k * float(atr[j]))
        if pk >= arm:
            fl = max(fl, px + .85 * (pk - px))
        why = "trail" if x < fl else None
        if why is None and x > be:
            a = int(s["low"][j])
            if 0 <= a < e and j - a >= P.MIN_BARS:
                lo, hi = float(c[a]), float(c[s["high"][j]])
                g = math.log(hi / lo)
                if g >= max(P.GAIN, P.GAIN_SD * float(sd[a])) and lo <= px <= lo * math.exp(g / 3) and x >= lo + .8 * (hi - lo):
                    why = "zone"
        if why:
            return {"x": j + 1, "why": why, "net": float(o[j + 1]) / px * P.KEEP - 1}
    return {"x": -1, "why": "end", "net": float("nan"), "last": float(c[-1]) / px * P.KEEP - 1}


# ------------------------------------------------------------------ the market
class Market:
    """opens: {pair: (t, open)} on 4h bars."""

    def __init__(self, opens: dict, min_pairs: int = 5):
        z = [(a, o) for a, o in opens.values() if len(a)]
        self.t0 = int(min(a[0] for a, _ in z))
        n = int((max(a[-1] for a, _ in z) - self.t0) // BAR) + 1
        s, m = np.zeros(n), np.zeros(n)
        self.px, self.live = np.full((n, len(z)), np.nan, np.float32), np.zeros((n, len(z)), bool)
        for i, (a, o) in enumerate(z):
            k = ((a - self.t0) // BAR).astype(int)
            self.live[k, i] = True
            self.px[k, i] = o
            f = np.maximum.accumulate(np.where(self.live[:, i], np.arange(n), -1))
            self.px[:, i] = np.where(f >= 0, self.px[np.maximum(f, 0), i], np.nan)
            g = np.flatnonzero(np.diff(k) == 1)
            s[k[g + 1]] += np.clip(o[g + 1] / o[g] - 1, -.9, 3)
            m[k[g + 1]] += 1
        self.level = np.cumprod(1 + np.where(m >= min_pairs, s / np.maximum(m, 1), 0))

    def bar(self, t):
        return ((np.asarray(t, np.int64) - self.t0) // BAR).astype(int)

    def rebalanced(self, i0, i1):
        return self.level[np.asarray(i1)] / self.level[np.asarray(i0)] - 1

    def held(self, i0, i1):
        return np.array([float((self.px[b][w] / self.px[a][w]).mean()) - 1 for a, b in zip(i0, i1) for w in (self.live[a],)])


# ------------------------------------------------------------------ depth features
def days_needed(t: int) -> list:
    d = (int(t) - 1) // DAY
    return [d - k for k in BACK]


def features(b, t: int) -> np.ndarray:
    out = np.full(len(NAMES), np.nan)
    if b is None or not len(b["t"]):
        return out
    h, bid, ask, t = b["t"], b["bid"], b["ask"], int(t)
    day = (h - 1) // DAY

    def win(a, z, need=12):
        k = (h > t - a * HOUR) & (h <= t - z * HOUR) & np.isfinite(bid[:, 1]) & np.isfinite(ask[:, 1])
        return k if k.sum() >= need else None
    now, d1, d3 = win(24, 0), win(48, 24), win(96, 72)
    base = (int(t) - 1) // DAY
    norm = np.isin(day, [base - k for k in BACK if k >= 7])
    if now is None:
        return out

    def ln(k, m, x):
        return math.log(x[k, 1].mean() / x[m, 1].mean())

    def skew(k):
        return float(np.nanmean((bid[k, 5] - ask[k, 5]) / (bid[k, 5] + ask[k, 5])))
    if norm.sum() >= 48:
        out[0], out[1], out[4] = ln(now, norm, bid), ln(now, norm, ask), skew(now) - skew(norm)
    if d1 is not None:
        out[2] = ln(now, d1, bid) - ln(now, d1, ask)
    if d3 is not None:
        out[3] = ln(now, d3, bid) - ln(now, d3, ask)
    k = win(96, 0, 48)
    if k is not None:
        x = (bid[k, 1] + ask[k, 1])
        out[5] = math.log(x[-1] / x.min())
    return np.where(np.isfinite(out), out, np.nan)


# ------------------------------------------------------------------ model and verdict
def _z(X, f):
    return np.clip((np.where(np.isfinite(X), X, f["mu"]) - f["mu"]) / f["sd"], -5, 5)


def fit(X, y, lam: float) -> dict:
    f = {"mu": np.nan_to_num(np.nanmean(X, 0)), "sd": np.nan_to_num(np.nanstd(X, 0)) + 1e-12}
    z = _z(X, f)
    f["b"] = float(y.mean())
    f["m"] = z.mean(0)
    z = z - f["m"]
    f["w"] = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - f["b"]))
    f["cut"] = float(np.quantile(score(X, f), 2 / 3))
    return f


def score(X, f):
    return (_z(X, f) - f["m"]) @ f["w"] + f["b"]


def _expected(v, month, sd, cuts):
    _, i = np.unique(month * 3 + np.searchsorted(cuts, sd), return_inverse=True)
    return (np.bincount(i, v) / np.bincount(i))[i]


def judge(X, r: dict, boot: int = 20_000) -> dict:
    import n_common as N
    from experiment_p6_newdata import _diff_ci
    t, y = r["t"], r["early"].astype(float)
    has = np.isfinite(X).any(1) & r["known"]
    a = has & (t >= ms(START)) & (t < ms(VALID) - GAP)
    v = has & (t >= ms(VALID)) & (t < ms(LOOK) - GAP)
    gain = []
    for lam in LAMBDAS:
        f = fit(X[a], y[a], lam)
        s = score(X[v], f) >= f["cut"]
        gain.append(float(y[v][s].mean() - y[v][~s].mean()) if 0 < s.sum() < len(s) else -1.)
    lam = LAMBDAS[int(np.argmax(gain))]
    tr = has & (t >= ms(START)) & (t < ms(LOOK) - GAP)
    f = fit(X[tr], y[tr], lam)
    k = has & (t >= ms(LOOK)) & (t < ms(END)) & np.isfinite(r["rel_b_reb"]) & np.isfinite(r["rel_b_held"])
    sel, mon = score(X[k], f) >= f["cut"], P.months(t[k])
    out = {"n_train": int(a.sum()), "n_choice": int(v.sum()), "n_look": int(k.sum()), "n_selected": int(sel.sum()),
           "choice_gain_pp": [round(100 * g, 2) for g in gain], "lambda": lam, "weights": dict(zip(NAMES, f["w"].tolist())), "cut": f["cut"],
           "filled": np.isfinite(X[k]).mean(0).round(3).tolist()}
    share = float(sel.mean())
    if not .02 < share < .98:
        return {**out, "share": share, "verdict": "NOT_PASSED"}
    e = y[k]
    exp = _expected(e, mon, r["sd"][k], np.quantile(r["sd"][tr], [1 / 3, 2 / 3]))
    d, m = _diff_ci(e, sel, ~sel, mon, .05, boot), N.cluster_ci((e - exp)[sel], mon[sel], boot=boot)
    money = {q: {"selected": N.cluster_ci(r[q][k][sel], mon[sel], boot=boot), "rest": float(r[q][k][~sel].mean()),
                 "diff": _diff_ci(r[q][k], sel, ~sel, mon, .05, boot)} for q in ("rel_b_reb", "rel_b_held")}
    c = {"early_20": float(e[sel].mean()) >= .20, "better_than_rest": d["lo"] > 0, "adds_to_volatility": m["lo"] is not None and m["lo"] > 0,
         "above_market": all(x["selected"]["mean"] > 0 for x in money.values()), "usable_share": .15 <= share <= .60}
    ok = c["better_than_rest"] and c["adds_to_volatility"] and c["usable_share"]
    return {**out, "share": share, "early_selected": float(e[sel].mean()), "early_rest": float(e[~sel].mean()), "early_diff": d,
            "early_vs_same_month_and_volatility": m, "money": money, "checks": c,
            "verdict": "PASSED" if all(c.values()) else "PARTIAL" if ok else "NOT_PASSED"}


# ------------------------------------------------------------------ data
def _coin(sym):
    import experiment_p6_newdata as E
    b = E.own_bars(sym)
    rows, end = [], E.ms("2026-11-01")
    for g in P.split(b) if len(b["t"]) else []:
        if len(g["t"]) < P.SD_DAYS * P.BPD + P.BPD:
            continue
        s = P.prepare(g)
        lab, n, live = P.labels(s), len(g["t"]), g["t"][-1] >= end
        for e in P.entries(s)["signal"]:
            q = []
            for r in (P.exit_from(s, e), exit_b(s, e)):
                if r["x"] < 0:
                    r = {"x": -1, "net": float("nan") if live else r["last"]}
                q.append((r, P.grade(s, lab, e, r)))
            (a, d), (w, dw) = q
            rows.append((sym, int(g["t"][e]), float(s["sd"][e - 1]), d["known"], d["early"], d["ahead"], d["full"], dw["full"], a["net"], w["net"],
                         (a["x"] if a["x"] > 0 else n - 1) - e, (w["x"] if w["x"] > 0 else n - 1) - e))
    return sym, b["t"], b.get("o", np.zeros(0)), rows


COLS = ("coin", "t", "sd", "known", "early", "ahead", "full_a", "full_b", "net_a", "net_b", "h_a", "h_b")


def build(log=print) -> dict:
    """All P6 signals with both exits and both market measures (percent)."""
    import experiment_p6_newdata as E
    with Pool(6) as p:
        z = p.map(_coin, E.own_pairs(), 8)
    rows = sorted((r for q in z for r in q[3]), key=lambda r: (r[1], r[0]))
    r = {k: np.array([x[i] for x in rows]) for i, k in enumerate(COLS)}
    m = Market({q[0]: (q[1], q[2]) for q in z})
    i0 = m.bar(r["t"])
    for x in "ab":
        r["net_" + x] = r["net_" + x] * 100
        i1 = np.minimum(i0 + np.maximum(r["h_" + x], 0), len(m.level) - 1)
        r[f"rel_{x}_reb"] = r["net_" + x] - 100 * m.rebalanced(i0, i1)
        r[f"rel_{x}_held"] = r["net_" + x] - 100 * m.held(i0, i1)
    out = E.DATA / "p6_depth"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "signals_ab.npz", **r)
    log("signals", len(rows))
    return r


def signals() -> dict:
    import experiment_p6_newdata as E
    with np.load(E.DATA / "p6_depth" / "signals_ab.npz") as z:
        return {k: z[k] for k in z.files}


def power(log=print) -> dict:
    """Detectable effect of a random third per year, signals of 2023-2024 only (80% power, 95% interval)."""
    r = signals()
    k = r["known"] & (r["t"] >= ms(START)) & (r["t"] < ms(LOOK)) & np.isfinite(r["rel_b_reb"])
    t, mon, g = r["t"][k], P.months(r["t"][k]), np.random.default_rng(5)
    out = {}
    for name, v in (("early_pp", 100. * r["early"][k]), ("rel_b_reb_pp", r["rel_b_reb"][k])):
        u, i = np.unique(mon, return_inverse=True)
        sds = []
        for _ in range(400):                                       # months resampled to a 12-month year, a random third selected
            p = np.concatenate([np.flatnonzero(i == q) for q in g.integers(0, len(u), 12)])
            s = g.random(len(p)) < 1 / 3
            sds.append(v[p][s].mean() - v[p][~s].mean())
        out[name] = round(2.8 * float(np.std(sds)), 2)
    out["signals_per_year"] = round(len(t) / 23 * 12)
    log(json.dumps(out))
    return out


def fetch(i: int, n: int) -> None:
    import archive_bh as A
    import bookdepth as B
    import experiment_p6_newdata as E
    pm = json.loads((E.DATA / "p6" / "perps.json").read_text(encoding="utf-8"))
    r, jobs = signals(), {}
    for c, t in zip(r["coin"], r["t"]):
        if ms(START) <= t < ms(END) and c in pm:
            jobs.setdefault(pm[c], set()).update(days_needed(t))
    keys = B.shard(sorted(jobs), i, n)
    tot = B.fetch({p: [str(np.datetime64(d, "D")) for d in sorted(jobs[p])] for p in keys}, lambda u: A.http_get(u),
                  store=E.DATA / "p6_depth" / "book", workers=8, log=lambda s: print(s, flush=True))
    print("DONE", json.dumps(tot), flush=True)


def matrix(r: dict) -> np.ndarray:
    import bookdepth as B
    import experiment_p6_newdata as E
    pm = json.loads((E.DATA / "p6" / "perps.json").read_text(encoding="utf-8"))
    X = np.full((len(r["t"]), len(NAMES)), np.nan)
    w = (r["t"] >= ms(START)) & (r["t"] < ms(END))
    for c in np.unique(r["coin"][w]):
        b = B.load(pm[c], E.DATA / "p6_depth" / "book") if c in pm else None
        for i in np.flatnonzero(w & (r["coin"] == c)):
            X[i] = features(b, int(r["t"][i]))
    return X


def look(again: bool, log=print) -> dict:
    import experiment_p6_newdata as E
    import provenance as PV
    PV.require_clean()
    mark, out = E.DATA / "p6_depth" / "LOOK_OPENED.json", E.RES / "P6_DEPTH_LOOK.json"
    if mark.exists() and not again:
        sys.exit("the look was already taken")
    r = signals()
    X = matrix(r)
    if not again:
        mark.write_text(json.dumps({"opened": str(np.datetime64("now"))}), encoding="utf-8")
    res = json.loads(json.dumps({"spec": "p6-own-depth-1220-spec.md", "features": NAMES, **judge(X, r)}))
    if again:
        old = json.loads(out.read_text(encoding="utf-8"))
        old.pop("provenance")
        log("reproduced" if old == res else "DIFFERENT FROM THE FIRST RUN")
        return res
    out.write_text(json.dumps({**res, "provenance": PV.block()}, indent=1), encoding="utf-8")
    log(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------ measures table (spec section 3)
def filters(r: dict) -> dict:
    """N H Q V K as described in the text of the GPT report of 2026-12-20; tracked trades use the base exit."""
    t, coin, n = r["t"], r["coin"], len(r["t"])
    x = t + np.maximum(r["h_a"], 1) * BAR
    ids = {s: i for i, s in enumerate(np.unique(coin))}
    with Pool(6) as p:
        cl = dict(p.map(_closes, list(ids), 8))
    t0 = min(a[0] for a, _ in cl.values())
    T = int((max(a[-1] for a, _ in cl.values()) - t0) // BAR) + 1
    R = np.full((T, len(ids)), np.nan, np.float32)
    for s, (a, c) in cl.items():
        k = ((a - t0) // BAR).astype(int)
        g = np.diff(k) == 1
        R[k[1:][g], ids[s]] = np.diff(np.log(c))[g]
    ci, tb = np.array([ids[c] for c in coin]), ((t - t0) // BAR).astype(int)
    act = np.zeros(T + 2)
    np.add.at(act, tb, 1)
    np.add.at(act, np.minimum(((x - t0) // BAR).astype(int), T), -1)
    act = np.cumsum(act)
    N_, H_, Q_, K_ = (np.ones(n, bool) for _ in range(4))
    last, ex = {}, {}
    for i in range(n):
        c, b = ci[i], tb[i]
        N_[i], H_[i] = ex.get(c, -1) <= t[i], t[i] - last.get(c, -10 ** 15) >= DAY
        last[c], ex[c] = t[i], max(ex.get(c, 0), x[i])
        w = act[max(0, b - 180):b]
        Q_[i] = len(w) > 0 and act[b - 1] <= np.median(w)
        j = slice(max(0, i - 4000), i)
        o = np.unique(ci[j][x[j] > t[i]])
        o = o[o != c]
        if len(o):
            W = R[max(0, b - 84):b]
            y, Z = W[:, c], W[:, o]
            m = np.isfinite(Z) & np.isfinite(y)[:, None]
            k = np.maximum(m.sum(0), 1)
            z, v = np.where(m, Z, 0), np.where(m, y[:, None], 0)
            cov = (z * v).sum(0) / k - z.sum(0) * v.sum(0) / k ** 2
            va = ((z ** 2).sum(0) / k - (z.sum(0) / k) ** 2) * ((v ** 2).sum(0) / k - (v.sum(0) / k) ** 2)
            K_[i] = np.where((k >= 42) & (va > 0), cov / np.sqrt(np.maximum(va, 1e-30)), -1).max() <= .5
    return {"N": N_, "H": H_, "Q": Q_, "V": r["sd"] <= .04, "K": K_}


def _closes(s):
    import experiment_p6_newdata as E
    b = E.own_bars(s)
    return s, (b["t"], b["c"])


def measures(log=print) -> dict:
    import experiment_p6_newdata as E
    import n_common as N
    r = signals()
    F, yr = filters(r), r["t"].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    out = {}
    for c in ("", "HQV", "NVK", "QVK"):
        m0 = np.logical_and.reduce([np.ones(len(yr), bool)] + [F[k] for k in c])
        for w, m1 in (("before_2024", yr < 2024), ("2024_25", (yr == 2024) | (yr == 2025)), ("2026", yr == 2026)):
            m = m0 & m1 & np.isfinite(r["net_a"]) & np.isfinite(r["net_b"])
            mon, kn = P.months(r["t"][m]), m & r["known"]
            e = kn & r["early"]
            o = {"n": int(m.sum()), "early": round(100 * float(r["early"][kn].mean()), 1)}
            for x in "ab":
                o[x] = {"full": int(r["full_" + x][kn].sum()), "others": round(float(r["net_" + x][kn & ~e].mean()), 2),
                        "kept": round(float(r["net_" + x][e].mean() / (100 * np.expm1(r["ahead"][e]).mean()) * 100), 1)}
                for q in ("net_%s", "rel_%s_reb", "rel_%s_held"):
                    s = N.cluster_ci(r[q % x][m], mon)
                    o[x][q.replace("_%s", "")] = [None if s[k] is None else round(s[k], 2) for k in ("mean", "lo", "hi")]
            out[(c or "P6") + " " + w] = o
            log((c or "P6") + " " + w, json.dumps(o))
    (E.RES / "P6_MEASURES.json").write_text(json.dumps({"spec": "p6-own-depth-1220-spec.md", "table": out}, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["fetch"]:
        fetch(*(int(x) for x in a[1].split("/")))
    elif a[:1] == ["look"]:
        look("--recheck" in a)
    elif a[:1] in (["build"], ["power"], ["measures"]):
        {"build": build, "power": power, "measures": measures}[a[0]]()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
