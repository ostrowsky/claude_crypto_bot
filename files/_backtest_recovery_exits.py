"""Runner for recovery-exits-1217-spec.md.  train | test (test needs the train pick and opens once)."""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import multiday_trend as M
import recovery_exits as R

DATA = Path("D:/Projects/claude_crypto_bot/trader/runtime")
REPO = HERE.parent
RES = REPO / "docs" / "audit" / "results"
LEV = re.compile(r"(UP|DOWN|BULL|BEAR)USDT$")
KEEP = {"JUPUSDT", "SYRUPUSDT"}
NOT_COINS = set("USDC BUSD TUSD USDP PAX FDUSD DAI UST USTC USDS USDSB SUSD EUR GBP AUD AEUR EURI USD1 XUSD BFUSD USDE RLUSD U "
                "PAXG XAUT WBTC WBETH BTCST".split())
CTRL_PER_MONTH = 1500


def ms(d):
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)


def load():
    design = set(json.loads((RES / "RECOVERY_DESIGN_PAIRS.json").read_text()))
    names = sorted({q.name[:-8] for d in ("history_bh", "history") for q in (DATA / d).glob("*USDT_15m.npz")})
    names = [s for s in names if s not in design and not (LEV.search(s) and s not in KEEP) and s[:-4] not in NOT_COINS]
    clock = np.arange(ms("2017-08-17"), ms("2026-11-04T12:00"), R.BAR_MS)
    P = {k: np.full((len(clock), len(names)), np.nan) for k in ("o", "c", "h", "l", "sd", "atr")}
    for s, n in enumerate(names):
        t, v = np.zeros(0, np.int64), [np.zeros(0)] * 4
        for d in ("history_bh", "history"):
            q = DATA / d / (n + "_15m.npz")
            if q.exists():
                with np.load(q) as z:
                    m = z["t"] > (t[-1] if len(t) else -1)
                    t, v = np.r_[t, z["t"][m]], [np.r_[x, z[k][m]] for x, k in zip(v, "ohlc")]
        if not len(t):
            continue
        g = t // R.BAR_MS
        a = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        b = np.r_[a[1:], len(t)]
        o, h, l, c = v[0][a], np.maximum.reduceat(v[1], a), np.minimum.reduceat(v[2], a), v[3][b - 1]
        i = (g[a] * R.BAR_MS - clock[0]) // R.BAR_MS
        ok = (b - a >= M.MIN_QUARTERS) & (i >= 0) & (i < len(clock))
        o, h, l, c, i = o[ok], h[ok], l[ok], c[ok], i[ok].astype(int)
        for seg in np.split(np.arange(len(i)), np.flatnonzero(np.diff(i) != 1) + 1):
            if len(seg):
                r = i[seg]
                P["o"][r, s], P["h"][r, s], P["l"][r, s], P["c"][r, s] = o[seg], h[seg], l[seg], c[seg]
                P["sd"][r, s], P["atr"][r, s] = R.indicators(clock[r], c[seg], h[seg], l[seg])
    return dict(P, t=clock, names=names)


def trends(P):
    """Label id per (coin, bar) inside the first third of a finished rise, per continuous run of sigma; 'known' bars."""
    look, legs, known = {}, [], np.zeros(P["c"].shape, bool)
    for s in range(P["c"].shape[1]):
        ok = np.r_[False, np.isfinite(P["sd"][:, s]), False]
        e = np.flatnonzero(ok[1:] != ok[:-1])
        for a, b in zip(e[::2], e[1::2]):
            L = M.label_trends(P["c"][a:b, s], P["sd"][a:b, s])
            end = a
            for x in L:
                for i in range(a + x["t0"] + 1, a + x["third"] + 1):
                    look[s, i] = len(legs)
                legs.append((a + x["t0"], a + x["t1"]))
                end = a + x["t1"]
            known[a:end + 1, s] = True
    return look, legs, known


def shares(P, lab, bars, coins, xb, net):
    look, legs, known = lab
    e = f = n = 0
    for b, s, x, r in zip(bars, coins, xb, net):
        if x < 0 or not known[b, s]:
            continue
        n += 1
        k = look.get((s, b))
        if k is None:
            continue
        lo, hi = P["c"][legs[k][0], s], P["c"][legs[k][1], s]
        if lo <= P["o"][b, s] <= lo * (hi / lo) ** (1 / 3):
            e += 1
            f += abs(x - legs[k][1] - 1) <= 6 and P["o"][x, s] >= lo + .8 * (hi - lo) and r > 0
    return e / max(n, 1), f / max(n, 1), f


def ci(x, month, block=1, draws=5000):
    g = np.random.default_rng(17)
    key = month // block
    u = np.unique(key)
    S, N = np.array([x[key == k].sum() for k in u]), np.array([(key == k).sum() for k in u])
    w = g.integers(0, len(u), (draws, len(u)))
    return [round(100 * float(q), 3) for q in np.percentile(S[w].sum(1) / N[w].sum(1), [2.5, 97.5])]


def evaluate(P, lo, hi, rules):
    d = P["t"].astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    nxt = np.zeros(P["c"].shape, bool)
    nxt[:-1] = np.isfinite(P["o"][1:]) & np.isfinite(P["c"][1:])
    win = ((P["t"] >= lo) & (P["t"] < hi))[:, None]
    flags = R.signals(P) & nxt & win
    sig = np.array(R.thin(flags))
    months = np.unique(d[sig[:, 0]])
    mask = win & nxt & (P["sd"] <= R.SD_MAX) & R.up_bar(P) & np.isfinite(P["atr"]) & ~flags
    g, ctl = np.random.default_rng(0), []
    for m in months:
        r = np.flatnonzero(d == m)
        v = np.argwhere(mask[r[0]:r[-1] + 1]) + [r[0], 0]
        ctl.append(v[g.choice(len(v), min(CTRL_PER_MONTH, len(v)), replace=False)])
    ctl = np.vstack(ctl)
    lab = trends(P)
    a, b = (R.run_exits(P, z[:, 0] + 1, z[:, 1]) for z in (sig, ctl))
    ms_, mc, out = d[sig[:, 0]], d[ctl[:, 0]], {}
    for k in rules:
        (xs, ns), (xc, nc) = a[k], b[k]
        ex = R.excess(ns, ms_, nc, mc)
        held = np.where(xs > 0, xs - sig[:, 0] - 1, np.nan)
        es, fs, nf = shares(P, lab, sig[:, 0] + 1, sig[:, 1], xs, ns)
        ec, fc, _ = shares(P, lab, ctl[:, 0] + 1, ctl[:, 1], xc, nc)
        out[k] = dict(net=round(100 * ns.mean(), 3), net_ci=ci(ns, ms_), ctrl=round(100 * (ns - ex).mean(), 3),
                      excess=round(100 * ex.mean(), 3), excess_ci=ci(ex, ms_), excess_ci3=ci(ex, ms_, 3),
                      median=round(100 * float(np.median(ns)), 2), win=round(float((ns > 0).mean()), 3),
                      days=round(float(np.nanmean(held)) / 6, 1), early=round(es, 4), full=round(fs, 4), n_full=int(nf),
                      ctrl_early=round(ec, 4), ctrl_full=round(fc, 4))
    return dict(n=len(sig), months=len(months), n_ctrl=len(ctl), pairs=len(set(sig[:, 1])), rules=out)


def main(mode):
    t0 = time.time()
    f = RES / "RECOVERY_EXITS_TRAIN.json"
    g = RES / "RECOVERY_EXITS_TEST.json"
    if mode == "test":
        pick = json.loads(f.read_text())["pick"]
        if not pick:
            sys.exit("no admitted candidate: the test stays closed")
        if g.exists():
            sys.exit("the test was already opened")
    P = load()
    print("pairs", len(P["names"]), "with sigma", int(np.isfinite(P["sd"]).any(0).sum()), round(time.time() - t0), flush=True)
    if mode == "train":
        r = evaluate(P, 0, ms("2023-11-01"), R.RULES)
        r["pick"] = R.pick(r["rules"])
    else:
        r = evaluate(P, ms("2024-01-01"), int(P["t"][-1]) - 60 * 86_400_000, ("PATIENT", pick))
        x = r["rules"][pick]
        r.update(pick=pick, verdict=R.verdict(x["excess_ci"][0], x["net_ci"][0]))
    (f if mode == "train" else g).write_text(json.dumps(r, indent=1), encoding="utf-8")
    for k, v in r["rules"].items():
        print(k, v)
    print({k: v for k, v in r.items() if k != "rules"}, round(time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1])
