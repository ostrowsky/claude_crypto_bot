"""Does an entry rule beat a random bar in the same position, and shuffled bars? (p6-matched-control-1221-spec.md). Research only.

  shuffle      4h bars permuted inside blocks: same bars, nothing to predict
  rows         signals of P6 and control bars of one coin, with position at the entry, exit B and the hindsight grade
  neighbours   for each signal the K nearest control bars of the same month and other coins (turnover, position, age, volatility)
  (from trader/) ../pyembed/python.exe -u p6_null.py before | look [--recheck]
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

EVERY, AFTER, K, BLOCK, SHUFFLES = 11, 6, 20, 360, 5
FIELDS = ("coin", "src", "t", "sd", "pos", "age", "turn", "known", "early", "full", "net", "h")
MATCH = ("turn", "pos", "age", "sd")
WINDOWS = {"before": ("2018-01-01", "2023-11-01", "2024-01-01"), "look": ("2024-01-01", "2026-01-01", "2027-01-01")}


def shuffle(b: dict, rng, block: int = BLOCK) -> dict:
    prev, n = np.r_[b["o"][0], b["c"][:-1]], len(b["c"])
    ix = np.arange(n)
    for a in range(0, n, block):
        rng.shuffle(ix[a:a + block])
    c = b["o"][0] * np.cumprod((b["c"] / prev)[ix])
    p = np.r_[b["o"][0], c[:-1]]
    return {"t": b["t"], "q": b["q"][ix], "c": c, **{k: p * (b[k] / prev)[ix] for k in "ohl"}}


def rows(coin: str, g: dict, lo: int, hi: int, live: bool, exits: bool = True) -> dict:
    """Entries with lo <= t < hi. Control bars: every EVERY-th bar, except the signal bar and the AFTER bars behind a signal."""
    import p6_depth as D
    out, n = [], len(g["t"])
    if n >= P.SD_DAYS * P.BPD + P.BPD:
        s = P.prepare(g)
        lab, sig = P.labels(s), [int(e) for e in P.entries(s)["signal"] if e < n]
        busy = np.zeros(n + AFTER + 1, bool)
        for e in sig:
            busy[e:e + AFTER + 1] = True
        z = np.arange(1, n)
        z = z[((g["t"][z] // P.BAR_MS + P._seed("null", coin) % EVERY) % EVERY == 0) & ~busy[z]]
        for src, E in ((True, sig), (False, z.tolist())):
            for e in E:
                a = int(s["low"][e - 1])
                if not lo <= g["t"][e] < hi or a < 0 or s["sd"][e - 1] != s["sd"][e - 1]:
                    continue
                sd, x, net = float(s["sd"][e - 1]), -1, float("nan")
                if exits:
                    r = D.exit_b(s, e)
                    x, net = r["x"], r["net"] if r["x"] > 0 else float("nan") if live else r["last"]
                d = P.grade(s, lab, e, {"x": x, "net": net})
                k = d["known"]
                out.append((coin, src, int(g["t"][e]), sd, math.log(float(s["o"][e]) / float(s["c"][a])) / sd, float(e - a),
                            float(s["q"][max(0, e - 180):e].mean()) * 6, k, 100. * d["early"] if k else float("nan"),
                            100. * d["full"] if k else float("nan"), 100 * net, (x if x > 0 else n - 1) - e))
    return {f: np.array([r[i] for r in out], dtype=bool if f in ("src", "known") else None) for i, f in enumerate(FIELDS)}


def join(parts: list) -> dict:
    parts = [p for p in parts if len(p["t"])]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _space(r: dict) -> np.ndarray:
    m, turn = P.months(r["t"]), np.zeros(len(r["t"]))
    for u in np.unique(m):
        k = m == u
        ref = np.sort(r["turn"][k & ~r["src"]])
        turn[k] = np.searchsorted(ref, r["turn"][k]) / max(len(ref), 1)
    x = np.c_[turn, r["pos"], np.log1p(r["age"]), np.log(r["sd"])]
    if "extra" in r:                                               # one more matching variable (book-shift-1222-spec.md)
        x = np.c_[x, r["extra"]]
    return x / (x[r["src"]].std(0) + 1e-12)


def neighbours(r: dict, k: int = K):
    """(signal indices, their K control indices); a signal with fewer than K candidates is left out."""
    x, m, src, I, N = _space(r), P.months(r["t"]), r["src"], [], []
    _, coin = np.unique(r["coin"], return_inverse=True)
    for u in np.unique(m[src]):
        i, c = np.flatnonzero(src & (m == u)), np.flatnonzero(~src & (m == u))
        if len(c) < k:
            continue
        d = ((x[i][:, None, :] - x[c][None, :, :]) ** 2).sum(2)
        d[coin[i][:, None] == coin[c][None, :]] = np.inf
        q = np.argpartition(d, k - 1, axis=1)[:, :k]
        ok = np.isfinite(np.take_along_axis(d, q, 1)).all(1)
        I.append(i[ok])
        N.append(c[q[ok]])
    return (np.concatenate(I), np.concatenate(N)) if I else (np.zeros(0, int), np.zeros((0, k), int))


def balance(r: dict, i, nb) -> dict:
    """Mean difference signal minus neighbours, in standard deviations of the signals."""
    x = _space(r)
    return dict(zip(MATCH, (x[i] - x[nb].mean(1)).mean(0).round(3).tolist()))


def compare(r: dict, v: str, i, nb, boot: int = 20_000, cluster=None, block: int = 1) -> dict:
    import n_common as N
    c = r[v][nb]
    ok = np.isfinite(r[v][i]) & (np.isfinite(c).sum(1) >= K // 2)
    i, c = i[ok], c[ok]
    o = N.cluster_ci(r[v][i] - np.nanmean(c, 1), (P.months(r["t"]) if cluster is None else cluster)[i], boot=boot, block=block)
    return {"signals": float(r[v][i].mean()), "control": float(np.nanmean(c, 1).mean()), **{k: o[k] for k in ("mean", "lo", "hi", "n", "n_clusters")}}


# ------------------------------------------------------------------ study
def _coin(a):
    import experiment_p6_newdata as E
    sym, w = a
    lo, hi, end = (E.ms(d) for d in WINDOWS[w])
    b = E.own_bars(sym)
    if not len(b["t"]):
        return b["t"], np.zeros(0), [], []
    k = b["t"] < end
    b = {x: y[k] for x, y in b.items()}
    seg = [g for g in P.split(b) if g["t"][-1] >= lo and len(g["t"]) >= P.SD_DAYS * P.BPD + P.BPD]
    real = [rows(sym, g, lo, hi, live=False) for g in seg]
    rng, shuf = np.random.default_rng(P._seed("shuffle", sym)), []
    for g in seg:
        g = {x: y[max(0, int(np.searchsorted(g["t"], lo)) - 2 * BLOCK):] for x, y in g.items()}
        for _ in range(SHUFFLES):
            z = rows(sym, shuffle(g, rng), lo, hi, live=False, exits=False)
            shuf.append((int((z["src"] & z["known"]).sum()) if len(z["t"]) else 0, float(np.nansum(z["early"][z["src"]])) if len(z["t"]) else 0.))
    return b["t"], b["o"], real, shuf


def study(w: str) -> dict:
    import experiment_p6_newdata as E
    import p6_depth as D
    with Pool(8) as p:
        z = p.map(_coin, [(s, w) for s in E.own_pairs()], 4)
    r = join([x for q in z for x in q[2]])
    m = D.Market({i: (q[0], q[1]) for i, q in enumerate(z) if len(q[0])})
    i0 = m.bar(r["t"])
    i1 = np.minimum(i0 + r["h"].astype(int), len(m.level) - 1)
    r["held"], r["reb"] = r["net"] - 100 * m.held(i0, i1), r["net"] - 100 * m.rebalanced(i0, i1)
    i, nb = neighbours(r)
    n, e = (sum(x[j] for q in z for x in q[3]) for j in (0, 1))
    s = r["src"] & r["known"]
    out = {"window": WINDOWS[w][:2], "signals": int(r["src"].sum()), "controls": int((~r["src"]).sum()), "matched": round(len(i) / int(r["src"].sum()), 3),
           "balance_sd": balance(r, i, nb), "money_held": compare(r, "held", i, nb), "money_rebalanced": compare(r, "reb", i, nb),
           "net": compare(r, "net", i, nb), "early": compare(r, "early", i, nb), "full": compare(r, "full", i, nb),
           "early_real": float(r["early"][s].mean()), "early_random_bar": float(np.nanmean(r["early"][~r["src"]])),
           "early_shuffled": e / n, "n_shuffled": n}
    y = r["t"].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    out["money_held_by_year"] = {int(u): compare(r, "held", i[y[i] == u], nb[y[i] == u], boot=2000)["mean"] for u in np.unique(y[i])}
    c = out["money_held"]
    out["verdict"] = "KEEP" if c["lo"] is not None and c["lo"] > 0 else "DROP_AS_BASE"
    return out


def differences(r: dict, saved: dict) -> list:
    """Result fields that differ from the saved file; its spec name and provenance are not results."""
    old = {k: v for k, v in saved.items() if k not in ("spec", "provenance")}
    return sorted(k for k in r.keys() | old.keys() if k not in r or k not in old or r[k] != old[k])


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a[:1] not in (["before"], ["look"]):
        print(__doc__)
        return 0
    if a[0] == "look":
        PV.require_clean()
    r, f = json.loads(json.dumps(study(a[0]))), E.RES / f"P6_NULL_{a[0].upper()}.json"
    if "--recheck" in a:
        bad = differences(r, json.loads(f.read_text(encoding="utf-8")))
        print(f"DIFFERENT FROM THE FIRST RUN: {bad}" if bad else f"reproduced, {len(r)} fields")
        return 0
    if a[0] == "look" and f.exists():
        sys.exit("the look was already taken")
    f.write_text(json.dumps({"spec": "p6-matched-control-1221-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
