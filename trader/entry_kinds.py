"""Each kind of entry of the bot against ordinary coins of the same bar (entry-kinds-1227-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 entry_kinds.py run
Reads the bot's journal, its label store and the 15m archive; writes docs/audit/results/ENTRY_KINDS.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

SPLIT, LEAST, MIXES, BOOT, LEVEL = "2026-08-01", 50, 1000, 20_000, .80


def ms(d: str) -> int:
    return int(np.datetime64(d, "ms").astype(np.int64))


def half(t) -> np.ndarray:
    """Number of the half-month."""
    d = np.asarray(t, np.int64).astype("datetime64[ms]").astype("datetime64[D]")
    m = d.astype("datetime64[M]")
    return 2 * m.astype(int) + ((d - m.astype("datetime64[D]")).astype(int) >= 15)


def draws(v, block) -> np.ndarray:
    _, i = np.unique(block, return_inverse=True)
    n = int(i.max()) + 1
    s, c = np.bincount(i, v, n), np.bincount(i, minlength=n)
    z = np.random.default_rng(1231).integers(0, n, (BOOT, n))
    return s[z].sum(1) / c[z].sum(1)


def common(s: dict) -> list:
    old = s["t"] < ms(SPLIT)
    return [str(k) for k in np.unique(s["kind"]) if min((s["kind"][old] == k).sum(), (s["kind"][~old] == k).sum()) >= LEAST]


def choose(kind, money, period, names: list) -> list:
    return [k for k in names if money[period & (kind == k)].mean() > 0]


def mixed(kind, month, rng) -> np.ndarray:
    out = kind.copy()
    for m in np.unique(month):
        i = np.flatnonzero(month == m)
        out[i] = kind[rng.permutation(i)]
    return out


def judge(s: dict, mixes: int = MIXES, flip: bool = False) -> dict:
    """Choice in spring, verdict in autumn (flip: the other way round)."""
    kind, money, names = s["kind"], s["money"], common(s)
    old = (s["t"] < ms(SPLIT)) != flip
    pick = choose(kind, money, old, names)
    if not pick:
        return {"chosen": [], "verdict": "NOT_PASSED"}
    k = ~old & np.isin(kind, pick)
    d, month, G = draws(money[k], half(s["t"][k])), P.months(s["t"]), []
    for q in range(mixes):
        x = mixed(kind, month, np.random.default_rng((1231, q)))
        c = choose(x, money, old, names)
        if c:
            G.append(float(money[~old & np.isin(x, c)].mean()))
    r = {"chosen": pick, "signals": int(k.sum()), "money": float(money[k].mean()), "money_80": [float(v) for v in np.percentile(d, [10, 90])], "p_money": float((d > 0).mean()),
         "others": float(money[~old & ~np.isin(kind, pick)].mean()) if (~old & ~np.isin(kind, pick)).any() else None,
         "above_mixed": float(np.mean(money[k].mean() > np.array(G))) if G else 1., "mixed_10_50_90": [float(v) for v in np.percentile(G, [10, 50, 90])] if G else None, "net": float(s["net"][k].mean())}
    ok = r["p_money"] >= LEVEL and r["above_mixed"] >= LEVEL
    r["verdict"] = "NOT_PASSED" if not ok else "SHADOW_WORTH" if r["net"] > 0 else "PART"
    return r


def study() -> dict:
    import extended_filter as X
    S, rises = X.Q.signals()
    S = [x for x in S if np.isfinite(x["money"])]
    s = {"t": np.array([x["t"] for x in S], np.int64), "kind": np.array([x["kind"] for x in S]), **{k: np.array([x[k] for x in S], float) for k in ("money", "net", "early")}}
    names, old = common(s), s["t"] < ms(SPLIT)
    L = X.leaders(X.store(X.PX.FROM, X.PX.LAST), set(X.PX.Y.coins()))
    lead = np.array([(str(np.datetime64(int(x["t"]), "ms"))[:10], x["coin"]) in L for x in S])
    table = {}
    for n in [*names, "all"]:
        for part, w in (("spring", old), ("autumn", ~old)):
            k = w & ((s["kind"] == n) | (n == "all"))
            d, e = draws(s["money"][k], half(s["t"][k])), draws(s["net"][k], half(s["t"][k]))
            table.setdefault(n, {})[part] = {"signals": int(k.sum()), "money": round(float(s["money"][k].mean()), 2), "money_80": [round(float(v), 2) for v in np.percentile(d, [10, 90])], "p": round(float((d > 0).mean()), 2),
                                             "net": round(float(s["net"][k].mean()), 2), "net_80": [round(float(v), 2) for v in np.percentile(e, [10, 90])], "early": round(100 * float(np.nanmean(s["early"][k])), 1), "leader": round(100 * float(lead[k].mean()), 1)}
    rk = lambda p: np.argsort(np.argsort([table[n][p]["money"] for n in names]))      # noqa: E731
    r = {"signals": len(S), "kinds": names, "left_out": {str(k): int((s["kind"] == k).sum()) for k in np.unique(s["kind"]) if k not in names}, "table": table,
         "order_repeats": float(np.corrcoef(rk("spring"), rk("autumn"))[0, 1]), "forward": judge(s), "backward": judge(s, flip=True)}
    if r["forward"]["chosen"]:
        A = [x for x, w in zip(S, ~old) if w]
        gone = ~np.isin([x["kind"] for x in A], r["forward"]["chosen"])
        if gone.any():
            m = X.measure(A, rises, gone, np.ones(len(A), int), first=SPLIT)
            r["autumn_reach"] = {k: m[k] for k in ("trends_early", "leaders_any", "leaders_early", "early_trend_pct")}
    return r


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    PV.require_clean()
    r = study()
    (E.RES / "ENTRY_KINDS.json").write_text(json.dumps({"spec": "entry-kinds-1227-spec.md", "result": r, "provenance": PV.block()}, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
