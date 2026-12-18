"""P6 on data it has not seen (p6-new-data-1218-spec.md): stage 0 on the own archive, stage 3 on new information.

  (from trader/) ../pyembed/python.exe -u experiment_p6_newdata.py stage0
Data are read from the main checkout's trader/runtime (a worktree has none). Research only: no order, no key.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402

DATA = Path("D:/Projects/claude_crypto_bot/trader/runtime")
OUT = DATA / "p6"
RES = HERE.parent / "docs" / "audit" / "results"
STORES = ("history_bh", "history")
NOT_COINS = frozenset("PAXG XAUT XAUM WBTC WBETH BTCST BNSOL USDS USDSB U USDQ USDG USD0 AUDF".split())


def ordinary(sym: str, bases: set) -> bool:
    import archive_bh as A
    import trading_universe as TU
    b = sym[:-4]
    return A.keep_symbol(sym) and b not in NOT_COINS and not TU.is_leveraged(b, bases)


def own_pairs() -> list:
    names = {q.name[:-8] for d in STORES for q in (DATA / d).glob("*USDT_15m.npz")}
    bases = {s[:-4] for s in names}
    return sorted(s for s in names if ordinary(s, bases))


def own_bars(sym: str) -> dict:
    """4h bars of both 15m stores; q = close x base volume, an approximation of the quote turnover."""
    parts = []
    for d in STORES:
        f = DATA / d / f"{sym}_15m.npz"
        if f.exists():
            with np.load(f) as z:
                x = {k: z[k] for k in ("t", "o", "h", "l", "c", "v")}
            k = x["t"] > (parts[-1]["t"][-1] if parts and len(parts[-1]["t"]) else -1)
            if k.any():
                parts.append({a: v[k] for a, v in x.items()})
    if not parts:
        return {"t": np.zeros(0, np.int64)}
    x = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return P.to_4h(x["t"], x["o"], x["h"], x["l"], x["c"], x["c"] * x["v"])


def _last(sym):
    b = own_bars(sym)
    return int(b["t"][-1]) if len(b["t"]) else 0


def _one(a):
    sym, end = a
    b = own_bars(sym)
    return P.table(sym, b, end) if len(b["t"]) else []


def _pool(a):
    sym, end = a
    b = own_bars(sym)
    return P.pool_rows(sym, b, end) if len(b["t"]) else []


def save_rows(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.array([r[k] for r in rows]) for k in rows[0]})


def load_rows(path: Path) -> list:
    with np.load(path) as z:
        a = {k: z[k].tolist() for k in z.files}
    return [dict(zip(a, v)) for v in zip(*a.values())]


def stage0(log=print) -> dict:
    import provenance as PV
    PV.require_clean()
    t0 = time.time()
    syms = own_pairs()
    with Pool(6) as p:
        end = max(p.map(_last, syms, 8))
        rows = [r for x in p.map(_one, [(s, end) for s in syms], 8) for r in x]
        pool = P.make_pool([r for x in p.map(_pool, [(s, end) for s in syms], 8) for r in x])
    P.add_month_control(rows, pool)
    save_rows(OUT / "signals_own.npz", rows)
    np.savez_compressed(OUT / "pool_own.npz", **pool)
    year = np.array([int(str(np.datetime64(r["t"], "ms"))[:4]) for r in rows])
    r = {"spec": "p6-new-data-1218-spec.md", "stage": 0, "pairs": len(syms), "pairs_with_signals": len({x["coin"] for x in rows}),
         "end": str(np.datetime64(end, "ms")), "all": P.summary(rows), "from_2024": P.summary([x for x, y in zip(rows, year) if y >= 2024]),
         "month_control": P.summary(rows, control="m"),
         "month_control_from_2024": P.summary([x for x, y in zip(rows, year) if y >= 2024], control="m"),
         "by_year": {}, "why": {w: sum(x["why"] == w for x in rows) for w in ("trail", "zone", "cut", "open")}}
    for y in sorted(set(year)):
        z = [x for x, k in zip(rows, year) if k == y]
        if len(z) >= 30:
            s = P.summary(z)
            r["by_year"][int(y)] = {k: s[k] for k in ("n", "early", "c_early", "c_net", "median", "win")} | {"net": s["net"]["mean"]}
    r["gate"] = "PASS" if (r["all"]["early_diff"]["lo"] or 0) > 0 else "STOP"
    r["seconds"] = round(time.time() - t0)
    r["provenance"] = PV.block()
    (RES / "P6_STAGE0.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in r.items() if k != "provenance"}, indent=1))
    return r


if __name__ == "__main__":
    {"stage0": stage0}[sys.argv[1]]()
