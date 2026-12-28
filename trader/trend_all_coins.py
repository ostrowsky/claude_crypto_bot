"""START on the outside coins by turnover group (all-spot-coins-1228-spec.md section 2). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 trend_all_coins.py        writes docs/audit/results/TREND_ALL_COINS.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import trend_picker as T          # noqa: E402
import trend_wide as W            # noqa: E402

P = T.P
GROUPS = {"1M and more": (1e6, np.inf), "0.1-1M": (1e5, 1e6), "below 0.1M": (-1., 1e5)}
EXTRA = 0.30                    # pp on top of the 0.30% already inside the net


def admitted(r: dict) -> bool:
    return r["p"] >= T.LEVEL and sum(v[2] > 0 for v in r["years"].values()) >= 4 and r["net"] - EXTRA >= 0


def run() -> dict:
    D, O, own = W.load(0)
    n, k = len(D["net"]), np.isfinite(own["early"])
    picks = {g: [] for g in GROUPS}
    Z = {}
    for g, (lo, hi) in GROUPS.items():
        m = (O["turn"] >= lo) & (O["turn"] < hi)
        z = {q: np.full((n, len(O["names"])), np.nan, np.float32) for q in ("net", "early")}
        z["stop"] = np.full((n, len(O["names"])), -1, np.int32)
        for q in z:
            z[q][O["bar"][m], O["coin"][m]] = O[q][m]
        Z[g] = (m, z)
    for y in W.YEARS:
        a, b = (min(int((T.ms(q) - T.ms(T.START)) // P.BAR_MS), n) for q in (f"{y}-01-01", f"{y + 1}-01-01"))
        a -= T.FLOOR_DAYS * P.BPD
        tr = W.train_rows(own["bar"], y) & k
        model = W.fit("START", own["X"][tr], own["early"][tr])
        g = np.isfinite(D["net"][a:b])
        S = np.full(g.shape, np.nan)
        S[g] = W.predict("START", model, D["X"][a:b][g])
        floor = T.floors(S)
        for name, (m, z) in Z.items():
            r = np.flatnonzero(m & (O["bar"] >= a) & (O["bar"] < b))
            S = np.full((b - a, len(O["names"])), np.nan)
            S[O["bar"][r] - a, O["coin"][r]] = W.predict("START", model, O["X"][r])
            picks[name] += W.pick(S, floor, z["stop"][a:b], a)
        print(y, {q: len(v) for q, v in picks.items()}, flush=True)
    out = {}
    for name, (_, z) in Z.items():
        r = W.summary(z, picks[name])
        out[name] = {**r, "admitted": admitted(r)}
    return out


if __name__ == "__main__":
    import provenance as PV
    PV.require_clean()
    W.save("TREND_ALL_COINS", run())
    sys.exit(0)
