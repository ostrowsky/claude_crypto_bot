"""GPT's model B: the second model forecasts a full cycle, P6 and A pass unfiltered (alert-cascade-1226-spec.md section 6). Research only.

  (from trader/) ../pyembed/python.exe -X utf8 alert_cascade_full.py      needs the tables of `alert_cascade.py build 0..5`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import alert_cascade as C         # noqa: E402
import p6_core as P               # noqa: E402

SHARE = .35


def month_share(month, k, free) -> np.ndarray:
    """Chance to survive a random thinning that keeps as many alerts of every month as k does; free alerts always survive."""
    month, k, free = np.asarray(month), np.asarray(k, bool), np.asarray(free, bool)
    p = np.ones(len(k))
    for u in np.unique(month[~free]):
        m = (month == u) & ~free
        p[m] = k[m].mean()
    return p


def stream_keep(t, p, free, share: float) -> np.ndarray:
    """The threshold is taken inside the filtered stream only."""
    out = np.asarray(free, bool).copy()
    i = np.flatnonzero(~out)
    out[i] = C.keep(np.asarray(t)[i], np.asarray(p)[i], share=share)
    return out


def world(w: int) -> dict:
    with np.load(C.folder() / f"world{w}.npz") as z:
        D = {k: z[k] for k in z.files}
    F = {**D, "early": D["full"]}                                  # scores() learns the field "early"
    I, S, K, B = [], [], [], []
    for y in C.YEARS:
        i, p = C.scores(F, y)
        free, now = D["src"][i] & 3 > 0, D["t"][i] >= C.ms(f"{y}-01-01")
        for a, v in ((I, i), (S, p), (K, stream_keep(D["t"][i], p, free, SHARE)), (B, C.keep(D["t"][i], p, per_day=C.PER_DAY))):
            a.append(v[now])
    i, p, k, best = (np.concatenate(v) for v in (I, S, K, B))
    days = (C.ms(f"{C.YEARS[-1] + 1}-01-01") - C.ms(f"{C.YEARS[0]}-01-01")) / C.DAY
    free, kn, tr, f, e = D["src"][i] & 3 > 0, D["known"][i], D["trend"][i], D["full"][i], D["early"][i]
    q = month_share(P.months(D["t"][i]), k, free)
    a, c = C.caught(tr, e), C.caught(tr, f)
    m = C.subset(D, i, k, days)
    m.update(cycles_random=100 * C.thinned(tr, f, q) / c, starts_random=100 * C.thinned(tr, e, q) / a,
             alerts_removed=100 * (1 - k.mean()), cycles_bypass_only=100 * C.caught(tr, f & free) / c)
    return {"auc_full": C.auc(f[kn], p[kn]), "auc_full_filtered_stream": C.auc(f[kn & ~free], p[kn & ~free]), "B": m,
            "best_1.5_a_day": C.subset(D, i, best, days)}


def answers(R: list) -> dict:
    gain = [r["B"]["cycles_kept"] - r["B"]["cycles_random"] for r in R]
    b, money = R[0]["best_1.5_a_day"], [r["best_1.5_a_day"]["money"] for r in R]
    return {"Q4_gain": gain, "Q4": C.beats(gain[0], gain[1:]), "Q5_money": money,
            "Q5": b["net"] > 0 and b["p_money"] >= C.LEVEL and C.beats(money[0], money[1:])}


def main() -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    PV.require_clean()
    R = [world(w) for w in range(C.WORLDS)]
    out = {"spec": "alert-cascade-1226-spec.md", "answers": answers(R), "real": R[0], "shuffled": R[1:], "provenance": PV.block()}
    (E.RES / "ALERT_CASCADE_FULL.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["answers"]))
    for q in ("auc_full", "auc_full_filtered_stream"):
        print(q, [round(r[q], 3) for r in R])
    for g in ("B", "best_1.5_a_day"):
        for x in R[0][g]:
            print(g, x, [np.round(r[g][x], 2).tolist() for r in R])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
