"""What followed when a coin rose for days against the market (multiday-notice-1230-spec.md). Description for a message, no order.

  (from trader/) ../pyembed/python.exe -X utf8 multiday_notice.py run     2020-23, writes docs/audit/results/MULTIDAY_NOTICE.json
The rule is the same text as in files/multiday_notice.py (the two applications do not import each other).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

WEEK, DAY, RISE, FLAT, JUMP, BACK, PAUSE, LEAST = 42, 6, .30, .05, .60, .10, 84, 30
AFTER, YEARS = 84, (2020, 2021, 2022, 2023)


def candidates(c, ok) -> np.ndarray:
    """Bars x coins: conditions 1-4 at the close of the bar; the pause is not applied."""
    with np.errstate(invalid="ignore", divide="ignore"):
        g, n = np.log(np.asarray(c, float)), len(c)
        out = np.zeros(g.shape, bool)
        if n <= WEEK:
            return out
        r, d = g[WEEK:] - g[:-WEEK], np.full(g.shape, np.nan)
        d[DAY:] = g[DAY:] - g[:-DAY]
        best = np.stack([d[WEEK - k:n - k] for k in range(WEEK - DAY + 1)]).max(0)
        top = np.stack([g[WEEK - k:n - k] for k in range(WEEK + 1)]).max(0)
        k = np.asarray(ok)[WEEK:] & np.isfinite(r)
        flat = np.array([v.sum() >= LEAST and np.median(x[v]) <= np.log1p(FLAT) for x, v in zip(r, k)], bool)
        out[WEEK:] = k & flat[:, None] & (r >= np.log1p(RISE)) & (best <= JUMP * r) & (g[WEEK:] >= top + np.log1p(-BACK))
    return out


def rule(c, ok) -> np.ndarray:
    m, free = candidates(c, ok), np.zeros(np.shape(c)[1], int)
    for j in np.flatnonzero(m.any(1)):
        m[j] &= j >= free
        free[m[j]] = j + PAUSE
    return m


def first_level(v, up: float = .20, down: float = .10) -> int:
    """1 = +20% came before -10%, -1 = the other way, 0 = neither."""
    v = np.asarray(v, float)
    a, b = np.flatnonzero(v >= v[0] * (1 + up)), np.flatnonzero(v <= v[0] * (1 - down))
    if not len(a) and not len(b):
        return 0
    return 1 if len(a) and (not len(b) or a[0] < b[0]) else -1


def main(argv=None) -> int:
    if (sys.argv[1:] if argv is None else argv) != ["run"]:
        print(__doc__)
        return 0
    import championship as C
    import provenance as PV
    PV.require_clean()
    E, T = C.E, C.T
    D = E.load()
    j, c = np.nonzero(rule(D["c"], D["ok"]) & np.isin(D["year"], YEARS)[:, None])
    k = j + 1 + AFTER < E.N
    j, c = j[k], c[k]
    own = 100 * (D["px"][j + 1 + AFTER, c] / D["px"][j + 1, c] - 1)
    rest = np.array([100 * float((D["px"][a + 1 + AFTER, w] / D["px"][a + 1, w]).mean() - 1) for a in j for w in [np.flatnonzero(D["ok"][a])]])
    lev = np.array([first_level(D["px"][a + 1:a + 2 + AFTER, b]) for a, b in zip(j, c)])
    d, y = own - rest, D["year"][j]
    m = D["month"][j] - (YEARS[0] - 1970) * 12
    z = C.draws(np.bincount(m, d, 48)[None], np.bincount(m, minlength=48)[None].astype(float))[:, 0]
    part = lambda q: {"n": int(q.sum()), "up": 100 * float((own[q] > 0).mean()), "median": float(np.median(own[q])), "mean": float(own[q].mean()), "others": float(rest[q].mean()),       # noqa: E731
                      "plus20_first": 100 * float((lev[q] == 1).mean()), "minus10_first": 100 * float((lev[q] == -1).mean())}
    out = {"spec": "multiday-notice-1230-spec.md", "days_after": 14, **part(np.ones(len(j), bool)), "difference": float(d.mean()), "difference_80": np.percentile(z, [10, 90]).tolist(), "coins": len(np.unique(c)),
           "years": {int(v): part(y == v) for v in YEARS}, "provenance": PV.block()}
    (T.RES / "MULTIDAY_NOTICE.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({q: v for q, v in out.items() if q != "provenance"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
