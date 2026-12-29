"""Round 2 of the ideas of a separate author: buy at the notice of a network upgrade, sell when deposits stop (idea-review-1229-spec.md section 9). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 idea_round2.py
Reads trader/runtime/notices/bodies.json, writes docs/audit/results/IDEA_ROUND_2.json. Nothing after 2023 is read.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import championship as C          # noqa: E402

E, T, P, BPD, YEARS, LEVEL = C.E, C.T, C.P, C.BPD, C.YEARS, C.LEVEL
HOUR = 3_600_000
COUNTED, SHIFTS, NEAR, LEAD = (2021, 2022, 2023), (-28, -14, 14, 28, 42), 20, 24 * HOUR
OUT = re.compile(r"distribut|migration|swap|redenominat", re.I)
EDITED = re.compile(r"announcement (?:was|has been|is) (?:last )?updated|updated on", re.I)
DATE = r"(20\d\d)[-/](\d\d?)[-/](\d\d?)\s*(?:at\s*)?,?\s*(\d\d?):(\d\d)\s*([AP]M)?"


# ------------------------------------------------------------------ the notices
def clock(h: int, half: str) -> int:
    """Hours of the older notices: 6:00 PM, but also 22:00 PM."""
    if half == "PM" and h < 12:
        return h + 12
    return 0 if half == "AM" and h == 12 else h


def moment(g) -> int:
    return int(datetime(int(g[0]), int(g[1]), int(g[2]), clock(int(g[3]), g[5] or ""), int(g[4]), tzinfo=timezone.utc).timestamp() * 1000)


def read(b: dict) -> list:
    """[(ticker, start of the deposit suspension)] of one notice; without a clear time nothing."""
    title, text = b["title"].replace("（", "(").replace("）", ")"), b["text"]
    if OUT.search(title) or EDITED.search(text):
        return []
    coins = [k for k in dict.fromkeys(re.findall(r"\(([A-Z0-9]{2,10})\)", title)) if k not in ("BTC", "ETH", "BNB", "BEP2", "BEP20")]
    every = {moment(g) for g in re.findall(r"suspend(?:(?!suspend).){0,120}?" + DATE, text, re.I)}
    out = []
    for k in coins:
        own = re.search(r"withdrawals (?:of|for) (?:[A-Z0-9]+,? (?:and |& )?)*" + k + r"\b(?:(?!suspend).){0,60}suspend(?:(?!suspend).){0,120}?" + DATE, text)
        if own:
            out.append((k, moment(own.groups())))
        elif len(every) == 1:
            out.append((k, next(iter(every))))
    return out


def bars(release: int, stop: int):
    """Purchase = first 4h open at least five minutes after the release, sale = last open at or before the stop; None if they are less than a day apart."""
    z = T.ms(T.START)
    e = -((z - release - 300_000) // P.BAR_MS)
    return (int(e), int((stop - z) // P.BAR_MS)) if stop - (z + e * P.BAR_MS) >= LEAD else None


# ------------------------------------------------------------------ the bench
def features(c, last, q) -> np.ndarray:
    """Rise of 7 days, deviation of the 4h returns and mean turnover of 30 days, all known at the close of the bar."""
    n, w = len(c), 30 * BPD
    c, r = np.asarray(c, float), np.full(c.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = np.where(last[1:] == last[:-1], np.log(c[1:] / c[:-1]), np.nan)
        week = np.full(c.shape, np.nan)
        week[7 * BPD:] = np.where(last[7 * BPD:] == last[:-7 * BPD], np.log(c[7 * BPD:] / c[:-7 * BPD]), np.nan)

    def mean(v):
        k = np.isfinite(v)
        s, m = (np.vstack([np.zeros((1, c.shape[1])), np.cumsum(a, 0)]) for a in (np.where(k, v, 0.), k.astype(float)))
        out = np.full(c.shape, np.nan)
        cnt = m[w:] - m[:-w]
        out[w - 1:] = np.where(cnt >= w // 2, (s[w:] - s[:-w]) / np.maximum(cnt, 1), np.nan)
        return out
    a = mean(r)
    return np.stack([week, np.sqrt(np.maximum(mean(r * r) - a * a, 0)), mean(np.asarray(q, float))]) if n > w else np.full((3, *c.shape), np.nan)


def neighbours(F, ok, j: int, c: int, k: int = NEAR) -> np.ndarray:
    """The k eligible coins nearest by their places inside the bar."""
    w = np.flatnonzero(ok[j] & np.isfinite(F[:, j]).all(0))
    if c not in w:
        w = np.r_[w, c]
    r = np.argsort(np.argsort(F[:, j][:, w], 1, kind="stable"), 1).astype(float)
    d = ((r - r[:, w == c]) ** 2).sum(0)
    d[w == c] = np.inf
    return w[np.argsort(d, kind="stable")[:min(k, len(w) - 1)]]


def play(D: dict, events: list, F, shift: int = 0) -> dict:
    at, n, free, out = {str(s): i for i, s in enumerate(D["names"])}, len(D["px"]), {}, []
    for k, release, stop in sorted(events, key=lambda v: v[1]):
        c, b = at.get(f"{k}USDT"), bars(release, stop)
        if c is None or b is None:
            continue
        e, x = (v + shift * BPD for v in b)
        if e < 1 or x >= n or not D["ok"][e - 1, c] or e < free.get(c, 0):
            continue
        end = lambda i: np.minimum(x, D["last"][e - 1, i] - 1)                # noqa: B023,E731
        net = lambda i: 100 * (D["px"][end(i), i] / D["px"][e, i] * P.KEEP - 1)      # noqa: B023,E731
        mine = float(net(c))
        free[c] = x
        out.append((e - 1, c, x, mine, mine - float(np.mean(net(np.flatnonzero(D["ok"][e - 1])))), mine - float(np.mean(net(neighbours(F, D["ok"], e - 1, c))))))
    q = ("j", "coin", "x", "net", "excess", "near")
    return {a: np.array(v) for a, v in zip(q, zip(*out))} if out else {a: np.zeros(0) for a in q}


# ------------------------------------------------------------------ judgement
def by_bar(j, *v) -> list:
    """Signals of one bar are one event."""
    u, i = np.unique(j, return_inverse=True)
    return [u, *(np.bincount(i, a) / np.bincount(i) for a in v)]


def test(j, month, v, boot: int = 20_000) -> dict:
    u, m, x = by_bar(j, month, v)
    m = m.astype(int)
    k = int(m.max()) + 1
    s, n = np.bincount(m, x, k), np.bincount(m, minlength=k)
    live = np.flatnonzero(n)
    d = C.draws(np.array([s[live]]), np.array([n[live]], float), boot)[:, 0]
    return {"mean": float(x.mean()), "p": float((d > 0).mean()), "80": np.percentile(d, [10, 90]).round(2).tolist(), "z": float(x.mean() / d.std()), "events": len(u)}


def judge(t: dict, shifts: list, fair_best: list) -> dict:
    a = {q: test(t["j"], t["month"], t[q]) for q in ("excess", "near")}
    mean = lambda q, k: float(by_bar(t["j"][k], t[q][k])[1].mean()) if k.any() else -99.                                       # noqa: E731
    years = {q: {y: round(mean(q, t["year"] == y), 2) for y in COUNTED} for q in ("net", "excess", "near")}
    n = {y: int((t["year"] == y).sum()) for y in COUNTED}
    s = np.bincount(t["coin"], t["excess"])
    three = ~np.isin(t["coin"], np.argsort(-s)[:3])
    z = min(a["excess"]["z"], a["near"]["z"])
    luck = [max(b, q["z"]) for b, q in zip(fair_best, shifts)]
    net = mean("net", np.ones(len(t["j"]), bool))
    checks = {"excess": a["excess"]["p"] >= LEVEL and min(years["excess"].values()) > 0 and all(mean("excess", t["year"] != y) > 0 for y in COUNTED),
              "ordinary coins": a["near"]["p"] >= LEVEL and min(years["near"].values()) > 0,
              "net": net > 0, "without best 1%": C.without_best(t["excess"]) > 0, "signals": min(n.values()) >= C.LEAST, "not START": float(t["start"].mean()) < .5,
              "other dates": sum(a["excess"]["mean"] > q["excess"] for q in shifts) >= 4, "without three coins": mean("excess", three) > 0, "luck": sum(z > b for b in luck) >= 4}
    return {"passed": bool(all(checks.values())), "checks": {k: bool(v) for k, v in checks.items()}, **a, "net": net, "median": float(np.median(t["net"])), "years": years, "signals": n,
            "without_best_1%": C.without_best(t["excess"]), "without_three_coins": mean("excess", three), "z": z, "luck": luck, "near_START": float(t["start"].mean()), "shifts": shifts}


def finish(D: dict, t: dict, first: int = YEARS[0]) -> dict:
    j = t["j"].astype(int)
    t = {**t, "j": j, "coin": t["coin"].astype(int), "year": D["year"][j], "month": D["month"][j] - (YEARS[0] - 1970) * 12}
    k = np.isin(t["year"], COUNTED)
    return {q: v[k] for q, v in t.items()}


def main() -> int:
    import experiment_p6_newdata as X
    import provenance as PV
    PV.require_clean()
    B = json.loads((X.DATA / "notices" / "bodies.json").read_text(encoding="utf-8"))
    events = sorted({(k, b["release"], s) for b in B.values() for k, s in read(b)}, key=lambda v: v[1])
    D = E.load()
    names = [str(s) for s in D["names"]]
    q = C.turnover({s: g for s, g in ((s, C.pieces(s)) for s in names) if g}, names)
    F = features(D["c"], D["last"], q)
    t = finish(D, play(D, events, F))
    m = E.mask(D, "START")
    t["start"] = np.array([m[max(j - 3 * BPD, 0):j + 3 * BPD + 1, c].any() for j, c in zip(t["j"], t["coin"])])
    S = []
    for d in SHIFTS:
        s = finish(D, play(D, events, F, d))
        a = {k: test(s["j"], s["month"], s[k]) for k in ("excess", "near")}
        S.append({"days": d, "n": len(s["j"]), "excess": a["excess"]["mean"], "near": a["near"]["mean"], "z": min(a["excess"]["z"], a["near"]["z"])})
    best = json.loads((T.RES / "IDEA_ROUND_1.json").read_text(encoding="utf-8"))["fair_best"]
    r = judge(t, S, best)
    hours = (t["x"] - t["j"] - 1) * 24 / BPD
    out = {"spec": "idea-review-1229-spec.md", "verdict": "PASSED" if r["passed"] else "NOT_PASSED", "notices": len(B), "events_read": len(events), "trades": len(t["j"]),
           "hours_held_median": float(np.median(hours)), "won": 100 * float((t["net"] > 0).mean()), "UPGRADE": r, "provenance": PV.block()}
    (T.RES / "IDEA_ROUND_2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
