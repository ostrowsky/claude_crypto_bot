"""Which multi-day rises START missed in 2020-21 and what was known before them (missed-rises-1229-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 missed_rises.py
Reads the bench, notices and headlines on disk; writes docs/audit/results/MISSED_RISES.json and trader/runtime/missed_rises/reading.txt.
Nothing after 2021 is judged: outcomes of later alarms are dropped before any table is made.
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

E, T, P, BPD, LEVEL = C.E, C.T, C.P, C.BPD, C.LEVEL
DAY, FIRST, LAST, YEARS = 86_400_000, "2020-01-01", "2022-01-01", (2020, 2021)
SHUFFLES, LEAST, KINDS = 200, 25, ("new", "upgrade", "earn", "contest", "warning")
QUOTES = {"BTC", "ETH", "BNB", "USDT", "BUSD", "TUSD", "USDC", "PAX", "EUR", "TRY", "GBP", "AUD", "BRL", "RUB", "UTC"}


# ------------------------------------------------------------------ alarms
def alarms(s: dict) -> list:
    """First close a third of the smallest rise above the low, once a swing. good: 1 rise, 0 none, -1 the swing is still open."""
    lg, low, sd, out = np.log(s["c"]), np.asarray(s["low"]), s["sd"], []
    rise = {a for a, b in s["resets"] if b - a >= P.MIN_BARS and lg[b] - lg[a] >= max(P.GAIN, P.GAIN_SD * sd[a]) - 1e-9}
    done = -1
    for j in range(len(lg)):
        a = int(low[j])
        if a >= 0 and a != done and lg[j] - lg[a] >= max(P.GAIN, P.GAIN_SD * sd[a]) / 3:
            done = a
            out.append({"j": j, "low": a, "good": int(a in rise) if a != low[-1] else -1})
    return out


# ------------------------------------------------------------------ notices
def kind(t: str) -> str:
    for k, w in (("warning", r"\bremov|delist|cease|suspen|monitoring tag|withdrawal of"), ("upgrade", r"network upgrade|hard fork|\bupgrade\b|mainnet swap|token swap"),
                 ("contest", r"\bwin\b|competition|giveaway|airdrop|reward|promo|prize|distribut|to be won|to share|\bshare\b"),
                 ("earn", r"staking|savings|\bearn\b|launchpool|liquid swap|dual investment|\bvault|loan|apy|\bpool\b|farm")):
        if re.search(w, t, re.I):
            return k
    return "new"


def tickers(t: str) -> set:
    t = t.replace("（", "(").replace("）", ")")
    a = re.findall(r"\(([A-Z][A-Z0-9]{1,9})\)", t) + re.findall(r"\b([A-Z0-9]{2,10})/[A-Z]{3,5}\b", t)
    return {x for x in a if x not in QUOTES} | {x for x in a if x in ("BTC", "ETH", "BNB") and f"{x}/" in t and re.search(rf"\b{x}/(?:USD|EUR|TRY|GBP|BUSD|TUSD|USDC|PAX)", t)}


def named(ev: dict, coin: str, close: int, back: int) -> set:
    return {k for t, k, _ in ev.get(coin, []) if close - back <= t <= close}


def notices(folder: Path) -> dict:
    seen, ev = set(), {}
    for f in ("titles.json", "titles3.json"):
        for v in json.loads((folder / f).read_text(encoding="utf-8")).values():
            for x in v["rows"]:
                if x["code"] in seen:
                    continue
                seen.add(x["code"])
                for c in tickers(x["title"]):
                    ev.setdefault(c, []).append((x["releaseDate"], kind(x["title"]), x["title"]))
    return ev


# ------------------------------------------------------------------ the table
def place(v, ok, j, c, least: int = 10) -> np.ndarray:
    """Place 0..1 of coin c among the eligible coins of bar j."""
    out = np.full(len(j), np.nan)
    for i, (a, b) in enumerate(zip(j, c)):
        w = v[a][ok[a] & np.isfinite(v[a])]
        if len(w) >= least and np.isfinite(v[a, b]):
            out[i] = ((w < v[a, b]).sum() + .5 * (w == v[a, b]).sum()) / len(w)
    return out


def _side(k, month, bar, y, n) -> tuple:
    u, i = np.unique(bar[k], return_inverse=True)
    v = np.bincount(i, y[k]) / np.maximum(np.bincount(i), 1)
    m = month[k][np.unique(i, return_index=True)[1]] if len(u) else np.zeros(0, int)
    return np.bincount(m, v, n), np.bincount(m, minlength=n)


def line(f, month, bar, y, boot: int = 1000, seed: int = 1229) -> dict:
    """Flagged minus unflagged inside each month, months weighted by flagged bars, whole months drawn again."""
    n = int(month.max()) + 1
    (a, ka), (b, kb) = _side(f, month, bar, y, n), _side(~f, month, bar, y, n)
    m = np.flatnonzero((ka > 0) & (kb > 0))
    if len(m) < 6:
        return {"gain": float("nan"), "p": 0., "z": -9., "80": [float("nan")] * 2}
    d, w = a[m] / ka[m] - b[m] / kb[m], ka[m].astype(float)
    i = np.random.default_rng(seed).integers(0, len(m), (boot, len(m)))
    x = (d[i] * w[i]).sum(1) / w[i].sum(1)
    g = float((d * w).sum() / w.sum())
    return {"gain": g, "p": float((x > 0).mean()), "z": g / max(float(x.std()), 1e-9), "80": np.percentile(x, [10, 90]).round(2).tolist()}


def fit(r: dict, luck: float) -> bool:
    return bool(r["p"] >= LEVEL and r["z"] > luck and min(r["years"].values()) > 0 and min(r["signals"].values()) >= LEAST and r["excess"] > 0)


# ------------------------------------------------------------------ data
def collect(D: dict) -> dict:
    out = {k: [] for k in ("j", "low", "good", "coin")}
    for c, s in enumerate(D["names"]):
        for g in C.pieces(str(s)):
            i0 = int((g["t"][0] - T.ms(T.START)) // P.BAR_MS)
            for x in alarms(P.prepare(g)):
                for k, v in (("j", x["j"] + i0), ("low", x["low"] + i0), ("good", x["good"]), ("coin", c)):
                    out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def funding(names, root: Path) -> np.ndarray:
    """Mean of the last three payments known at the close of every bar."""
    z, out = T.ms(T.START), np.full((E.N, len(names)), np.nan)
    close = z + (np.arange(E.N, dtype=np.int64) + 1) * P.BAR_MS
    for i, s in enumerate(map(str, names)):
        t, r = [], []
        for d in (root / "history_bh" / "funding", root / "funding"):
            for q in (s, f"1000{s}"):
                if (d / f"{q}_funding.npz").exists():
                    with np.load(d / f"{q}_funding.npz") as f:
                        t.append(f["t"])
                        r.append(f["rate"])
                    break
        if not t:
            continue
        t, k = np.unique(np.concatenate(t), return_index=True)
        r = np.concatenate(r)[k]
        if len(t) < 3:
            continue
        m = np.r_[np.nan, np.nan, (r[2:] + r[1:-1] + r[:-2]) / 3]
        e = np.searchsorted(t, close, "right") - 1
        out[:, i] = np.where((e >= 0) & (close - t[np.maximum(e, 0)] <= DAY), m[np.maximum(e, 0)], np.nan)
    return out


def news(names, root: Path, what: str) -> np.ndarray:
    """Headlines of the last three closed UTC days, per day."""
    n, zero = E.N // BPD, T.ms(T.START) // DAY
    out = np.full((n + 1, len(names)), np.nan)
    for i, s in enumerate(map(str, names)):
        f = root / "outside" / what / f"{s}.json"
        if f.exists():
            v = np.zeros(n)
            for d, k in json.loads(f.read_text(encoding="utf-8")).items():
                a = int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000) // DAY - zero
                if 0 <= a < n:
                    v[a] = k
            q = np.r_[0., np.cumsum(v)]
            out[3:, i] = q[3:] - q[:-3]
    return out                                           # row d: days d-3 .. d-1


def crowd(A: dict, ok) -> np.ndarray:
    """Share of eligible coins with an alarm in the last 24 hours, known at the close."""
    hit = np.zeros(ok.shape, bool)
    hit[A["j"], A["coin"]] = True
    k = np.zeros(ok.shape[0])
    for j in range(ok.shape[0]):
        k[j] = (hit[max(j - BPD + 1, 0):j + 1].any(0) & ok[j]).sum() / max(ok[j].sum(), 1)
    return k


def past_place(v, j, back: int = 365 * BPD) -> np.ndarray:
    return np.array([(v[max(a - back, 0):a] < v[a]).mean() if a > 90 * BPD else np.nan for a in j])


def lines(D: dict, A: dict, root: Path) -> tuple:
    import idea_round as I
    j, c, ok, z = A["j"], A["coin"], D["ok"], T.ms(T.START)
    close = z + (j.astype(np.int64) + 1) * P.BAR_MS
    coin = [str(s)[:-4] for s in D["names"]]
    ev = notices(root / "notices")
    who = [named(ev, coin[b], int(t), 14 * DAY) for b, t in zip(c, close)]
    L = {f"notice {k}": (np.array([k in w for w in who]), np.ones(len(j), bool)) for k in KINDS}
    day = (j + 1) // BPD
    for n, w in (("headline", "news"), ("event headline", "cause")):
        v = news(D["names"], root, w)[day, c]
        L[n] = v > 0, np.isfinite(v)
    f, d = I.turnovers(D["names"])
    buy = np.full(f.shape, np.nan)
    q = np.cumsum(np.vstack([np.zeros((1, f.shape[1])), np.nan_to_num(f)]), 0)
    buy[3 * BPD - 1:] = q[3 * BPD:] - q[:-3 * BPD]
    buy[~np.isfinite(f)] = np.nan
    perp = np.full(f.shape, np.nan)
    bar = np.arange(E.N)
    e = (bar + 1) // BPD - 1
    perp[e >= 0] = d[e[e >= 0]]
    F = funding(D["names"], root)
    for n, v, low in (("funding", F, True), ("perp turnover", perp, False), ("net buying", buy, False)):
        x = place(v, ok, j, c)
        L[f"{n} high"] = x >= .8, np.isfinite(x)
        if low:
            L[f"{n} low"] = x <= .2, np.isfinite(x)
    s = crowd(A, ok)
    b = np.log(D["c"][:, list(map(str, D["names"])).index("BTCUSDT")].astype(float))
    btc = np.r_[np.full(3 * BPD, np.nan), b[3 * BPD:] - b[:-3 * BPD]]
    x = past_place(s, j)
    L["crowd high"], L["crowd low"] = (x >= .8, np.isfinite(x)), (x <= .2, np.isfinite(x))
    L["btc up"], L["btc down"] = (btc[j] > 0, np.isfinite(btc[j])), (btc[j] <= 0, np.isfinite(btc[j]))
    first = np.argmax(np.isfinite(D["c"]), 0)
    age = (j - first[c]) / BPD
    L["age under 90 d"], L["age over 2 y"] = (age < 90, np.ones(len(j), bool)), (age > 730, np.ones(len(j), bool))
    return L, s, btc, ev


def table(L: dict, A: dict, s, btc) -> dict:
    y, m, b, yr = A["money"], A["month"], A["j"], A["year"]
    out, rng = {}, np.random.default_rng(1229)
    for n, (f, k) in L.items():
        r = line(f[k], m[k], b[k], y[k])
        r["years"] = {q: line(f[k & (yr == q)], m[k & (yr == q)], b[k & (yr == q)], y[k & (yr == q)])["gain"] if (f & k & (yr == q)).any() else -99. for q in YEARS}
        r["signals"] = {q: int((f & k & (yr == q)).sum()) for q in YEARS}
        g = f & k
        r["excess"] = float(_mean(b[g], y[g])) if g.any() else -99.
        r["net"] = float(_mean(b[g], A["net"][g])) if g.any() else -99.
        r["success"], r["success_rest"], r["n"], r["n_rest"] = 100 * float(A["good"][g].mean()) if g.any() else None, 100 * float(A["good"][k & ~f].mean()), int(g.sum()), int((k & ~f).sum())
        out[n] = r
    order = np.argsort(m, kind="stable")
    cut = np.flatnonzero(np.diff(m[order])) + 1
    best = []
    lo, hi = b.min(), b.max()
    for _ in range(SHUFFLES):
        p = np.arange(len(m))
        for g in np.split(order, cut):
            p[g] = rng.permutation(g)
        v, u = [], lo + (b - lo + int(rng.integers(30 * BPD, hi - lo - 30 * BPD))) % (hi - lo)
        for n, (f, k) in L.items():
            if n.startswith(("crowd", "btc")):
                x = past_place(s, u) if n.startswith("crowd") else btc[u]
                g = {"crowd high": x >= .8, "crowd low": x <= .2, "btc up": x > 0, "btc down": x <= 0}[n]
                q = np.isfinite(x)
            else:
                g, q = f[p], k[p]
            v.append(line(g[q], m[q], b[q], y[q], 300)["z"])
        best.append(max(v))
    luck = float(np.percentile(best, 80))
    for r in out.values():
        r["fits"] = fit(r, luck)
    return {"luck_z": luck, "lines": out}


def _mean(bar, y) -> float:
    i = np.unique(bar, return_inverse=True)[1]
    return (np.bincount(i, y) / np.bincount(i)).mean()


# ------------------------------------------------------------------ anatomy and reading
def anatomy(D: dict, A: dict, s) -> tuple:
    a, b, m = E.at(FIRST), E.at(LAST), E.mask(D, "START")
    al = {(int(c), int(l)): int(j) for c, l, j in zip(A["coin"], A["low"], A["j"])}
    S, F = D["S_START"], D["F_START_1.5"]
    run, R = np.cumsum(D["mlog"]), []
    for c, t0, th, t1 in D["up"].astype(int):
        if not a <= t0 < b or t1 >= b or not D["ok"][t0:th + 1, c].any():
            continue
        g = float(np.log(D["c"][t1, c] / D["c"][t0, c]))
        j = al.get((c, t0), th)
        w = S[t0:th + 1, c] - F[t0:th + 1]
        R.append({"coin": int(c), "t0": int(t0), "third": int(th), "t1": int(t1), "gain": 100 * (np.exp(g) - 1), "own": g - float(run[t1] - run[t0]), "alarm": j, "crowd": float(s[j]),
                  "caught": bool(m[max(t0 - 1, 0):th + 1, c].any()), "short_of_floor": float(np.nanmax(w)) if np.isfinite(w).any() else None})
    big = [r for r in R if not r["caught"] and r["gain"] >= 50]
    got = [r for r in R if r["caught"] and r["gain"] >= 50]

    def about(v):
        return {"n": len(v), "with_the_market_pct": 100 * float(np.mean([r["crowd"] >= .2 for r in v])), "crowd_median_pct": 100 * float(np.median([r["crowd"] for r in v])),
                "gain_median": float(np.median([r["gain"] for r in v])), "own_part_median_pct": 100 * float(np.median([np.exp(r["own"]) - 1 for r in v])),
                "own_part_positive_pct": 100 * float(np.mean([r["own"] > 0 for r in v])), "core_pct": 100 * float(np.mean([r["coin"] < D["core"] for r in v])),
                "days_median": float(np.median([(r["t1"] - r["t0"]) / BPD for r in v]))}
    k = E.at(LAST)
    rank = [float((S[r["t0"]:r["third"] + 1, r["coin"]].max() > S[a:k][D["ok"][a:k]]).mean()) for r in big if np.isfinite(S[r["t0"]:r["third"] + 1, r["coin"]]).all()]
    return {"rises": len(R), "caught_early": sum(r["caught"] for r in R), "missed_large": about(big), "caught_large": about(got), "place_of_START_score_median": float(np.median(rank)) if rank else None}, big


def reading(D: dict, A: dict, big: list, ev: dict, root: Path) -> str:
    import news_heads as NH
    z, week, used, pick = T.ms(T.START), {}, set(), []
    for r in sorted(big, key=lambda r: -r["own"]):
        w = r["t0"] // (7 * BPD)
        if r["coin"] in used or week.get(w, 0) >= 3:
            continue
        used.add(r["coin"])
        week[w] = week.get(w, 0) + 1
        pick.append(("ROSE", r["coin"], r["alarm"], r["third"], r["gain"], r["own"]))
        if len(pick) == 40:
            break
    rng, rest = np.random.default_rng(1229), []
    for _, c, j, th, *_ in pick:
        k = np.flatnonzero((A["good"] == 0) & (A["month"] == D["month"][j] - (YEARS[0] - 1970) * 12) & (A["coin"] != c))
        q = int(rng.choice(k))
        rest.append(("FAILED", int(A["coin"][q]), int(A["j"][q]), int(A["j"][q]) + max(th - j, 1), 0., 0.))
    heads = {}
    for f in sorted((root / "outside" / "heads").glob("*.jsonl")):
        for x in f.read_text(encoding="utf-8").splitlines():
            q = json.loads(x)
            if "2019-12-01" <= q[2] < "2022-02-01":
                for s in NH.named(q[3]):
                    heads.setdefault(str(s).replace("USDT", ""), []).append((int(datetime.fromisoformat(q[2]).replace(tzinfo=timezone.utc).timestamp() * 1000), "headline", q[3]))
    out = []
    for kind_, c, j, th, g, own in pick + rest:
        s, t = str(D["names"][c])[:-4], z + (j + 1) * P.BAR_MS
        day = datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")
        out.append(f"\n{kind_} {s} alarm {day} gain {g:.0f}% above market {100 * (np.exp(own) - 1):.0f}%")
        for u, k, x in sorted(ev.get(s, []) + heads.get(s, [])):
            if t - 14 * DAY <= u <= z + (th + 1) * P.BAR_MS:
                out.append(f"  {(u - t) / 3_600_000:+7.1f} h  {k:8s} {x[:150]}")
    return "\n".join(out)


def main() -> int:
    import experiment_p6_newdata as X
    import provenance as PV
    PV.require_clean()
    D = E.load()
    A = collect(D)
    s = crowd(A, D["ok"])
    k = (A["j"] >= E.at(FIRST)) & (A["j"] < E.at(LAST)) & D["ok"][A["j"], A["coin"]]
    Q = {q: v[k] for q, v in A.items()}
    Q["net"], Q["money"] = D["net"][Q["j"], Q["coin"]].astype(float), D["money"][Q["j"], Q["coin"]].astype(float)
    # the end of the window is the end of what may be known: alarms whose swing or trade reaches 2022 are left out
    end = E.at(LAST)
    low_end = np.array([D["stop"][j, c] for j, c in zip(Q["j"], Q["coin"])])
    g = (Q["good"] >= 0) & (low_end < end)
    Q = {q: v[g] for q, v in Q.items()}
    Q["year"], Q["month"] = D["year"][Q["j"]], D["month"][Q["j"]] - (YEARS[0] - 1970) * 12
    L, _, btc, ev = lines_for(D, A, Q, X.DATA)
    an, big = anatomy(D, A, s)
    tab = table(L, Q, s, btc)
    root = X.DATA / "missed_rises"
    root.mkdir(exist_ok=True)
    (root / "reading.txt").write_text(reading(D, Q, big, ev, X.DATA), encoding="utf-8")
    out = {"spec": "missed-rises-1229-spec.md", "alarms": len(Q["j"]), "success_pct": 100 * float(Q["good"].mean()), "excess_all": float(_mean(Q["j"], Q["money"])), "net_all": float(_mean(Q["j"], Q["net"])),
           "anatomy": an, "table": tab, "rule": [n for n, r in tab["lines"].items() if r["fits"]], "provenance": PV.block()}
    (T.RES / "MISSED_RISES.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({q: v for q, v in out.items() if q not in ("provenance", "table")}, indent=1))
    print("luck z", round(tab["luck_z"], 2))
    for n, r in sorted(tab["lines"].items(), key=lambda v: -v[1]["z"]):
        print(f"{n:18s} n {r['n']:6d}/{r['n_rest']:6d} success {r['success'] or 0:5.1f}/{r['success_rest']:5.1f} gain {r['gain']:+6.2f} {r['80']} P {r['p']:.2f} z {r['z']:+5.2f} years {r['years'][2020]:+.2f} {r['years'][2021]:+.2f} "
              f"excess {r['excess']:+.2f} net {r['net']:+.2f} {r['signals']} {'FITS' if r['fits'] else ''}")
    return 0


def lines_for(D: dict, every: dict, Q: dict, root: Path) -> tuple:
    """The crowd counts every alarm; the lines are made for the judged ones."""
    L, s, btc, ev = lines(D, Q, root)
    s = crowd(every, D["ok"])
    x = past_place(s, Q["j"])
    L["crowd high"], L["crowd low"] = (x >= .8, np.isfinite(x)), (x <= .2, np.isfinite(x))
    return L, s, btc, ev


if __name__ == "__main__":
    raise SystemExit(main())
