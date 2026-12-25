"""Do network use, attention, news or margin longs announce multi-day rises? (outside-sources-1225-spec.md). Research only, no order.

  (from trader/) ../pyembed/python.exe -X utf8 outside.py cover | choose | look | fresh-build | fresh | news-choose | news-look | news-fresh NAME
Reads trader/runtime/outside/ and the price tables of rule_mix; writes docs/audit/results/OUTSIDE_*.json.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rule_mix as R              # noqa: E402
import trend_picker as T          # noqa: E402

BPD, DAY = R.BPD, 86_400_000
SOURCES = {"ADDR": ("coinmetrics", "_AdrActCnt", "flow"), "XFER": ("coinmetrics", "_TxTfrCnt", "flow"), "HOLD": ("coinmetrics", "_AdrBalCnt", "stock"),
           "WIKI": ("wiki", "", "flow"), "NEWS": ("news", "", "count"), "CAUSE": ("cause", "", "count"), "LONG": ("bitfinex", "", "stock")}
LAG = {"ADDR": 1, "XFER": 1, "HOLD": 1, "WIKI": 1, "NEWS": 0, "CAUSE": 0, "LONG": 0}
NEWS_NAMES = ["NEWS|RAW", "NEWS|AHEAD", "CAUSE|AHEAD"]
FORMS = ("RAW", "AHEAD")
SHARE, FLOOR, MIN_COINS = .10, 1.5, 12


def feature(x: np.ndarray, kind: str) -> np.ndarray:
    """z of the daily series against the coin's own previous 90 days; day d uses days up to d only."""
    x = np.asarray(x, float)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore")
        if kind == "count":
            m = 3 * R.roll(x, 28, np.mean, 3)
            z = (R.roll(x, 3, np.sum) - m) / np.sqrt(m + 1)
            z[~(R.roll(np.isfinite(x).astype(float), 90, np.sum) >= 90)] = np.nan
            return z
        if kind == "flow":
            old = R.roll(x, 28, np.nanmean, 3)
            e = .01 * old + 1e-9
            y = np.log((R.roll(x, 3, np.nanmean) + e) / (old + e))
        else:
            y = np.log(x / R.lag(x, 7))
        y[~np.isfinite(y) | ~np.isfinite(x)] = np.nan
        have = R.roll(np.isfinite(y).astype(float), 90, np.sum, 1)
        z = (y - R.roll(y, 90, np.nanmean, 1)) / R.roll(y, 90, np.nanstd, 1)
        z[~(have >= 60) | ~np.isfinite(z)] = np.nan
    return z


def delay(z: np.ndarray, n: int) -> np.ndarray:
    return z if not n else np.vstack([np.full((n, z.shape[1]), np.nan), z[:-n]])


def ahead(z: np.ndarray, price: list) -> np.ndarray:
    """Residual of a same-day regression of z on the price inputs."""
    out = np.full(z.shape, np.nan)
    for d in range(len(z)):
        k = np.isfinite(z[d]) & np.all([np.isfinite(p[d]) for p in price], 0)
        if k.sum() >= MIN_COINS:
            A = np.column_stack([np.ones(k.sum()), *(p[d][k] for p in price)])
            out[d, k] = z[d, k] - A @ np.linalg.lstsq(A, z[d, k], rcond=None)[0]
    return out


def false_history(z: np.ndarray, world: int) -> np.ndarray:
    """Every coin's own values, moved by its own random number of days."""
    if not world:
        return z
    g, out = np.random.default_rng(1000 + world), z.copy()
    for c in range(z.shape[1]):
        k = np.flatnonzero(np.isfinite(z[:, c]))
        if len(k) > 1:
            lo = min(100, len(k) // 3)
            out[k, c] = np.roll(z[k, c], int(g.integers(lo, max(len(k) - lo, lo + 1))))
    return out


def fire(f: np.ndarray) -> np.ndarray:
    have = np.isfinite(f)
    n = have.sum(1)
    rank = np.argsort(np.argsort(-np.where(have, f, -np.inf), 1, kind="stable"), 1, kind="stable")
    on = have & (rank < np.floor(SHARE * n + 1e-9)[:, None]) & (np.where(have, f, -np.inf) >= FLOOR) & (n >= MIN_COINS)[:, None]
    return R.first(on)


def judge(D: dict, f: np.ndarray, full: bool = False):
    """f: days x coins. D: price tables on 4h bars that start at a UTC midnight; a day's decision is its last bar."""
    n = len(f) * BPD
    F = np.full((n, f.shape[1]), np.nan)
    F[BPD - 1::BPD] = f
    S = np.zeros(F.shape, bool)
    fine = np.isfinite(D["net_B"][:n])
    g = np.where(fine[BPD - 1::BPD], f, np.nan)
    S[BPD - 1::BPD] = fire(g)
    p = R.pick(S, D["x_B"][:n], F)
    if len(p) < 20:
        return None
    j, c = np.array(p).T
    V = {k: np.where(np.isfinite(F), D[k][:n], np.nan) for k in ("net_B", "early")}
    dm, de = R.minus(V["net_B"], R.bar_mean(V["net_B"]), p), 100 * R.minus(V["early"], R.bar_mean(V["early"]), p)
    net, mo, yr = V["net_B"][j, c].astype(float), D["month"][j], D["year"][j]
    r = {"n": len(p), "net": net.mean(), "early": np.nanmean(de), "money": dm.mean(), "raw_early": 100 * np.nanmean(V["early"][j, c]), "zm": R.zscore(dm, mo), "ze": R.zscore(de, mo),
         "p_money": R.phi(R.zscore(dm, mo)), "p_early": R.phi(R.zscore(de, mo)), "good_years": np.mean([dm[yr == y].mean() > 0 for y in np.unique(yr)]), "years": len(np.unique(yr))}
    if full:
        b = {k: T.draws(np.asarray(v, float), mo) for k, v in (("early", de), ("money", dm), ("net", net))}
        r |= {f"p_{k}": (v > 0).mean() for k, v in b.items()} | {f"{k}_80": [round(float(q), 2) for q in np.percentile(v, [10, 90])] for k, v in b.items()}
        days = (D["x_B"][j, c] - j - 1) / BPD
        r |= {"won": (net > 0).mean(), "median": np.median(net), "days_held": days.mean(), "without_best_5": np.sort(net)[:-5].mean(),
              "by_year": {int(y): [int((yr == y).sum()), round(float(net[yr == y].mean()), 2), round(float(dm[yr == y].mean()), 2)] for y in np.unique(yr)}}
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in r.items()}


def passes(r, bad: list, min_n: int, years: float) -> bool:
    return bool(r and r["n"] >= min_n and r["net"] > 0 and r["p_early"] >= R.LEVEL and r["p_money"] >= R.LEVEL and r["good_years"] >= years
                and all(sum(b is None or r[k] > b[k] for b in bad) >= 4 for k in ("early", "money")))


blocked = R.blocked


# ------------------------------------------------------------------ files
def read(source: str, coins: list, days: np.ndarray) -> np.ndarray:
    from outside_data import folder
    src, tail, kind = SOURCES[source]
    out = np.full((len(days), len(coins)), np.nan)
    for c, s in enumerate(coins):
        f = folder(src) / f"{s}{tail}.json"
        if f.exists():
            z = json.loads(f.read_text(encoding="utf-8"))
            x = np.array([z.get(d, np.nan) for d in days], float)
            if source == "LONG":
                x[x <= 0] = np.nan
            out[:, c] = feature(x, kind)
    return delay(out, LAG[source])


class Tables:
    """Price tables of one window, cut to whole days of its years, with the source features beside them."""
    def __init__(self, w: str, tag: str = "", years=None):
        with np.load(R.folder() / f"{w}_0{tag}.npz") as z:
            P = {k: z[k] for k in ("coins", "net_B", "early", "x_B", "r1", "r7", "c25", "VOLUP")}
        self.coins = P.pop("coins").tolist()
        years = years or R.WINDOWS[w][1]
        t0 = R.ms(R.START)
        self.a = (R.ms(f"{years[0]}-01-01") - t0) // 14_400_000
        n = (len(P["net_B"]) - self.a) // BPD * BPD
        self.D = {k: v[self.a:self.a + n] for k, v in P.items()}
        self.D["x_B"] = np.where(self.D["x_B"] >= 0, self.D["x_B"] - self.a, -1)
        t = (t0 + (self.a + np.arange(n, dtype=np.int64)) * 14_400_000).astype("datetime64[ms]")
        self.D |= {"month": t.astype("datetime64[M]").astype(int), "year": t.astype("datetime64[Y]").astype(int) + 1970}
        self.off = int((R.ms(f"{years[0]}-01-01") - R.ms("2017-01-01")) // DAY)
        self.days = np.arange(np.datetime64("2017-01-01"), t[-1].astype("datetime64[D]") + 1).astype(str)
        at = lambda k: self.D[k][BPD - 1::BPD].astype(float)                                # noqa: E731
        self.price = [at(k) for k in ("r1", "r7", "c25", "VOLUP")]

    def form(self, name: str, world: int = 0) -> np.ndarray:
        s, form = name.split("|")
        z = false_history(read(s, self.coins, self.days)[self.off:], world)
        return z if form == "RAW" else ahead(z, self.price)

    def link(self, name: str) -> list:
        """Mean daily rank correlation with the coming trade result, and its t over months."""
        f, v = self.form(name), self.D["net_B"][BPD - 1::BPD]
        ic, mo = [], []
        for d in range(len(f)):
            k = np.isfinite(f[d]) & np.isfinite(v[d])
            if k.sum() >= MIN_COINS:
                a, b = (np.argsort(np.argsort(x[d][k])) for x in (f, v))
                ic.append(np.corrcoef(a, b)[0, 1])
                mo.append(self.D["month"][d * BPD])
        return [round(float(np.mean(ic)), 4), round(R.zscore(np.array(ic), np.array(mo)), 2), len(ic)] if ic else None


def names() -> list:
    return [f"{s}|{f}" for s in SOURCES if s not in ("NEWS", "CAUSE") for f in FORMS]


def cover() -> dict:
    W = Tables("choose")
    out = {}
    for s in SOURCES:
        z = np.isfinite(W.form(f"{s}|RAW")) & np.isfinite(W.D["net_B"][BPD - 1::BPD])
        out[s] = {int(y): round(float(z[W.D["year"][::BPD] == y].sum(1).mean()), 1) for y in range(2018, 2024)}
    return out


def choose(which: list) -> dict:
    W, rows = Tables("choose"), {}
    for x in which:
        r, bad = judge(W.D, W.form(x), True), [judge(W.D, W.form(x, w)) for w in range(1, 6)]
        rows[x] = {"real": r, "false": [b and {k: round(b[k], 2) for k in ("n", "early", "money", "net")} for b in bad], "link": W.link(x),
                   "qualified": passes(r, bad, 100 if x.startswith("LONG") else 150, .6)}
    good = {x: v["real"]["zm"] for x, v in rows.items() if v["qualified"]}
    return {"finalists": R.finalists(good), "rows": rows}


def look(fin: list) -> dict:
    W, out = Tables("look"), {}
    for x in fin:
        r, bad = judge(W.D, W.form(x), True), [judge(W.D, W.form(x, w)) for w in range(6, 11)]
        out[x] = {"real": r, "false": [b and {k: round(b[k], 2) for k in ("n", "early", "money", "net")} for b in bad], "verdict": "TRIAL" if passes(r, bad, 40, 0) else "NOT_PASSED"}
    return out


def fresh_verdict(r, bad: list) -> str:
    ok = r and r["n"] >= 40 and r["net"] > 0 and r["p_money"] >= R.LEVEL and sum(b is None or r["money"] > b["money"] for b in bad) >= 4
    return "NOT_CONFIRMED" if not ok else "CONFIRMED_FULL" if r["p_early"] >= R.LEVEL else "CONFIRMED"


def fresh(name: str = "HOLD|RAW") -> dict:
    W = Tables("look", "_fresh", range(2018, 2026))
    r, bad = judge(W.D, W.form(name), True), [judge(W.D, W.form(name, w)) for w in range(11, 16)]
    return {name: {"real": r, "false": [b and {k: round(b[k], 2) for k in ("n", "early", "money", "net")} for b in bad], "link": W.link(name), "verdict": fresh_verdict(r, bad)}}


def main(argv=None) -> int:
    import provenance as PV
    a = sys.argv[1:] if argv is None else argv
    if a == ["cover"]:
        print(json.dumps(cover(), indent=1))
        return 0
    if a == ["fresh-build"]:
        from outside_data import FRESH
        R.build("look", 0, [f"{c}USDT" for c in FRESH], "_fresh")
        return 0
    cmd = a[0] if a else ""
    if cmd not in ("choose", "look", "fresh", "news-choose", "news-look", "news-fresh"):
        print(__doc__)
        return 1
    PV.require_clean()
    news, step = cmd.startswith("news-"), cmd.split("-")[-1]
    f = {k: R.RES / f"OUTSIDE_{'NEWS_' if news else ''}{k.upper()}.json" for k in ("choose", "look", "fresh")}
    if step != "choose" and f[step].exists():
        sys.exit("this check was already run")
    if step == "choose":
        out = choose(NEWS_NAMES if news else names())
    elif step == "fresh":
        out = fresh(*a[1:2])
    else:
        ch = json.loads(f["choose"].read_text(encoding="utf-8")) if f["choose"].exists() else None
        why = blocked(ch, False)
        if why:
            sys.exit(why)
        out = look(ch["finalists"])
    f[step].write_text(json.dumps({"spec": "outside-sources-1225-spec.md", **out, "provenance": PV.block()}, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
