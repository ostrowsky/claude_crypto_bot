"""Multi-day uptrend signals: choose the rule on 2018-2023, judge it once on 2024-2026 (multiday-trend-signals-1216-spec.md).

  pyembed\\python.exe files\\_backtest_multiday_trend.py panel    4h bars of the 93 coins -> .runtime/backtests/
  pyembed\\python.exe files\\_backtest_multiday_trend.py train    216 candidates, the winner's delay control
  pyembed\\python.exe files\\_backtest_multiday_trend.py test     one look, admitted winner only (marker)

Read-only for the bot. Reads the trader's 15m archive as data files; imports no trader module.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import multiday_trend as M  # noqa: E402

SPEC = "multiday-trend-signals-1216-spec.md"
TRAIN = ("2018-01-01", "2024-01-01")
TEST = ("2024-01-01", "2026-12-16")
WARMUP_DAYS = 90
COST = 0.003
N_COINS = 93
N_DELAY = 200
BOOT = 2000
EARLY_MIN, SIGNALS_MAX, TRADES_MIN, YEARS_MIN = 0.40, 3.0, 300, 4


@dataclass(frozen=True)
class Cand:
    cadence: str
    filt: str
    entry: str
    exit: str

    @property
    def name(self) -> str:
        return "|".join((self.cadence, self.filt, self.entry, self.exit))


def candidates() -> list:
    return [Cand(k, f, e, x) for k in ("H4", "D1") for f in M.FILTER_NAMES for e in M.ENTRY_NAMES for x in M.EXIT_NAMES]


# ------------------------------------------------------------------ decisions (tested)
def eligible(r: dict) -> bool:
    return r["early"] >= EARLY_MIN and r["signals_per_day"] <= SIGNALS_MAX and r["n"] >= TRADES_MIN


def select(res: dict):
    ok = [k for k, r in res.items() if eligible(r)]
    return max(ok, key=lambda k: res[k]["t_excess"]) if ok else None


def _pays(r):
    return r["mean_net_lo95"] > 0


def _beats_delay(r):
    return r["mean_excess"] > r["delay_p95"]


def admitted(r: dict):
    c = {"net_lo95_gt_0": _pays(r), "beats_delay_p95": _beats_delay(r),
         "years": sum(v > 0 for v in r["excess_by_year"].values()) >= YEARS_MIN}
    return all(c.values()), c


def verdict(r: dict) -> str:
    if not (_beats_delay(r) and r["early"] >= EARLY_MIN and r["signals_per_day"] <= SIGNALS_MAX):
        return "REJECT"
    return "ACCEPT" if _pays(r) else "SIGNAL_ONLY"


def open_test(marker, info: dict) -> None:
    marker = Path(marker)
    if not info.get("winner") or not info.get("admitted"):
        raise RuntimeError("MDT: no admitted winner on train; the test half stays closed")
    if marker.exists():
        raise RuntimeError("MDT: the test half was already opened (%s)" % marker)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({**info, "opened_utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")


# ------------------------------------------------------------------ data
def data_root() -> Path:
    for r in (HERE.parent, Path("D:/Projects/claude_crypto_bot")):
        if (r / "trader" / "runtime" / "history").exists():
            return r
    raise RuntimeError("no trader/runtime/history found")


def ms(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def watchlist(root: Path) -> list:
    w = json.loads((root / "files" / "watchlist.json").read_text(encoding="utf-8"))
    return w if isinstance(w, list) else (w.get("symbols") or w.get("watchlist") or list(w))


def load_15m(root: Path, sym: str):
    """bh archive, then the 2023+ archive, then the bot's long csv for the last weeks. Later sources add new bars only."""
    t, o, c = np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0)
    for d in ("history_bh", "history"):
        fp = root / "trader" / "runtime" / d / f"{sym}_15m.npz"
        if fp.exists():
            with np.load(fp) as z:
                m = z["t"] > (t[-1] if len(t) else -1)
                t, o, c = np.r_[t, z["t"][m]], np.r_[o, z["o"][m]], np.r_[c, z["c"][m]]
    fp = root / "history" / f"{sym}_15m_419d.csv"
    if fp.exists():
        rows = []
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                try:
                    rows.append((int(datetime.fromisoformat(r["ts"]).timestamp() * 1000), float(r["open"]), float(r["close"])))
                except (ValueError, KeyError):
                    continue
        if rows:
            a = np.array(rows)
            m = a[:, 0] > (t[-1] if len(t) else -1)
            t, o, c = np.r_[t, a[m, 0].astype(np.int64)], np.r_[o, a[m, 1]], np.r_[c, a[m, 2]]
    return t, o, c


def make_panel(root: Path, syms: list, t0: int, t1: int) -> M.Panel:
    return M.build({s: M.to_4h(*load_15m(root, s)) for s in syms}, t0, t1)


def cached_panel(root: Path, tag: str, syms: list) -> M.Panel:
    fp = root / ".runtime" / "backtests" / f"mdt_panel_{tag}.npz"
    if fp.exists():
        with np.load(fp) as z:
            return M.Panel(z["ts"], z["O"], z["C"], [str(s) for s in z["syms"]])
    p = make_panel(root, syms, ms(TRAIN[0]) - WARMUP_DAYS * M.DAY_MS, ms(TEST[1]))
    fp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fp, ts=p.ts, O=p.O, C=p.C, syms=np.array(p.syms))
    return p


def cut(p: M.Panel, day_from: str, day_to: str) -> tuple:
    """Rows of [day_from - warm-up, day_to); the second value is the first scored row."""
    a = max(0, int((ms(day_from) - WARMUP_DAYS * M.DAY_MS - p.ts[0]) // M.BAR_MS))
    b = int((ms(day_to) - p.ts[0]) // M.BAR_MS)
    q = M.Panel(p.ts[a:b], p.O[a:b], p.C[a:b], p.syms)
    return q, int((ms(day_from) - q.ts[0]) // M.BAR_MS)


# ------------------------------------------------------------------ scoring
def all_trends(p: M.Panel, sig, start: int) -> list:
    out = []
    for j in range(len(p.syms)):
        out += [dict(x, s=j) for x in M.label_trends(p.C[:, j], sig[:, j]) if x["t0"] >= start]
    return out


class Scorer:
    def __init__(self, p: M.Panel, sig, start: int):
        self.p, self.start = p, start
        self.trends = all_trends(p, sig, start)
        self.months = np.array([M.month_of(t) for t in p.ts])
        self.years = np.array([m[:4] for m in self.months])
        d = M.log_steps(p)
        ok = np.isfinite(p.C[:-1]) & np.isfinite(p.C[1:])
        self.mu = {}
        for y in np.unique(self.years):
            r = self.years[:-1] == y
            n = ok[r].sum(axis=0)
            self.mu[y] = np.where(n > 0, (d[r] * ok[r]).sum(axis=0) / np.maximum(n, 1), 0.0)
        self.coin_days = np.isfinite(p.C[start:]).sum() / M.BPD
        self.in_trend = np.zeros(p.C.shape, dtype=bool)
        for x in self.trends:
            self.in_trend[x["t0"]:x["t1"], x["s"]] = True

    def excess(self, tr) -> np.ndarray:
        yr = self.years[tr["e"]]
        mu = np.array([self.mu[y][s] for y, s in zip(yr, tr["s"])]) if len(yr) else np.zeros(0)
        return np.log1p(np.maximum(tr["net"], -0.999)) - (tr["x"] - tr["e"]) * mu

    def trades(self, tr, seed: int = 7, boot: int = BOOT) -> dict:
        n = len(tr["net"])
        if n == 0:
            return {"n": 0, "t_excess": -9.0, "mean_excess": 0.0, "mean_net": 0.0, "mean_net_lo95": -1.0, "mean_net_hi95": 1.0,
                    "signals_per_day": 0.0, "excess_by_year": {}}
        ex, mo, yr = self.excess(tr), self.months[tr["e"]], self.years[tr["e"]]
        _, g = np.unique(mo, return_inverse=True)
        k = g.max() + 1
        cnt = np.bincount(g, minlength=k).astype(float)
        dev = np.bincount(g, weights=ex - ex.mean(), minlength=k)
        se = np.sqrt((dev ** 2).sum()) / n
        sm = np.bincount(g, weights=tr["net"], minlength=k)
        w = np.random.default_rng(seed).integers(0, k, (boot, k))
        b = sm[w].sum(axis=1) / np.maximum(cnt[w].sum(axis=1), 1)
        net = tr["net"]
        win = net > 0
        return {"n": n, "t_excess": float(ex.mean() / se) if se > 0 else 0.0, "mean_excess": float(ex.mean()),
                "mean_net": float(net.mean()), "median_net": float(np.median(net)),
                "mean_net_lo95": float(np.percentile(b, 2.5)), "mean_net_hi95": float(np.percentile(b, 97.5)),
                "win": float(win.mean()), "avg_win": float(net[win].mean()) if win.any() else 0.0,
                "avg_loss": float(net[~win].mean()) if (~win).any() else 0.0,
                "hold_days_median": float(np.median(tr["x"] - tr["e"]) / M.BPD),
                "entry_in_trend": float(self.in_trend[tr["e"], tr["s"]].mean()),
                "signals_per_day": n / self.coin_days * N_COINS, "months": int(k),
                "net_by_year": {y: float(net[yr == y].mean()) for y in np.unique(yr)},
                "n_by_year": {y: int((yr == y).sum()) for y in np.unique(yr)},
                "excess_by_year": {y: float(ex[yr == y].mean()) for y in np.unique(yr)}}


def pick(tr: dict, v: int, start: int) -> dict:
    m = (tr["v"] == v) & (tr["e"] >= start)
    return {k: x[m] for k, x in tr.items()}


def mask_start(E: np.ndarray, start: int) -> np.ndarray:
    E = E.copy()
    E[..., :start, :] = False
    return E


def run_grid(p, sig, start, sc, cands) -> dict:
    fl, fx = M.filters(p), M.exit_flags(p)
    res = {}
    for cad in ("H4", "D1"):
        cs = [c for c in cands if c.cadence == cad]
        if not cs:
            continue
        en = M.entries(p, sig, 1 if cad == "H4" else M.BPD)
        pairs = sorted({(c.filt, c.entry) for c in cs})
        E = mask_start(np.stack([en[e] & fl[f] for f, e in pairs]), start)
        sim = M.simulate(p, sig, E, [pairs.index((c.filt, c.entry)) for c in cs], [c.exit for c in cs], fx, cad == "D1", COST)
        q = M.Panel(p.ts[start:], p.O[start:], p.C[start:], p.syms)
        tm = M.trend_metrics(sim.hold[:, start:], q, [dict(x, t0=x["t0"] - start, t1=x["t1"] - start, third=x["third"] - start)
                                                      for x in sc.trends])
        for v, c in enumerate(cs):
            r = sc.trades(pick(sim.trades, v, start))
            r.update(early=float(tm["early"][v]), captured=float(tm["captured"][v]), exposure=float(tm["exposure"][v]))
            res[c.name] = r
    return res


def winner_trades(p, sig, start, c: Cand) -> dict:
    E = mask_start((M.entries(p, sig, 1 if c.cadence == "H4" else M.BPD)[c.entry] & M.filters(p)[c.filt])[None], start)
    return pick(M.simulate(p, sig, E, [0], [c.exit], M.exit_flags(p), c.cadence == "D1", COST).trades, 0, start)


def delay_control(p, sig, start, sc, c: Cand, tr, n=N_DELAY, batch=50) -> list:
    src = np.column_stack([tr["e"], tr["s"]])
    T, S = p.C.shape
    fx, out = M.exit_flags(p), []
    for a in range(0, n, batch):
        E = np.stack([M.delayed(src, T, S, 1000 + k) for k in range(a, min(n, a + batch))])
        sim = M.simulate(p, sig, E, list(range(len(E))), [c.exit] * len(E), fx, c.cadence == "D1", COST)
        out += [float(sc.excess(pick(sim.trades, v, start)).mean()) for v in range(len(E))]
    return out


def with_delay(r, p, sig, start, sc, c) -> dict:
    tr = winner_trades(p, sig, start, c)
    d = delay_control(p, sig, start, sc, c, tr)
    r.update(delay_p95=float(np.percentile(d, 95)), delay_median=float(np.median(d)), delay_p5=float(np.percentile(d, 5)))
    return r


def by_name(name: str) -> Cand:
    return next(c for c in candidates() if c.name == name)


def line(name, r) -> str:
    return (f"{name:22s} n {r['n']:5d} sig/d {r['signals_per_day']:4.1f} early {100*r['early']:4.0f}% (expo {100*r['exposure']:3.0f}%) "
            f"capt {100*r['captured']:4.0f}% in-trend {100*r.get('entry_in_trend', 0):3.0f}% | net {100*r['mean_net']:+5.2f}% "
            f"[{100*r['mean_net_lo95']:+5.2f}, {100*r['mean_net_hi95']:+5.2f}] med {100*r.get('median_net', 0):+5.2f}% win "
            f"{100*r.get('win', 0):2.0f}% hold {r.get('hold_days_median', 0):4.1f}d | excess {100*r['mean_excess']:+5.2f}% t {r['t_excess']:+5.2f}")


def save(root: Path, name: str, obj: dict) -> None:
    fp = root / ".runtime" / "backtests" / name
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("saved", fp)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else ""
    if cmd not in ("panel", "train", "test"):
        print(__doc__)
        return 0
    t0, root = time.time(), data_root()
    p = cached_panel(root, "wl", watchlist(root))
    print(f"panel {p.C.shape} {M.month_of(p.ts[0])}..{M.month_of(p.ts[-1])} ({time.time()-t0:.0f}s)", flush=True)
    if cmd == "panel":
        return 0
    q, start = cut(p, *(TRAIN if cmd == "train" else TEST))
    sig = M.sigma_daily(q)
    sc = Scorer(q, sig, start)
    g = np.array([x["g"] for x in sc.trends])
    d = np.array([(x["t1"] - x["t0"]) / M.BPD for x in sc.trends])
    info = {"n": len(g), "per_coin_year": len(g) / sc.coin_days * 365, "gain_median": float(np.expm1(np.median(g))),
            "days_median": float(np.median(d)), "coin_days": sc.coin_days}
    print("uptrends", {k: round(v, 2) for k, v in info.items()}, flush=True)
    if cmd == "train":
        res = run_grid(q, sig, start, sc, candidates())
        w = select(res)
        for k in sorted(res, key=lambda k: -res[k]["t_excess"])[:15]:
            print(("* " if k == w else "  ") + ("E " if eligible(res[k]) else "- ") + line(k, res[k]))
        print("eligible", sum(eligible(r) for r in res.values()), "of", len(res), "| winner", w, f"({time.time()-t0:.0f}s)", flush=True)
        ok, checks = False, {}
        if w:
            with_delay(res[w], q, sig, start, sc, by_name(w))
            ok, checks = admitted(res[w])
            r = res[w]
            print(f"delay control: excess {100*r['mean_excess']:+.3f}% vs median {100*r['delay_median']:+.3f}% p95 {100*r['delay_p95']:+.3f}%")
            print("by year net ", {y: f"{100*v:+.2f}% (n {r['n_by_year'][y]})" for y, v in r["net_by_year"].items()})
            print("by year excess", {y: f"{100*v:+.2f}%" for y, v in r["excess_by_year"].items()})
            print("admitted", ok, checks)
        save(root, "MDT_TRAIN.json", {"spec": SPEC, "window": TRAIN, "cost": COST, "uptrends": info, "winner": w, "admitted": ok,
                                      "checks": checks, "candidates": res, "minutes": round((time.time() - t0) / 60, 1)})
        return 0
    tr = json.loads((root / ".runtime" / "backtests" / "MDT_TRAIN.json").read_text(encoding="utf-8"))
    open_test(root / ".runtime" / "backtests" / "MDT_TEST_OPENED.json", {"winner": tr["winner"], "admitted": tr["admitted"], "spec": SPEC})
    c = by_name(tr["winner"])
    r = with_delay(run_grid(q, sig, start, sc, [c])[c.name], q, sig, start, sc, c)
    v = verdict(r)
    print(line(c.name, r))
    print(f"delay control: excess {100*r['mean_excess']:+.3f}% vs median {100*r['delay_median']:+.3f}% p95 {100*r['delay_p95']:+.3f}%")
    print("by year net ", {y: f"{100*x:+.2f}% (n {r['n_by_year'][y]})" for y, x in r["net_by_year"].items()})
    print("VERDICT", v)
    save(root, "MDT_TEST.json", {"spec": SPEC, "window": TEST, "cost": COST, "uptrends": info, "winner": c.name, "result": r, "verdict": v})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
