"""P6 forward journal (p6-new-data-1218-spec.md section 5). Observation only: public GET, no key, no order.

  run_step    new closed 4h bars of every spot pair -> own append-only store -> signals and exits by the frozen rule
  ledger      hash chain: start, signal (lag, spread, raw stage-3 inputs), exit (time and reason, no return), incident
  look        once, at MIN_N resolved signals and MIN_WEEKS weeks; until then only counts and health are shown
  (from trader/) ../pyembed/python.exe p6_journal.py step        Rollback: trader_config.P6_JOURNAL_ENABLED = False
"""
from __future__ import annotations

import gzip
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402
import p6_depth as D6            # noqa: E402
import p6_null as U              # noqa: E402
import sig01 as S                 # noqa: E402
import trader_config as TC        # noqa: E402

SPEC = "p6-new-data-1218-spec.md"
DIR = TC.RUNTIME / "p6_journal"
FIRST_BARS, LIMIT = 1000, 1000
MIN_N, MIN_WEEKS = 4300, 40
STAGE0_EFFECT = 0.072
POSITION_EFFECT = 3.6                                     # pp, half of the stage-0 effect
REVIEW_MS = int(datetime(2027, 12, 18, tzinfo=timezone.utc).timestamp() * 1000)
GIVE_UP_BARS = 42                                          # a pair silent for a week is no longer asked
COLS = ("t", "o", "h", "l", "c", "q", "tb", "n")
HOST = "https://api.binance.com"
FAPI = "https://fapi.binance.com"


def ledger(d) -> S.Ledger:
    return S.Ledger(Path(d) / "ledger.jsonl")


def load_bars(d, sym: str):
    f = Path(d) / "bars" / (sym + ".npz")
    if not f.exists():
        return None
    with np.load(f) as z:
        return {k: z[k] for k in COLS}


def _save_bars(d, sym, b) -> None:
    f = Path(d) / "bars" / (sym + ".npz")
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **b)
    tmp.replace(f)


def _arrays(rows) -> dict:
    a = np.array(rows, float).reshape(-1, len(COLS))
    return {k: a[:, i].astype(np.int64) if k == "t" else a[:, i] for i, k in enumerate(COLS)}


def update(d, sym: str, rows: list, cur: int):
    """Append closed bars; -> (bars with the running bar reduced to its open, number of revised stored bars)."""
    old = load_bars(d, sym)
    new = _arrays([r for r in rows if r[0] // P.BAR_MS < cur])
    revised = 0
    if old is not None:
        same = np.isin(new["t"], old["t"])
        if same.any():
            i = np.searchsorted(old["t"], new["t"][same])
            revised = int((old["c"][i] != new["c"][same]).sum())
        new = {k: np.r_[old[k], v[new["t"] > old["t"][-1]]] for k, v in new.items()}
    if len(new["t"]) and (old is None or len(new["t"]) > len(old["t"])):
        _save_bars(d, sym, new)
    run = next((r for r in rows if r[0] // P.BAR_MS == cur), None)
    if run is not None:
        new = {k: np.r_[new[k], run[i] if i < 2 else run[1] if i < 5 else 0] for i, (k, v) in enumerate(new.items())}
        new["t"] = new["t"].astype(np.int64)
    return new, revised


def scan(b: dict, since: int) -> list:
    """Signals at or after `since` with their exits: (fill time, open, exit time or None, reason, the same two for exit B)."""
    out = []
    for g in P.split({k: b[k] for k in ("t",) + P.FIELDS}):
        if g["t"][-1] < since or len(g["t"]) < P.SD_DAYS * P.BPD + P.BPD:
            continue
        s = P.prepare(g)
        for e in P.entries(s)["signal"]:
            if g["t"][e] >= since:
                x = [(int(g["t"][r["x"]]) if r["x"] > 0 else None, r["why"]) for r in (P.exit_from(s, e), D6.exit_b(s, e))]
                out.append((int(g["t"][e]), float(g["o"][e]), *x[0], *x[1]))
    return out


def resolved(b: dict, times: list, now: int) -> int:
    """How many signals have a known label and are 360 bars old. A count only, the labels themselves are not shown."""
    old = [t for t in times if now - t > P.DRAW_HI * P.BAR_MS]
    if not old:
        return 0
    known = 0
    for g in P.split({k: b[k] for k in ("t",) + P.FIELDS}):
        s = P.prepare(g)
        lab = P.labels(s)
        i = np.searchsorted(g["t"], [t for t in old if g["t"][0] <= t <= g["t"][-1]])
        known += int(((i > lab["first"]) & (i <= lab["known"])).sum())
    return known


def take_look(status: dict, compute, d):
    f = Path(d) / "LOOK_P6.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    if status["resolved"] < MIN_N or status["weeks"] < MIN_WEEKS:
        return None
    r = compute()
    S._write(f, r)
    return r


def compute_look(d, now: int) -> dict:
    rows, bars = ledger(d).rows(), {}
    sig = {(r["sym"], r["t"]) for r in rows if r["kind"] == "signal"}
    for f in (Path(d) / "bars").glob("*.npz"):
        b = load_bars(d, f.stem)
        bars[f.stem] = {k: b[k] for k in ("t",) + P.FIELDS}
    end = max(int(b["t"][-1]) for b in bars.values())
    pool = P.month_pool(bars, end)
    out = [r for s in sorted({s for s, _ in sig}) for r in P.table(s, bars[s], end)
           if (s, r["t"]) in sig and now - r["t"] > P.DRAW_HI * P.BAR_MS]
    P.add_month_control(out, pool)
    week = np.array([r["t"] // (7 * 86_400_000) for r in out])
    m, c = (P.summary(out, cluster=week, block=4, control=k) for k in "mc")
    e = m["early_diff"]
    p = matched(bars, sig, now, end)
    return {"spec": SPEC, "taken": S._iso(now // 1000), "verdict": verdict(e, p["early"]), "month_control": m, "delayed_control": c,
            "same_position_control": p}


def verdict(month: dict, position: dict) -> str:
    """CONFIRMED needs both controls (p6-matched-control-1221-spec.md section 4, fixed before any outcome was seen)."""
    if month["lo"] is None or position["lo"] is None:
        return "INCONCLUSIVE"
    if month["lo"] > 0 and position["lo"] > 0:
        return "CONFIRMED"
    return "NOT_CONFIRMED" if month["hi"] < STAGE0_EFFECT or position["hi"] < POSITION_EFFECT else "INCONCLUSIVE"


def matched(bars: dict, sig: set, now: int, end: int) -> dict:
    """Recorded signals against bars of the same month, turnover, distance from the low, age and volatility; early in pp."""
    lo, hi = min(t for _, t in sig), now - P.DRAW_HI * P.BAR_MS
    r = U.join([U.rows(s, g, lo, hi, live=end - int(g["t"][-1]) < 86_400_000) for s, b in sorted(bars.items()) for g in P.split(b)])
    ok = ~r["src"] | np.array([(s, int(t)) in sig for s, t in zip(r["coin"], r["t"])])
    r = {k: v[ok] for k, v in r.items()}
    i, nb = U.neighbours(r)
    week = r["t"] // (7 * 86_400_000)
    return {"matched": len(i), "balance_sd": U.balance(r, i, nb), **{v: U.compare(r, v, i, nb, cluster=week, block=4) for v in ("early", "full", "net")}}


def run_step(now=None, out_dir=None, fetch=None, universe=None, extras=None, enabled=None) -> dict:
    if not (getattr(TC, "P6_JOURNAL_ENABLED", False) if enabled is None else enabled):
        return {"enabled": False}
    now = int(now or time.time() * 1000)
    d, cur = Path(out_dir or DIR), now // P.BAR_MS
    (d / "bars").mkdir(parents=True, exist_ok=True)
    led, sp, rp = ledger(d), d / "state.json", d / "READOUT_P6.json"
    st = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"done": {}, "rows": 0, "head": "", "pairs": [],
                                                                          "revised": 0, "resolved": {}}
    if not led.verify() or st["head"] != led.head(st["rows"]):
        rep = {"spec": SPEC, "status": "ANOMALY", "anomalies": ["ledger chain is broken, nothing is recorded"], "now": S._iso(now // 1000)}
        S._write(rp, rep)
        return rep
    if all(v >= cur for v in st["done"].values()) and st["done"]:
        return json.loads(rp.read_text(encoding="utf-8"))
    rows = led.rows()
    if not rows:
        led.append({"kind": "start", "ts": now // 1000, "spec": SPEC})
        rows = led.rows()
    start = rows[0]["ts"] * 1000
    try:
        st["pairs"] = sorted(set((universe or _universe(d, now))()))
        err = []
    except Exception as ex:                                 # noqa: BLE001
        err = ["universe: " + repr(ex)[:150]]
    open_ = {r["sym"] for r in rows if r["kind"] == "signal"}
    todo = [s for s in sorted(set(st["pairs"]) | open_) if st["done"].get(s, 0) < cur]
    fetch = fetch or _fetch

    def one(sym):
        old = load_bars(d, sym)
        try:
            return sym, fetch(sym, int(old["t"][-1]) if old is not None and len(old["t"]) else (cur - FIRST_BARS) * P.BAR_MS, LIMIT + 1), None
        except Exception as ex:                             # noqa: BLE001
            return sym, None, repr(ex)[:150]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, todo))
    have = {(r["sym"], r["t"]): r for r in rows if r["kind"] == "signal"}
    done, done_b = ({(r["sym"], r["t"]) for r in rows if r["kind"] == k} for k in ("exit", "exit_b"))
    flagged = {(r["sym"], r["t"]) for r in rows if r["kind"] == "incident" and r["what"] == "signal_vanished"}
    failed = 0
    for sym, raw, e in got:
        if e:
            failed += 1
            err.append(sym + ": " + e)
            continue
        b, rev = update(d, sym, raw, cur)
        if rev:
            st["revised"] += rev
            led.append({"kind": "incident", "what": "revised_bar", "sym": sym, "n": rev, "ts": now // 1000})
        last = int(b["t"][-1]) // P.BAR_MS if len(b["t"]) else 0
        if last < cur - 1 and cur - last < GIVE_UP_BARS:
            continue                                        # the last bar is not served yet: ask again in 30 minutes
        st["done"][sym] = cur
        if not len(b["t"]):
            continue
        since = -(-start // P.BAR_MS) * P.BAR_MS            # only fills after the journal started
        seen = set()
        for t, o, t_exit, why, t_b, why_b in scan(b, since):
            seen.add((sym, t))
            if (sym, t) not in have:
                have[sym, t] = row = {"kind": "signal", "sym": sym, "t": t, "open": o, "lag_sec": (now - t) // 1000,
                                      "inputs": _inputs(d, extras or _extras, sym, t)}
                led.append({**row, "logged_ts": now // 1000})
            if t_exit and (sym, t) not in done:
                done.add((sym, t))
                led.append({"kind": "exit", "sym": sym, "t": t, "t_exit": t_exit, "why": why, "logged_ts": now // 1000})
            if t_b and (sym, t) not in done_b:                 # exit B, p6-own-depth-1220-spec.md section 5
                done_b.add((sym, t))
                led.append({"kind": "exit_b", "sym": sym, "t": t, "t_exit": t_b, "why": why_b, "logged_ts": now // 1000})
        mine = [t for s, t in have if s == sym]
        for t in mine:
            if (sym, t) not in seen and (sym, t) not in flagged:
                led.append({"kind": "incident", "what": "signal_vanished", "sym": sym, "t": t, "ts": now // 1000})
                flagged.add((sym, t))
        st["resolved"][sym] = resolved(b, mine, now)
    rows = led.rows()
    st["rows"], st["head"] = len(rows), led.head(len(rows))
    S._write(sp, st)
    an = []
    if st["revised"]:
        an.append("revised stored bars: %d" % st["revised"])
    if flagged:
        an.append("signals that a replay no longer finds: %d" % len(flagged))
    if failed > .1 * max(len(todo), 1):
        an.append("network: %d of %d pairs failed" % (failed, len(todo)))
    sig = [r for r in rows if r["kind"] == "signal"]
    lag = sorted(r["lag_sec"] for r in sig)
    rep = {"spec": SPEC, "status": "COLLECTING", "started": S._iso(start // 1000), "now": S._iso(now // 1000),
           "bar": S._iso(cur * P.BAR_MS // 1000), "pairs": len(st["pairs"]), "asked": len(todo), "failed": failed, "signals": len(sig),
           "with_inputs": sum(r["inputs"] is not None for r in sig), "open": len(sig) - len(done), "resolved": sum(st["resolved"].values()),
           "need": MIN_N, "weeks": (now - start) // (7 * 86_400_000), "lag_sec_median": lag[len(lag) // 2] if lag else None,
           "lag_sec_max": lag[-1] if lag else None, "anomalies": an}
    if err:
        rep["last_errors"] = err[:3]
    look = take_look(rep, lambda: compute_look(d, now), d)
    if look:
        rep.update(status=look["verdict"], look=look)
    elif now > REVIEW_MS:
        rep["status"] = "TOO_SLOW"
    S._write(rp, rep)
    return rep


# ------------------------------------------------------------------ live wiring
def _inputs(d, extras, sym, t):
    """Raw inputs of stage 3 at the signal, in their own file; a failure never loses the signal."""
    try:
        x = extras(sym, t)
        f = Path(d) / "inputs" / ("%d_%s.json.gz" % (t, sym))
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(gzip.compress(json.dumps(x).encode()))
        return f.name
    except Exception:                                       # noqa: BLE001
        return None


def _fetch(sym, start, limit):
    import exchange_client as EC
    try:
        k = S._client().klines_from(sym, "4h", start, limit=min(limit, 1000), base=HOST)
    except EC.ExchangeError as ex:
        if ex.code == -1121:                                # the pair no longer exists
            return []
        raise
    return [[int(x[0])] + [float(x[i]) for i in (1, 2, 3, 4, 7, 10)] + [int(x[8])] for x in k]


def _universe(d, now):
    import wide_scan as W
    return lambda: [s for s in W.live_universe(Path(d), S._client(), datetime.fromtimestamp(now / 1000, timezone.utc))
                    if s[:-4] not in P.NOT_COINS]


def _get(url: str):
    host = urllib.parse.urlsplit(url).hostname
    if host not in ("api.exchange.coinbase.com", "api.upbit.com"):
        raise ValueError("p6_journal: host not allowed")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}),
                                timeout=15) as r:
        return json.loads(r.read())


_BTC: dict = {}


def _extras(sym, t):
    """Other venues (1h, 31 days), futures (1h, 8 days) and the spread; each part is None when it is not there."""
    base, out = sym[:-4], {"at": int(time.time() * 1000)}

    def part(name, fn):
        try:
            out[name] = fn()
        except Exception as ex:                             # noqa: BLE001
            out[name] = {"error": repr(ex)[:120]}

    def coinbase(b):
        r = []
        for k in range(3):
            a, z = t // 1000 - 300 * 3600 * (k + 1), t // 1000 - 300 * 3600 * k - 1
            r += _get(f"https://api.exchange.coinbase.com/products/{b}-USD/candles?granularity=3600&start={S._iso(a)}&end={S._iso(z)}")
            time.sleep(.15)
        return r

    def upbit(b):
        r = []
        for k in range(4):
            r += _get(f"https://api.upbit.com/v1/candles/minutes/60?market=KRW-{b}&count=200&to={S._iso(t // 1000 - 200 * 3600 * k)}")
            time.sleep(.15)
        return [[x["candle_date_time_utc"], x["trade_price"], x["candle_acc_trade_volume"], x["candle_acc_trade_price"]] for x in r]

    def btc(name, fn):
        if (name, t) not in _BTC:
            _BTC[name, t] = fn("BTC")
        return _BTC[name, t]
    for name, fn in (("coinbase", coinbase), ("upbit", upbit)):
        part(name, lambda: fn(base))
        part(name + "_btc", lambda: btc(name, fn))
    c = S._client()
    for path in ("openInterestHist", "topLongShortPositionRatio", "globalLongShortAccountRatio", "takerlongshortRatio"):
        part(path, lambda: c._request("GET", "/futures/data/" + path, {"symbol": sym, "period": "1h", "limit": 200}, base=FAPI))
    part("funding", lambda: c.funding_rates(sym, t - 8 * 86_400_000, limit=200))
    part("spread_bp", lambda: S._spread(sym))
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["step"]:
        print(__doc__)
        return 0
    t0, r = time.time(), run_step()
    print(json.dumps({k: r.get(k) for k in ("now", "bar", "status", "asked", "failed", "signals", "open", "resolved", "anomalies",
                                            "last_errors")} | {"sec": round(time.time() - t0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
