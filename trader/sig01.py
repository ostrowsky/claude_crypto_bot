"""SIG-01 -- forward shadow of the double Impulse Speed signal (sig01-double-impulse-shadow-1215-spec.md).

  match      both bots' entries -> confirmations by the other bot within 3600 s, 4 h pause per coin (frozen)
  select     liquidity and five matched control coins from bars known at the signal time
  outcome    sustained rise (net > 22 bp on >= 3 of 4 hourly marks incl. the last) of the signal and of the controls
  readout    blind until 200 resolved signals; O'Brien-Fleming looks at 200 / 400 / 800, each frozen once
  run_step   IO: reads both bots' bot_events.jsonl by offset, public 5m klines, writes only runtime/sig01/
Observation only: no key, no order. Rollback: trader_config.SIG01_SHADOW_ENABLED = False.

  (from trader/) ../pyembed/python.exe sig01.py step
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import trader_config as TC        # noqa: E402

SPEC = "sig01-double-impulse-shadow-1215-spec.md"
DIR = TC.RUNTIME / "sig01"
SPEED = "impulse_speed"
WINDOW, PAUSE, SETTLE, WARMUP = 3600, 14400, 60, 6 * 3600
MARKS, COST, STRESS = (12, 24, 36, 48), 22.0, 40.0
N_CTL, MIN_CTL = 5, 3
GRACE = 86400
LOOKS = ((200, 3.96), (400, 2.80), (800, 1.98))
REVIEW_TS = int(datetime(2027, 12, 15, tzinfo=timezone.utc).timestamp())
UNIVERSE_FROM = int(datetime(2026, 4, 1, tzinfo=timezone.utc).timestamp())
HOST = "https://api.binance.com"
MISSING = ("no_price", "no_control_price", "fetch_failed")
STREAMS = {"main": False, "speed_only": True}


# ------------------------------------------------------------------ signal (frozen)
def match(state: dict, rows, speed_only: bool):
    pend, last = dict(state.get("pend", {})), dict(state.get("last", {}))
    out = []
    for ts, sym, bot, mode, tf in rows:
        if speed_only and mode != SPEED:
            continue
        p = pend.get(sym)
        if p and p[1] != bot and ts - p[0] <= WINDOW:
            del pend[sym]
            if ts - last.get(sym, -PAUSE) >= PAUSE:
                last[sym] = ts
                out.append({"ts": ts, "sym": sym, "bots": p[1] + bot, "modes": p[2] + "+" + mode, "ts_first": p[0],
                            "tfs": p[3] + "+" + tf})
        else:
            pend[sym] = [ts, bot, mode, tf]
    return {"pend": pend, "last": last}, out


# ------------------------------------------------------------------ controls and outcome
def select(panel: dict, sym: str, ts: int) -> dict:
    syms, o, v = panel["syms"], panel["o"], panel["v"]
    c = ts // 300 - 1 - panel["t0"]                        # the last bar closed at the signal time
    if sym not in syms or c < 287:
        return {"ok": False, "reason": "illiquid"}
    j = syms.index(sym)
    w, px = v[c - 11:c + 1], o[c - 287:c + 2]
    with np.errstate(invalid="ignore"):
        ok = (w.min(0) >= 1000) & (w.sum(0) >= 60000) & np.isfinite(px).all(0) & np.isfinite(v[c - 287:c + 1]).all(0)
    if not ok[j]:
        return {"ok": False, "reason": "illiquid"}
    k = np.array([i for i in np.flatnonzero(ok) if i != j], dtype=int)
    if len(k) < N_CTL:
        return {"ok": False, "reason": "few_controls"}
    ix = np.r_[k, j]
    px, cl = px[:, ix], o[c + 1, ix]
    lr = np.diff(np.log(px[::3]), axis=0)
    f = np.stack([cl / o[c + 1 - h, ix] - 1 for h in (12, 48, 287)]
                 + [np.sqrt((lr ** 2).sum(0)), np.log1p(v[c - 287:c + 1, ix].sum(0))], 1)
    r = f.argsort(0, kind="stable").argsort(0, kind="stable") / (len(ix) - 1)
    dist = ((r[:-1] - r[-1]) ** 2).sum(1)
    near = np.argsort(dist, kind="stable")[:N_CTL]
    return {"ok": True, "controls": [syms[k[q]] for q in near], "dist": [round(float(dist[q]), 6) for q in near],
            "n_eligible": int(ok.sum()), "turnover_1h": round(float(w[:, j].sum()), 2)}


def outcome(panel: dict, sym: str, controls, ts: int) -> dict:
    i = ts // 300 + 2 - panel["t0"]
    o, v = panel["o"], panel["v"]
    if i + MARKS[-1] >= len(o):
        return {"status": "pending"}

    def rets(s):
        if s not in panel["syms"]:
            return None
        j = panel["syms"].index(s)
        b = [i] + [i + m for m in MARKS]
        if not (np.isfinite(o[b, j]).all() and (v[b, j] > 0).all()):
            return None
        return (o[b[1:], j] / o[i, j] - 1) * 1e4

    def hit(r):
        up = r > COST + 1e-9
        return int(up[-1] and up.sum() >= 3)
    r = rets(sym)
    if r is None:
        return {"status": "no_price"}
    cr = [x for x in map(rets, controls) if x is not None]
    if len(cr) < MIN_CTL:
        return {"status": "no_control_price"}
    j = panel["syms"].index(sym)
    h, ch = hit(r), float(np.mean([hit(x) for x in cr]))
    return {"status": "ok", "hit": h, "control_hit": ch, "d": h - ch, "n_controls": len(cr),
            "entry": float(o[i, j]), "exit": float(o[i + MARKS[-1], j]), "marks_bp": [round(float(x), 4) for x in r],
            "ret_bp": float(r[-1]), "control_bp": float(np.mean([x[-1] for x in cr])),
            "mfe_bp": float((np.nanmax(panel["h"][i:i + MARKS[-1], j]) / o[i, j] - 1) * 1e4),
            "mae_bp": float((np.nanmin(panel["l"][i:i + MARKS[-1], j]) / o[i, j] - 1) * 1e4)}


# ------------------------------------------------------------------ append-only ledger with a hash chain
class Ledger:
    def __init__(self, path):
        self.path = Path(path)

    def _lines(self):
        return self.path.read_bytes().splitlines() if self.path.exists() else []

    def rows(self) -> list:
        return [json.loads(x) for x in self._lines()]

    def append(self, row: dict) -> None:
        L = self._lines()
        prev = hashlib.sha256(L[-1]).hexdigest() if L else ""
        with self.path.open("ab") as f:
            f.write((json.dumps({**row, "prev": prev}, ensure_ascii=False) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def head(self, n: int) -> str:
        """Hash of row n (1-based): the state keeps it, so the last row cannot be changed unnoticed either."""
        L = self._lines()
        return hashlib.sha256(L[n - 1]).hexdigest() if 0 < n <= len(L) else ""

    def verify(self) -> bool:
        prev = ""
        try:
            for x in self._lines():
                if json.loads(x)["prev"] != prev:
                    return False
                prev = hashlib.sha256(x).hexdigest()
        except (ValueError, KeyError):
            return False
        return True


# ------------------------------------------------------------------ readout
def cluster_se(d, g) -> float:
    e = np.asarray(d, float) - np.mean(d)
    _, ix = np.unique(g, return_inverse=True)
    return float(np.sqrt((np.bincount(ix, e) ** 2).sum()) / len(e))


def _ci(x, day, block=7, draws=19999):
    x, day = np.asarray(x, float), np.asarray(day, int)
    day = day - day.min()
    n = int(day.max()) + 1
    s, c = (np.r_[0, np.cumsum(np.tile(a, 2))] for a in (np.bincount(day, x, n), np.bincount(day, minlength=n)))
    b = min(block, n)
    z = np.random.default_rng(27011).integers(n, size=(draws, -(-n // b)))
    with np.errstate(invalid="ignore", divide="ignore"):
        e = (s[z + b] - s[z]).sum(1) / (c[z + b] - c[z]).sum(1)
    return [round(float(q), 4) for q in np.nanpercentile(e, [2.5, 97.5])]


def _stats(out) -> dict:
    day = [x["ts"] // 86400 for x in out]
    r = {"n": len(out), "hit": float(np.mean([x["hit"] for x in out])),
         "control_hit": float(np.mean([x["control_hit"] for x in out])), "mean": float(np.mean([x["d"] for x in out])),
         "ci95_block7": _ci([x["d"] for x in out], day)}
    for nm, v in (("net22_bp", [x["ret_bp"] - COST for x in out]), ("net40_bp", [x["ret_bp"] - STRESS for x in out]),
                  ("vs_control_bp", [x["ret_bp"] - x["control_bp"] for x in out])):
        r[nm] = {"mean": float(np.mean(v)), "ci95_block7": _ci(v, day)}
    return r


def _code_key(row) -> str:
    v = row.get("versions") or {}
    code = {b: {f: h for f, h in x.items() if not f.startswith("ml_")} if isinstance(x, dict) else x for b, x in v.items()}
    return hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()[:10]


def _first_resolved(rows, n: int):
    """The first n outcomes by signal time, or None while an earlier signal is still open."""
    sig = sorted((r for r in rows if r["kind"] == "signal" and r["stream"] == "main"), key=lambda r: (r["ts"], r["id"]))
    out = {r["id"]: r for r in rows if r["kind"] == "outcome"}
    gone = {r["id"] for r in rows if r["kind"] == "excluded"}
    got = []
    for s in sig:
        if s["id"] in out:
            got.append((s, out[s["id"]]))
            if len(got) == n:
                return got
        elif s["id"] not in gone:
            return None
    return None


def readout(rows, looks, now: int, log_age_h: dict):
    looks = list(looks)
    status = "COLLECTING"
    for k, (n, bound) in enumerate(LOOKS):
        if k >= len(looks):
            got = _first_resolved(rows, n)
            if got is None:
                break
            o = [x for _, x in got]
            d, day = [x["d"] for x in o], [x["ts"] // 86400 for x in o]
            se = cluster_se(d, day)
            m = float(np.mean(d))
            z = m / se if se > 0 else float(np.sign(m)) * 99.0
            groups = {}
            for s, x in got:
                groups.setdefault(_code_key(s), []).append(x)
            side = [r for r in rows if r["kind"] == "outcome" and r["stream"] == "speed_only" and r["ts"] <= o[-1]["ts"]]
            verdict = ("CONFIRMED" if z >= bound else "STOP_FUTILE" if n == 400 and m <= 0
                       else "NOT_CONFIRMED" if k == len(LOOKS) - 1 else "CONTINUE")
            looks.append({"bound": bound, "z": z, "se_day_cluster": se, "verdict": verdict, "taken_ts": int(now),
                          "last_signal_ts": o[-1]["ts"], **_stats(o), "speed_only": _stats(side) if side else None,
                          "by_bot_code": {g: _stats(x) for g, x in groups.items() if len(x) >= 20}})
        status = looks[k]["verdict"]
        if status != "CONTINUE":
            break
        status = "COLLECTING"
    main = [r for r in rows if r.get("stream") == "main"]
    n_sig = sum(r["kind"] == "signal" for r in main)
    done = sum(r["kind"] == "outcome" for r in main)
    exc = {}
    for r in main:
        if r["kind"] == "excluded":
            exc[r["reason"]] = exc.get(r["reason"], 0) + 1
    if status == "COLLECTING" and now >= REVIEW_TS and done < LOOKS[1][0]:
        status = "TOO_SLOW"
    an = []
    miss = sum(exc.get(k, 0) for k in MISSING)
    if n_sig >= 30 and miss > .10 * n_sig:
        an.append("missing prices (%s): %d of %d signals" % (" / ".join(MISSING), miss, n_sig))
    an += ["journal of bot %s silent for %.1f h" % (b, a) for b, a in log_age_h.items() if a > 12]
    an += ["journal truncated: %s" % r.get("bot") for r in rows if r["kind"] == "incident" and r["what"] == "log_truncated"]
    start = next((r["ts"] for r in rows if r["kind"] == "start"), None)
    lag = sorted(r.get("observed_lag_sec", 0) for r in main if r["kind"] == "signal")
    rep = {"spec": SPEC, "status": status, "started": _iso(start), "now": _iso(now), "signals": n_sig, "resolved": done,
           "open": n_sig - done - sum(exc.get(k, 0) for k in MISSING if k != "fetch_failed"), "excluded": exc,
           "next_look_at": next((n for n, _ in LOOKS[len(looks):]), None),
           "observed_lag_sec_median": lag[len(lag) // 2] if lag else None, "observed_lag_sec_max": lag[-1] if lag else None,
           "per_day": round(n_sig / max((now - start) / 86400, 1), 2) if start else None, "anomalies": an}
    if looks:
        rep["looks"] = looks
    return rep, looks


def _iso(ts):
    return None if ts is None else datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ journals (read only)
def _entry(raw: bytes, bot: str):
    if b'"entry"' not in raw:
        return None
    try:
        e = json.loads(raw)
        if e.get("event") != "entry" or not str(e.get("sym", "")).endswith("USDT"):
            return None
        return (int(datetime.fromisoformat(e["ts"].replace("Z", "+00:00")).timestamp()), e["sym"], bot,
                e.get("mode") or "other", e.get("tf") or "")
    except (ValueError, KeyError):
        return None


def read_new(path, offset: int, bot: str):
    """Complete lines after `offset` -> (entries, new offset, truncated)."""
    size = os.path.getsize(path)
    trunc = size < offset
    pos = 0 if trunc else offset
    out = []
    with open(path, "rb") as f:
        f.seek(pos)
        for raw in f:
            if not raw.endswith(b"\n"):
                break
            pos += len(raw)
            e = _entry(raw, bot)
            if e:
                out.append(e)
    return out, pos, trunc


# ------------------------------------------------------------------ step
def build_panel(fetch, syms, b0: int, b1: int) -> dict:
    n = b1 - b0 + 1
    p = {"syms": list(syms), "t0": b0, **{k: np.full((n, len(syms)), np.nan) for k in "ohlv"}}
    with ThreadPoolExecutor(4) as ex:
        for j, bars in enumerate(ex.map(lambda s: fetch(s, b0, b1), syms)):
            for t, *x in bars:
                if b0 <= t <= b1:
                    for k, y in zip("ohlv", x):
                        p[k][t - b0, j] = y
    return p


def run_step(now=None, logs=None, out_dir=None, fetch=None, enabled=None, spread=None, versions=None) -> dict:
    enabled = getattr(TC, "SIG01_SHADOW_ENABLED", False) if enabled is None else enabled
    if not enabled:
        return {"enabled": False}
    now = int(now or datetime.now(timezone.utc).timestamp())
    logs = logs or LOGS
    d = Path(out_dir or DIR)
    (d / "panels").mkdir(parents=True, exist_ok=True)
    led, sp = Ledger(d / "ledger.jsonl"), d / "state.json"
    age = {b: (now - os.path.getmtime(p)) / 3600 for b, p in logs.items()}
    st = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None

    def finish(rep):
        _write(d / "READOUT_SIG01.json", rep)
        return rep
    if not led.verify() or (st and st["head"] != led.head(st["rows"])):
        return finish({"spec": SPEC, "status": "ANOMALY", "anomalies": ["ledger chain is broken, nothing is recorded"],
                       "now": _iso(now)})
    if st is None:
        rows, st = led.rows(), {"offset": {b: 0 for b in logs}, "buffer": [], "mark": None, "first": {}, "todo": [],
                                "open": [], "m": {k: {} for k in STREAMS}}
        st["start"] = rows[0]["ts"] if rows else now
        if not rows:
            led.append({"kind": "start", "ts": now, "spec": SPEC, "versions": (versions or _versions)()})
    have = {(r["kind"], r.get("id")) for r in led.rows()}

    def put(row):
        if (row["kind"], row.get("id")) not in have or row["kind"] == "incident":
            led.append({**row, "logged_ts": now})
            have.add((row["kind"], row.get("id")))
    # 1. new entries of both journals
    mark = st["mark"]
    fresh = []
    for b, p in logs.items():
        new, st["offset"][b], trunc = read_new(p, st["offset"][b], b)
        if trunc:
            put({"kind": "incident", "what": "log_truncated", "bot": b, "ts": now})
            new = [e for e in new if e[0] > mark]          # a re-read journal: what is already processed stays processed
        fresh += new
    for e in fresh:
        if e[0] >= UNIVERSE_FROM:
            st["first"][e[1]] = min(e[0], st["first"].get(e[1], e[0]))
    if mark is None:
        fresh = [e for e in fresh if e[0] >= st["start"] - WARMUP]
    late = [e for e in fresh if mark is not None and e[0] <= mark]
    for e in late:
        put({"kind": "incident", "what": "late_event", "bot": e[2], "sym": e[1], "ts": e[0]})
    buf = sorted({tuple(e) for e in st["buffer"]} | set(fresh))
    ready = [e for e in buf if e[0] <= now - SETTLE]
    st["buffer"] = [e for e in buf if e[0] > now - SETTLE]
    st["mark"] = max(now - SETTLE, mark or 0)
    for stream, only in STREAMS.items():
        st["m"][stream], conf = match(st["m"][stream], ready, only)
        st["todo"] += [{"stream": stream, **c} for c in conf if c["modes"] == SPEED + "+" + SPEED and c["ts"] >= st["start"]]
    # 2. controls of the new signals; a network failure leaves them in the queue
    keep, cache, err = [], {}, []
    for c in st["todo"]:
        ts, key = c["ts"], (c["ts"], c["sym"])
        row = {**c, "id": "%s:%s:%d" % (c["stream"], c["sym"], ts), "lag_sec": ts - c["ts_first"],
               "observed_lag_sec": now - ts}
        try:
            if key not in cache:
                b = ts // 300
                syms = sorted(s for s, t in st["first"].items() if t < ts or s == c["sym"])
                p = build_panel(fetch or _fetch, syms, b - 288, b)
                np.savez_compressed(d / "panels" / ("%d_%s.npz" % (ts, c["sym"])), syms=np.array(syms), t0=p["t0"],
                                    o=p["o"], v=p["v"])
                cache[key] = (select(p, c["sym"], ts), _try(spread or _spread, c["sym"]))
        except Exception as ex:                            # noqa: BLE001
            err.append(repr(ex)[:200])
            if now - ts > GRACE:
                put({**row, "kind": "excluded", "reason": "fetch_failed"})
            else:
                keep.append(c)
            continue
        sel, spr = cache[key]
        if not sel["ok"]:
            put({**row, "kind": "excluded", "reason": sel["reason"]})
            continue
        put({**row, "kind": "signal", "controls": sel["controls"], "dist": sel["dist"], "n_eligible": sel["n_eligible"],
             "turnover_1h": sel["turnover_1h"], "spread_bp": spr, "versions": (versions or _versions)()})
        st["open"].append({"id": row["id"], "stream": c["stream"], "sym": c["sym"], "ts": ts, "controls": sel["controls"]})
    st["todo"] = keep
    # 3. outcomes
    keep = []
    for s in st["open"]:
        t = s["ts"] // 300 + 2
        ripe = (t + MARKS[-1] + 1) * 300
        if now < ripe + 30:
            keep.append(s)
            continue
        try:
            p = build_panel(fetch or _fetch, [s["sym"], *s["controls"]], t, t + MARKS[-1])
            o = outcome(p, s["sym"], s["controls"], s["ts"])
        except Exception as ex:                            # noqa: BLE001
            err.append(repr(ex)[:200])
            o = {"status": "no_price"}
        base = {"stream": s["stream"], "id": s["id"], "sym": s["sym"], "ts": s["ts"]}
        if o["status"] == "ok":
            o.pop("status")
            put({"kind": "outcome", **base, **o})
        elif now > ripe + GRACE:
            put({"kind": "excluded", **base, "reason": o["status"]})
        else:
            keep.append(s)
    st["open"] = keep
    rows = led.rows()
    st["rows"], st["head"] = len(rows), led.head(len(rows))
    _write(sp, st)
    lp = d / "looks.json"
    old = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else []
    rep, looks = readout(rows, old, now, age)
    if len(looks) > len(old):
        _write(lp, looks)
    if err:
        rep["last_errors"] = err[:3]
    return finish(rep)


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _try(fn, *a):
    try:
        return fn(*a)
    except Exception:                                      # noqa: BLE001
        return None


# ------------------------------------------------------------------ live wiring
GPT_FILES = Path("D:/Projects/gpt_crypto_bot/files")       # read only
LOGS = {"G": GPT_FILES / "bot_events.jsonl", "C": TC.BOT_EVENTS}
VERSION_FILES = ("config.py", "strategy.py", "monitor.py", "ml_signal_model.json", "ml_candidate_ranker.json")
_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is None:
        import exchange_client as EC
        _CLIENT = EC.ExchangeClient()
    return _CLIENT


def _fetch(sym, b0, b1):
    import exchange_client as EC
    try:
        k = _client().klines_from(sym, "5m", b0 * 300_000, limit=b1 - b0 + 1, base=HOST)
    except EC.ExchangeError as ex:
        if ex.code == -1121:                               # the pair no longer exists: no bars, not a failure
            return []
        raise
    return [(int(x[0]) // 300_000, float(x[1]), float(x[2]), float(x[3]), float(x[7])) for x in k]


def _spread(sym):
    q = _client().book_ticker(sym, base=HOST)
    b, a = float(q["bidPrice"]), float(q["askPrice"])
    return round((a - b) / (a + b) * 2e4, 4)


def _versions() -> dict:
    import provenance as PV
    return {b: {f: (PV.file_digest(Path(root) / f) or "")[:16] for f in VERSION_FILES}
            for b, root in (("G", GPT_FILES), ("C", TC.BOT_FILES))}


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["step"]:
        print(__doc__)
        return 0
    r = run_step()
    print(json.dumps({k: r.get(k) for k in ("now", "status", "signals", "resolved", "excluded", "anomalies", "last_errors")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
