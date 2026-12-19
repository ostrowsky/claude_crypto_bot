"""LH -- past positions of public accounts rebuilt from their fills, and one look (leader-positions-history-lh-1219-spec.md).
Public info requests only: no key, no order.

  profits   profit history of every pool account          -> runtime/leader_history/profits.jsonl   (resumable)
  fills     fills + current positions of the candidates   -> runtime/leader_history/fills.jsonl     (resumable)
  check     coverage and agreement with an LP snapshot; no outcome
  look      once -> docs/audit/results/LH_LOOK.json
"""
from __future__ import annotations

import bisect
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import leader_positions as LP     # noqa: E402
import n_common as N              # noqa: E402

RUNTIME = Path(r"D:\Projects\claude_crypto_bot\trader\runtime")
DIR = RUNTIME / "leader_history"
BOARD = RUNTIME / "leaders_1218" / "hl.json"
PRICES = RUNTIME / "history"
RESULT = HERE.parent / "docs" / "audit" / "results" / "LH_LOOK.json"
MONTHS = [f"2025-{m:02d}" for m in range(7, 13)] + [f"2026-{m:02d}" for m in range(1, 11)]
HOUR, DAY = LP.HOUR, LP.DAY
POOL_VLM, POOL_PNL, STALE = 1e8, 1e6, 45 * DAY
TOP, BOTTOM, N_WIN, N_LOSE, MIN_WIN, MIN_LOSE = 200, 120, 200, 120, 30, 15
HOLDERS = 3                                                # spec §3a, changed before any outcome
WEIGHT_PER_MIN = 850


def month_ms(m: str) -> int:
    return int(datetime(int(m[:4]), int(m[5:7]), 1, tzinfo=timezone.utc).timestamp() * 1000)


def month_end(m: str) -> int:
    y, k = int(m[:4]), int(m[5:7])
    return month_ms(f"{y + k // 12}-{k % 12 + 1:02d}")


# ------------------------------------------------------------------ requests
_lock, _next = threading.Lock(), [0.0]


def http(body: dict):
    w = {"portfolio": 20, "userFillsByTime": 120, "clearinghouseState": 2}[body["type"]]
    for k in range(6):
        with _lock:
            at = max(time.time(), _next[0])
            _next[0] = at + w * 60 / WEIGHT_PER_MIN
        time.sleep(max(0.0, at - time.time()))
        try:
            r = urllib.request.Request(LP.URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=40) as f:
                return json.loads(f.read())
        except Exception:                                           # noqa: BLE001
            if k == 5:
                raise
            time.sleep(10 * (k + 1))


def read_store(f) -> dict:
    out = {}
    if Path(f).exists():
        with open(f, encoding="utf-8") as h:
            for line in h:
                try:
                    r = json.loads(line)
                    out[r["k"]] = r["v"]
                except (ValueError, KeyError):                      # a cut line is asked again
                    continue
    return out


def fill_store(f, keys, get, threads: int = 4) -> int:
    f = Path(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    have, bad = read_store(f), 0
    todo = [k for k in keys if k not in have]
    with f.open("a", encoding="utf-8") as h, ThreadPoolExecutor(threads) as ex:
        h.write("\n")
        for i, (k, v) in enumerate(zip(todo, ex.map(lambda u: _safe(get, u), todo))):
            if v is None:
                bad += 1
                continue
            h.write(json.dumps({"k": k, "v": v}, separators=(",", ":")) + "\n")
            h.flush()
            if i % 250 == 0:
                print(time.strftime("%H:%M"), i, "of", len(todo), "failed", bad, flush=True)
    return bad


def _safe(get, u):
    try:
        return get(u)
    except Exception:                                               # noqa: BLE001 -- counted by the caller
        return None


def profit(u: str, api=http):
    h = dict(api({"type": "portfolio", "user": u}))["allTime"]["pnlHistory"]
    return [[int(t), float(v)] for t, v in h]


def download(u: str, api=http, now: int | None = None, max_pages: int = 20) -> dict:
    now = int(time.time() * 1000) if now is None else now
    t, first, fills, complete = 0, None, {}, False
    for _ in range(max_pages):
        page = api({"type": "userFillsByTime", "user": u, "startTime": t, "endTime": now, "aggregateByTime": True})
        if not page:
            complete = True
            break
        first = page[0]["time"] if first is None else first
        if first > month_ms(MONTHS[-1]):                                    # too fast an account: covered in no month
            break
        for x in page:
            c = x["coin"]
            if not (c.startswith(("@", "#")) or ":" in c or "/" in c):      # main perp dex only
                fills.setdefault(c, []).append([x["time"], float(x["startPosition"]), float(x["px"])])
        t = max(x["time"] for x in page) + 1
    s = api({"type": "clearinghouseState", "user": u})
    return {"first": first, "complete": complete, "fills": fills,
            "now": {p["position"]["coin"]: float(p["position"]["szi"]) for p in s["assetPositions"]}}


# ------------------------------------------------------------------ rebuild
def position_at(a: dict, t: int) -> dict:
    out = {}
    for c in set(a["fills"]) | set(a["now"]):
        f = a["fills"].get(c, [])
        i = bisect.bisect_right(f, t, key=lambda x: x[0])
        p = f[i][1] if i < len(f) else a["now"].get(c, 0.0)
        if p:
            out[c] = p
    return out


def covered(a, t: int) -> bool:
    return bool(a and a["complete"] and a["first"] is not None and a["first"] <= t)


def ranked(P: dict, t: int) -> tuple:
    v = {}
    for u, h in P.items():
        past = [x for x in h if x[0] < t]
        if past and past[-1][0] >= t - STALE:
            v[u] = past[-1][1]
    s = sorted(v, key=lambda u: (-v[u], u))
    return [u for u in s if v[u] > 0][:TOP], [u for u in s[::-1] if v[u] < 0][:BOTTOM]


def cohorts(P: dict, A: dict, months=MONTHS) -> dict:
    out = {}
    for m in months:
        t = month_ms(m)
        w, l = ([u for u in g if covered(A.get(u), t)] for g in ranked(P, t))
        if len(w) >= MIN_WIN and len(l) >= MIN_LOSE:
            out[m] = {"winners": w[:N_WIN], "losers": l[:N_LOSE]}
    return out


class Prices:
    """Open of the 15m spot bar that starts at t; None when there is none."""
    def __init__(self):
        self.z = {}

    def __call__(self, s: str, t: int):
        if s not in self.z:
            f = PRICES / f"{s}_15m.npz"
            self.z[s] = None
            if f.exists():
                with np.load(f) as z:
                    self.z[s] = (z["t"], z["o"])
        b = self.z[s]
        if b is None:
            return None
        i = int(np.searchsorted(b[0], t))
        return float(b[1][i]) if i < len(b[0]) and b[0][i] == t else None


def mapping(accounts, price) -> dict:
    """Perp coin -> Binance spot pair, only when fill prices agree with it within 3%."""
    q = {}
    for a in accounts:
        for c, f in a["fills"].items():
            q.setdefault(c, []).extend([x[0], x[2]] for x in f[::max(1, len(f) // 20)])
    out = {}
    for c, f in q.items():
        if ":" in c:
            continue
        k = c.startswith("k") and c[1:].isupper()
        s, scale = (c[1:] if k else c) + "USDT", 1000.0 if k else 1.0
        r = []
        for t, p in f[::max(1, len(f) // 300)]:
            b = price(s, t // 900_000 * 900_000)
            if b:
                r.append(p / (b * scale))
        if r and abs(float(np.median(r)) - 1) <= 0.03:
            out[c] = s
    return out


# ------------------------------------------------------------------ the look
def snapshots(A: dict, coh: dict, price, names: dict, t0: int, t1: int) -> list:
    out = []
    for t in range(t0, t1, DAY):
        acc = {u: [0.0, [[names[c], p] for c, p in position_at(A[u], t).items() if c in names]]
               for u in coh["winners"] + coh["losers"]}
        out.append({"hour": t, "acc": acc, "px": {}})
    for t in range(t0 + HOUR, t1 + DAY, DAY):
        px = {s: price(s, t) for s in set(names.values())}
        out.append({"hour": t, "acc": {}, "px": {s: [p] for s, p in px.items() if p}})
    return out


def _resid_ic(s: dict, coh: dict, a: dict, b: dict, price) -> float | None:
    sc = LP.scores(s, coh, HOLDERS)
    rows = []
    for c, (l, k) in sc.items():
        if c in a["px"] and c in b["px"]:
            p0 = price(c, s["hour"] - 7 * DAY)
            p1 = price(c, s["hour"])
            if p0 and p1:
                rows.append((l - k, p1 / p0 - 1, b["px"][c][0] / a["px"][c][0] - 1))
    if len(rows) < LP.MIN_COINS:
        return None
    x, m, r = (LP._ranks([q[j] for q in rows]) for j in range(3))
    if m.std() == 0:
        return LP.spearman(x, r)
    fit = lambda y: y - np.polyval(np.polyfit(m, y, 1), m)          # noqa: E731
    x, r = fit(x), fit(r)
    return None if x.std() < 1e-9 or r.std() < 1e-9 else float(np.corrcoef(x, r)[0, 1])


def evaluate(A: dict, coh: dict, price, names: dict, need: int = LP.MIN_DAYS) -> dict:
    rows = []
    for m in sorted(coh):
        sn = snapshots(A, coh[m], price, names, month_ms(m), month_end(m))
        by = {s["hour"]: s for s in sn}
        for d in LP.days(sn, coh[m], HOLDERS):
            t = d["day"]
            rows.append({**d, "month": m, "ic_resid": _resid_ic(by[t], coh[m], by[t + HOUR], by[t + DAY + HOUR], price)})
    q = {k: N.ci([v[k] for v in rows if v[k] is not None], block=LP.BLOCK) for k in ("ic", "ic_L", "ic_K", "ic_resid", "net")}
    h = len(rows) // 2
    q["ic_half1"], q["ic_half2"] = (N.ci([v["ic"] for v in x], block=LP.BLOCK) for x in (rows[:h], rows[h:]))
    lo, hi = q["ic"]["lo"], q["ic"]["hi"]
    v = ("TOO_FEW" if len(rows) < need or lo is None else "PROMISING" if lo > 0 and q["net"]["lo"] > 0 else "SIGNAL_ONLY" if lo > 0
         else "NOT_CONFIRMED" if hi < LP.TARGET_IC else "INCONCLUSIVE")
    return {"verdict": v, "days": len(rows), "coins_median": float(np.median([r["n"] for r in rows])) if rows else 0,
            "ic_sd": float(np.std([r["ic"] for r in rows])) if rows else None, **q,
            "months": {m: [sum(r["month"] == m for r in rows), round(float(np.mean([r["ic"] for r in rows if r["month"] == m] or [0])), 4)]
                       for m in sorted(coh)}}


def save_once(f, r: dict) -> None:
    if Path(f).exists():
        raise RuntimeError(f"the look was already made: {f}")
    Path(f).write_text(json.dumps(r, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ commands
def pool() -> list:
    rows = json.loads(BOARD.read_text(encoding="utf-8"))["leaderboardRows"]
    out = []
    for r in rows:
        w = dict(r["windowPerformances"])["allTime"]
        if float(w["vlm"]) >= POOL_VLM or abs(float(w["pnl"])) >= POOL_PNL:
            out.append(r["ethAddress"])
    return sorted(out)


def _data():
    P, A = read_store(DIR / "profits.jsonl"), read_store(DIR / "fills.jsonl")
    for a in A.values():
        for f in a["fills"].values():
            f.sort(key=lambda x: x[0])
    return P, A


def check(P, A, price) -> dict:
    coh = cohorts(P, A)
    names = mapping(A.values(), price)
    S = LP.load(LP.DIR if LP.DIR.exists() else RUNTIME / "leader_positions")
    same = tot = 0
    for s in S[:1]:
        for u, v in s["acc"].items():
            if v and covered(A.get(u), s["at"]):
                now = position_at(A[u], s["at"])
                was = {p[0]: p[1] for p in v[1]}
                tot += len(set(now) | set(was))
                same += sum(now.get(c, 0) * was.get(c, 0) > 0 for c in set(now) | set(was))
    return {"profits": len(P), "fills": len(A), "complete": sum(a["complete"] for a in A.values()), "mapped": len(names),
            "cohorts": {m: [len(c["winners"]), len(c["losers"])] for m, c in coh.items()}, "agree": [same, tot]}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["profits"]:
        print("failed", fill_store(DIR / "profits.jsonl", pool(), profit))
    elif argv == ["fills"]:
        P = read_store(DIR / "profits.jsonl")
        need = sorted({u for m in MONTHS for g in ranked(P, month_ms(m)) for u in g})
        print("candidates", len(need), flush=True)
        print("failed", fill_store(DIR / "fills.jsonl", need, download))
    elif argv == ["check"]:
        print(json.dumps(check(*_data(), Prices())))
    elif argv == ["look"]:
        import provenance
        provenance.require_clean()
        if RESULT.exists():
            raise RuntimeError("the look was already made")
        P, A = _data()
        price = Prices()
        c = check(P, A, price)
        if not c["agree"][1] or c["agree"][0] < 0.95 * c["agree"][1]:
            raise RuntimeError(f"rebuilt positions disagree with the LP snapshot: {c['agree']}")
        r = {**evaluate(A, cohorts(P, A), price, mapping(A.values(), price)), "check": c, "code": provenance.code_state()}
        save_once(RESULT, r)
        print(json.dumps({k: v for k, v in r.items() if k != "code"}, indent=1))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
