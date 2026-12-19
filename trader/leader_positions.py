"""LP -- hourly record of public Hyperliquid accounts' positions and its single look (leader-positions-lp-1218-spec.md).
Observation only: public info requests, no key, no order.

  step      one snapshot per UTC hour -> runtime/leader_positions/YYYY-MM-DD.jsonl.gz; an unanswered account is null
  readout   only counts until MIN_DAYS counted days, then one look, saved and never repeated
  (from trader/) ../pyembed/python.exe leader_positions.py step        Rollback: trader_config.LEADER_POSITIONS_ENABLED = False
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import trader_config as TC        # noqa: E402

SPEC = "leader-positions-lp-1218-spec.md"
DIR = TC.RUNTIME / "leader_positions"
COHORT = HERE / "leader_cohort.json"
URL = "https://api.hyperliquid.xyz/info"
HOUR = 3_600_000
DAY = 24 * HOUR
MIN_ANSWERED, MIN_HOLDERS, MIN_COINS, MIN_DAYS = 0.9, 5, 20, 200
TARGET_IC, COST, BLOCK = 0.04, 0.0020, 10
REVIEW_MS = int(datetime(2027, 12, 18, tzinfo=timezone.utc).timestamp() * 1000)


class CohortChanged(RuntimeError):
    pass


def cohort() -> dict:
    return json.loads(COHORT.read_text(encoding="utf-8"))


def digest(c: dict) -> str:
    return hashlib.sha256(json.dumps([c["winners"], c["losers"]]).encode()).hexdigest()[:16]


def http(body: dict):
    for k in range(3):
        try:
            time.sleep(0.15)                                        # 160 accounts, weight 2 each, limit 1 200 a minute
            r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=15) as f:
                return json.loads(f.read())
        except Exception:                                           # noqa: BLE001 -- the caller counts the failure
            if k == 2:
                raise
            time.sleep(3 * (k + 1))


# ------------------------------------------------------------------ recorder
def load(d) -> list:
    out = []
    for f in sorted(Path(d).glob("*.jsonl.gz")):
        raw = f.read_bytes()
        while raw:                                                  # one gzip member per snapshot; a cut member is skipped
            z = zlib.decompressobj(31)
            try:
                line = z.decompress(raw)
                if not z.eof:
                    raise ValueError("cut")
                out.append(json.loads(line))
                raw = z.unused_data
            except (zlib.error, ValueError):
                i = raw.find(b"\x1f\x8b\x08", 1)
                raw = raw[i:] if i > 0 else b""
    return sorted(out, key=lambda s: s["hour"])


def _state(d) -> dict:
    f = Path(d) / "state.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def step(d, coh: dict, api=http, now: int | None = None) -> dict:
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    t0, clock = time.time(), now
    now = int(time.time() * 1000) if now is None else now
    hour, st, dg = now // HOUR * HOUR, _state(d), digest(coh)
    if st and st["cohort"] != dg:
        raise CohortChanged(f"{st['cohort']} -> {dg}")
    if st.get("last") == hour:
        return {"status": "ALREADY", "hour": hour}
    acc, errors, users = {}, [], coh["winners"] + coh["losers"]
    for a in users:
        try:
            s = api({"type": "clearinghouseState", "user": a})
            acc[a] = [float(s["marginSummary"]["accountValue"]),
                      [[p["coin"], float(p["szi"]), float(p["positionValue"]), float(p["entryPx"]), p["leverage"]["value"]]
                       for p in (x["position"] for x in s["assetPositions"])]]
        except Exception as e:                                      # noqa: BLE001
            acc[a] = None
            errors.append(repr(e)[:80])
    px = {}
    try:
        meta, ctx = api({"type": "metaAndAssetCtxs"})
        for m, c in zip(meta["universe"], ctx):
            if c.get("markPx") is not None:
                px[m["name"]] = [float(c["markPx"]), float(c.get("funding") or 0), float(c.get("openInterest") or 0)]
    except Exception as e:                                          # noqa: BLE001
        errors.append("prices " + repr(e)[:80])
    ok = sum(v is not None for v in acc.values())
    out = {"hour": hour, "answered": ok, "asked": len(users), "coins": len(px), "errors": errors[:3]}
    end = int(time.time() * 1000) if clock is None else now
    if ok < MIN_ANSWERED * len(users) or not px or end // HOUR * HOUR != hour:
        return {"status": "INCOMPLETE", **out}
    line = {"hour": hour, "at": end, "cohort": dg, "acc": acc, "px": px}
    name = datetime.fromtimestamp(hour / 1000, timezone.utc).strftime("%Y-%m-%d") + ".jsonl.gz"
    with open(d / name, "ab") as f:
        f.write(gzip.compress((json.dumps(line, separators=(",", ":")) + "\n").encode()))
    tmp = d / "state.tmp"
    tmp.write_text(json.dumps({"cohort": dg, "last": hour, "first": st.get("first", hour), "n": st.get("n", 0) + 1}), encoding="utf-8")
    tmp.replace(d / "state.json")
    return {"status": "RECORDED", **out, "sec": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ the look
def scores(s: dict, coh: dict, holders: int = MIN_HOLDERS) -> dict:
    """coin -> (L, K): net share of winners / losers with any position that are long; coins held by >= holders accounts."""
    held, net = {}, []
    for g in ("winners", "losers"):
        pos = [s["acc"][a][1] for a in coh[g] if s["acc"].get(a) and s["acc"][a][1]]
        c = {}
        for p in pos:
            for coin, size, *_ in p:
                c[coin] = c.get(coin, 0) + (size > 0) - (size < 0)
                held[coin] = held.get(coin, 0) + 1
        net.append({k: v / len(pos) for k, v in c.items()})
    return {c: (net[0].get(c, 0.0), net[1].get(c, 0.0)) for c, n in held.items() if n >= holders}


def _ranks(x) -> np.ndarray:
    x = np.asarray(x, float)
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inv]


def spearman(x, y):
    a, b = _ranks(x), _ranks(y)
    return None if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def days(snaps: list, coh: dict, holders: int = MIN_HOLDERS) -> list:
    by, out, prev = {s["hour"]: s for s in snaps}, [], None
    for t in sorted(h for h in by if h % DAY == 0):
        a, b = by.get(t + HOUR), by.get(t + DAY + HOUR)
        if not a or not b:
            continue
        sc = {c: v for c, v in scores(by[t], coh, holders).items() if c in a["px"] and c in b["px"]}
        if len(sc) < MIN_COINS:
            continue
        coins = sorted(sc)
        L, K = (np.array([sc[c][j] for c in coins]) for j in (0, 1))
        r = np.array([b["px"][c][0] / a["px"][c][0] - 1 for c in coins])
        ic = spearman(L - K, r)
        if ic is None:
            continue
        o, n = np.argsort(L - K, kind="stable"), len(coins) // 5
        legs = ({coins[j] for j in o[-n:]}, {coins[j] for j in o[:n]})
        new = 2.0 if prev is None else sum(len(x - y) / n for x, y in zip(legs, prev))
        prev = legs
        out.append({"day": t, "n": len(coins), "ic": ic, "ic_L": spearman(L, r), "ic_K": spearman(K, r),
                    "net": float((r[o[-n:]].mean() - r[o[:n]].mean()) / 2 - COST * new / 2)})
    return out


def readout(snaps: list, coh: dict, d, now: int = 0) -> dict:
    f = Path(d) / "READOUT_LP.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    x = days(snaps, coh)
    if len(x) < MIN_DAYS and now < REVIEW_MS:
        return {"status": "COLLECTING", "days": len(x), "need": MIN_DAYS, "snapshots": len(snaps),
                "last": snaps[-1]["hour"] if snaps else None}
    import n_common as N
    q = {k: N.ci([v[k] for v in x if v[k] is not None], block=BLOCK) for k in ("ic", "ic_L", "ic_K", "net")}
    lo, hi = q["ic"]["lo"], q["ic"]["hi"]
    v = ("TOO_FEW" if lo is None else "PROMISING" if lo > 0 and q["net"]["lo"] > 0 else "SIGNAL_ONLY" if lo > 0
         else "NOT_CONFIRMED" if hi < TARGET_IC else "INCONCLUSIVE")
    r = {"status": "FINAL", "spec": SPEC, "verdict": v, "days": len(x), "from": x[0]["day"] if x else None,
         "to": x[-1]["day"] if x else None, **q}
    f.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["step"]:
        print(__doc__)
        return 0
    if not TC.LEADER_POSITIONS_ENABLED:
        print('{"status": "DISABLED"}')
        return 0
    c = cohort()
    r = step(DIR, c)
    if r["status"] == "RECORDED" and r["hour"] % DAY == HOUR:       # once a day, after the hour that closes a day
        r["readout"] = readout(load(DIR), c, DIR, r["hour"])
    print(json.dumps(r))
    return 1 if r["status"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
