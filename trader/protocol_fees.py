"""Protocol fees (DefiLlama): coverage, rewritten history and power, no returns (protocol-fees-feasibility-1222-spec.md). Research only.

  (from trader/) ../pyembed/python.exe -u protocol_fees.py fetch | bars | run
Public GET only (api.llama.fi, coins.llama.fi, web.archive.org), no key, no order. Store: runtime/protocol_fees/ of the main checkout.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p6_core as P               # noqa: E402
import p6_null as U               # noqa: E402

DAY = 86_400_000
LO, HI, END = "2023-01-01", "2025-11-01", "2026-01-01"
HOSTS = ("https://api.llama.fi/", "https://coins.llama.fi/", "https://web.archive.org/")
LIMITS = {"coins": 60, "per_week": 40., "top_third_kept": .80, "rank_correlation": .85, "present_then": .70, "detectable_pp": 1.}


# ------------------------------------------------------------------ pure parts
def growth(h: dict, day: int) -> float:
    """h = {day number: fees}; the 30 full days before `day`, all present."""
    v = [h.get(k) for k in range(day - 30, day)]
    if None in v:
        return float("nan")
    a, b = sum(v[-7:]) / 7, sum(v) / 30
    return math.log(a / b) if a > 0 and b > 0 else float("nan")


def base(sym: str) -> tuple:
    b = sym[:-4]
    for p, m in (("1000", 1e3), ("1M", 1e6)):
        if b.startswith(p) and len(b) > len(p) + 1:
            return b[len(p):], m
    return b, 1


def source(p: dict) -> str:
    """Name of a fee source that holds over the years: chains were renumbered and their old numbers equal protocol numbers."""
    return "chain:" + p["name"].lower() if p.get("protocolType") == "chain" else "protocol:" + str(p.get("defillamaId"))


def tokens(fees, parents, protocols, chains) -> dict:
    """{token id: symbol, ids of its fee sources, slugs}."""
    par = {p["id"]: p for p in parents}
    one = {str(p["id"]): p for p in protocols}
    ch = {c["name"]: {"gecko_id": c.get("gecko_id"), "symbol": c.get("tokenSymbol")} for c in chains}
    out = {}
    for f in fees:
        q = ch.get(f["name"]) if f.get("protocolType") == "chain" else par.get(f["parentProtocol"]) if f.get("parentProtocol") else one.get(str(f["defillamaId"]))
        if not q or not q.get("gecko_id") or not q.get("symbol"):
            continue
        t = out.setdefault(q["gecko_id"], {"symbol": q["symbol"].upper(), "ids": [], "slugs": []})
        t["ids"].append(str(f["defillamaId"]))
        t["slugs"].append(f["slug"])
    return out


def _rank(x) -> np.ndarray:
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


def _top(x) -> np.ndarray:
    return _rank(x) >= len(x) - len(x) // 3


def revision(hist: dict, snaps: list) -> dict:
    """hist = {coin: {day: fees}}; snaps = [(day, {coin: (7-day sum, 30-day sum)})] as published on that day."""
    def pairs(day, s, shift):
        now = {c: growth(h, day - shift) for c, h in hist.items()}
        now = {c: v for c, v in now.items() if v == v}
        both = [c for c in now if c in s and s[c][0] > 0 and s[c][1] > 0]
        return now, np.array([math.log(s[c][0] / 7 / (s[c][1] / 30)) for c in both]), np.array([now[c] for c in both])
    gap = []
    for k in range(3):
        z = [pairs(d, s, k) for d, s in snaps]
        gap.append(float(np.median(np.abs(np.concatenate([a - b for _, a, b in z])))))
    shift = int(np.argmin(gap))
    kept = tops = have = seen = 0
    rho, per = [], []
    for d, s in snaps:
        now, a, b = pairs(d, s, shift)
        have, seen = have + len(now), seen + sum(c in s for c in now)
        if len(a) < 6:
            continue
        t = _top(a)
        k = int((t & _top(b)).sum())
        kept, tops = kept + k, tops + int(t.sum())
        rho.append(float(np.corrcoef(_rank(a), _rank(b))[0, 1]))
        per.append([str(np.datetime64(d, "D")), len(now), len(a), round(k / t.sum(), 2), round(rho[-1], 2)])
    return {"shift": shift, "median_gap_by_shift": gap, "snapshots": len(rho), "top_third_kept": kept / tops, "rank_correlation": float(np.median(rho)),
            "present_then": seen / have, "per_snapshot": per}


def verdict(cov: dict, rev: dict, pw: dict) -> dict:
    c = {k: cov[k] >= LIMITS[k] for k in ("coins", "per_week")}
    c.update({k: rev[k] >= LIMITS[k] for k in ("top_third_kept", "rank_correlation", "present_then")})
    c.update({k: pw[k] <= LIMITS["detectable_pp"] for k in ("selected_pp", "selected_minus_rest_pp")})
    return {"checks": c, "verdict": "GO" if all(c.values()) else "STOP"}


# ------------------------------------------------------------------ data
def store() -> Path:
    import experiment_p6_newdata as E
    d = E.DATA / "protocol_fees"
    (d / "hist").mkdir(parents=True, exist_ok=True)
    (d / "snap").mkdir(exist_ok=True)
    return d


def unpack(raw: bytes) -> bytes:
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def get(url: str, tries: int = 5, wait: float = 3.):
    if not url.startswith(HOSTS):
        raise ValueError(url)
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60) as r:
                return unpack(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
        except (OSError, TimeoutError):
            pass
        time.sleep(wait * 2 ** k)
    raise OSError(f"no answer after {tries} tries: {url}")


def _saved(f: Path, url: str, ok, **k):
    """JSON of a file, downloaded once; an answer that is not the expected JSON is never stored."""
    if not f.exists():
        raw = get(url, **k)
        d = None if raw is None else json.loads(raw)
        if d is None or not ok(d):
            print("refused", url[:110], None if raw is None else raw[:80], flush=True)
            return None
        f.write_bytes(raw)
    return json.loads(f.read_text(encoding="utf-8"))


def _last(sym):
    import experiment_p6_newdata as E
    b = E.own_bars(sym)
    return (sym, int(b["t"][-1]) + P.BAR_MS, float(b["c"][-1])) if len(b["t"]) else (sym, 0, 0.)


def coins(d: Path, log=print) -> dict:
    """{pair: token id, ids, slugs}, namesakes excluded by price."""
    import experiment_p6_newdata as E
    f = d / "coins.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    q = "?excludeTotalDataChart=true&excludeTotalDataChartBreakdown=true"
    api = HOSTS[0]
    fees = _saved(d / "fees.json", api + "overview/fees" + q, lambda x: "protocols" in x)["protocols"]
    lite = _saved(d / "lite.json", api + "lite/protocols2", lambda x: "parentProtocols" in x)
    pro = _saved(d / "protocols.json", api + "protocols", lambda x: len(x) > 1000)
    ch = _saved(d / "chains.json", api + "v2/chains", lambda x: len(x) > 100)
    tok, by = tokens(fees, lite["parentProtocols"], pro, ch), {}
    for g, t in tok.items():
        by.setdefault(t["symbol"], []).append(g)
    with Pool(6) as p:
        last = p.map(_last, E.own_pairs(), 8)
    want = {}
    for sym, t, c in last:
        b, m = base(sym)
        for name, k in {(b, m), (sym[:-4], 1)}:
            for g in by.get(name, []) if t else []:
                want.setdefault(t // 1000, []).append((sym, g, c / k))
    out, bad = {}, []
    for ts, z in sorted(want.items()):
        ids = ",".join(sorted({"coingecko:" + g for _, g, _ in z}))
        px = json.loads(get(f"{HOSTS[1]}prices/historical/{ts}/{ids}?searchWidth=12h"))["coins"]
        for sym, g, c in z:
            p = px.get("coingecko:" + g, {}).get("price")
            if p and abs(c / p - 1) <= .1:
                out[sym] = {"token": g, "ids": tok[g]["ids"], "slugs": tok[g]["slugs"]}
            else:
                bad.append([sym, g, c, p])
    log("coins", len(out), "refused by price", len(bad), bad[:12])
    f.write_text(json.dumps(out), encoding="utf-8")
    (d / "refused.json").write_text(json.dumps(bad), encoding="utf-8")
    return out


def _cdx(d: Path) -> list:
    """[(time, url)] of the full fee snapshots, at least 7 days apart."""
    f = d / "cdx.txt"
    if not f.exists():
        raw = get(HOSTS[2] + "cdx/search/cdx?url=api.llama.fi/overview/fees&matchType=prefix&output=txt&filter=statuscode:200&fl=timestamp,original&limit=5000")
        f.write_bytes(raw)
    z = sorted(l.split()[:2] for l in f.read_text(encoding="utf-8").splitlines() if l.strip())
    out, last = [], None
    for t, u in z:
        day = np.datetime64(f"{t[:4]}-{t[4:6]}-{t[6:8]}", "D").astype(int)
        if re.match(r"^https?://api\.llama\.fi/overview/fees/?(\?|$)", u) and ("dataType=" not in u or "dataType=dailyFees" in u) and (last is None or day - last >= 7):
            out.append((t, u))
            last = day
    return out


def fetch(log=print) -> None:
    d = store()
    c = coins(d, log)
    slugs = sorted({s for v in c.values() for s in v["slugs"]})
    q = "?dataType=dailyFees"

    def one(s):
        return _saved(d / "hist" / f"{s}.json", f"{HOSTS[0]}summary/fees/{s}{q}", lambda x: "totalDataChart" in x) is not None

    def old(z):
        try:
            return _saved(d / "snap" / f"{z[0]}.json", f"{HOSTS[2]}web/{z[0]}id_/{z[1]}", lambda x: "protocols" in x, wait=8.) is not None
        except (OSError, ValueError) as e:
            log("snapshot", z[0], type(e).__name__)
            return False
    snaps = _cdx(d)
    with ThreadPoolExecutor(6) as a, ThreadPoolExecutor(2) as b:
        x, y = a.map(one, slugs), b.map(old, snaps)
        log("histories", sum(x), "of", len(slugs), "snapshots", sum(y), "of", len(snaps))


def histories(d: Path, c: dict) -> dict:
    """{pair: {day: fees}}, all sources of the token summed. A day counts when at least one source reports it."""
    out = {}
    for sym, v in c.items():
        h = {}
        for s in v["slugs"]:
            f = d / "hist" / f"{s}.json"
            if f.exists():
                for t, x in json.loads(f.read_text(encoding="utf-8")).get("totalDataChart") or []:
                    h[int(t) // 86_400] = h.get(int(t) // 86_400, 0.) + float(x or 0)
        if h:
            out[sym] = h
    return out


def snapshots(d: Path, c: dict) -> list:
    now = {str(p["defillamaId"]): source(p) for p in json.loads((d / "fees.json").read_text(encoding="utf-8"))["protocols"]}
    out, own = [], {now[i]: s for s, v in c.items() for i in v["ids"]}
    for f in sorted((d / "snap").glob("*.json")):
        s = {}
        for p in json.loads(f.read_text(encoding="utf-8"))["protocols"]:
            k = own.get(source(p))
            if k and p.get("total7d") is not None and p.get("total30d") is not None:
                a, b = s.get(k, (0., 0.))
                s[k] = (a + float(p["total7d"]), b + float(p["total30d"]))
        t = f.stem
        if s:
            out.append((int(np.datetime64(f"{t[:4]}-{t[4:6]}-{t[6:8]}", "D").astype(int)), s))
    return out


# ------------------------------------------------------------------ power: trades of ordinary bars, the third is random
def _coin(sym):
    import experiment_p6_newdata as E
    lo, hi, end = (E.ms(x) for x in (LO, HI, END))
    b = E.own_bars(sym)
    if len(b["t"]):
        k = b["t"] < end
        b = {x: y[k] for x, y in b.items()}
    if not len(b["t"]):
        return b["t"], np.zeros(0), None
    seg = [g for g in P.split(b) if g["t"][-1] >= lo and len(g["t"]) >= P.SD_DAYS * P.BPD + P.BPD]
    z = [q for q in (U.rows(sym, g, lo, hi, live=False) for g in seg) if len(q["t"])]
    return b["t"], b["o"], U.join(z) if z else None


def bars(log=print) -> dict:
    """Ordinary bars 2023-01..2025-10 with exit B minus the held market."""
    import experiment_p6_newdata as E
    import p6_depth as D
    f = store() / "bars.npz"
    if not f.exists():
        with Pool(8) as p:
            z = p.map(_coin, E.own_pairs(), 4)
        r = U.join([q[2] for q in z if q[2] is not None])
        m = D.Market({i: (q[0], q[1]) for i, q in enumerate(z) if len(q[0])})
        i0 = m.bar(r["t"])
        r["held"] = r["net"] - 100 * m.held(i0, np.minimum(i0 + r["h"].astype(int), len(m.level) - 1))
        r = {k: v[~r["src"]] for k, v in r.items()}
        np.savez_compressed(f, **r)
    with np.load(f) as z:
        r = {k: z[k] for k in z.files}
    log("bars", len(r["t"]))
    return r


def power(r: dict, hist: dict, draws: int = 20) -> dict:
    import n_common as C
    from experiment_p6_newdata import _diff_ci
    k = np.flatnonzero(np.isin(r["coin"], sorted(hist)))
    k = k[[growth(hist[c], int(t // DAY)) == growth(hist[c], int(t // DAY)) for c, t in zip(r["coin"][k], r["t"][k])]]
    q = {f: np.concatenate([v[k], v]) for f, v in r.items()}
    q["src"] = np.arange(len(q["t"])) < len(k)
    i, nb = U.neighbours(q)
    d, mon = q["held"][i] - np.nanmean(q["held"][nb], 1), P.months(q["t"])[i]
    _, cw = np.unique(np.char.add(q["coin"][i].astype(str), (q["t"][i] // (7 * DAY)).astype(str)), return_inverse=True)
    a, b = [], []
    for s in range(draws):
        x = np.random.default_rng(s).random(cw.max() + 1)[cw] < 1 / 3
        c, e = C.cluster_ci(d[x], mon[x], boot=2000), _diff_ci(d, x, ~x, mon, .05, 2000)
        a.append(c["hi"] - c["lo"])
        b.append(e["hi"] - e["lo"])
    return {"entries": int(len(i)), "coin_weeks": int(cw.max() + 1), "selected_pp": round(2.8 / 3.92 * float(np.mean(a)), 2),
            "selected_minus_rest_pp": round(2.8 / 3.92 * float(np.mean(b)), 2)}


def coverage(r: dict, hist: dict) -> dict:
    live = {(c, int(t // (7 * DAY))) for c, t in zip(r["coin"], r["t"])}
    ok = [(c, w) for c, w in sorted(live) if c in hist and growth(hist[c], 7 * w) == growth(hist[c], 7 * w)]
    w, n = np.unique([x[1] for x in ok], return_counts=True)
    y = (w * 7).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    return {"coins": len({c for c, _ in ok}), "weeks": int(len(w)), "per_week": float(n.sum() / len({x[1] for x in live})),
            "per_week_by_year": {int(u): round(float(n[y == u].mean()), 1) for u in np.unique(y)}}


def main(argv=None) -> int:
    import experiment_p6_newdata as E
    import provenance as PV
    a = (sys.argv[1:] if argv is None else argv)[:1]
    if a == ["fetch"]:
        fetch()
    elif a == ["bars"]:
        bars()
    elif a == ["run"]:
        PV.require_clean()
        d = store()
        c = coins(d)
        hist, r = histories(d, c), bars()
        cov, rev, pw = coverage(r, hist), revision(hist, snapshots(d, c)), power(r, hist)
        out = {"spec": "protocol-fees-feasibility-1222-spec.md", "matched_coins": len(c), "with_history": len(hist), "coverage": cov, "revision": rev, "power": pw,
               **verdict(cov, rev, pw), "provenance": PV.block()}
        (E.RES / "PROTOCOL_FEES_FEASIBILITY.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
