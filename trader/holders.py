"""Pilot: who moves the balances of the largest token holders (holders-pilot-1222-spec.md). Research only.

Transfer events of 30 ERC-20 tokens from public Ethereum nodes (read-only, no key), kept in trader/runtime/holders/ of the main checkout.
  (from trader/) ../pyembed/python.exe -u holders.py fetch | check | codes | run
"""
from __future__ import annotations

import gzip
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
NODES = (("https://rpc.mevblocker.io", 2500), ("https://gateway.tenderly.co/public/mainnet", 1000),
         ("https://ethereum.public.blockpi.network/v1/rpc/public", 2500))                              # the last one is slow
FIRST, LAST, PART = 4_000_000, 16_308_000, 50_000         # blocks, 2017-07 .. 2022-12-31
TOP, HUB_PEERS, HUB_WEEKS, MIN_AGE = 100, 50, 4, 26
SPAN = 1000
BURN = ("00" * 20, "00" * 18 + "dead", "00" * 19 + "01", "dead" + "00" * 16 + "beef")
WEEK = 7 * 86_400


class TooMany(Exception):
    pass


def store() -> Path:
    import experiment_p6_newdata as E
    return E.DATA / "holders"


def pilot() -> dict:
    return json.loads((HERE / "holders_pilot.json").read_text(encoding="utf-8"))["tokens"]


# ------------------------------------------------------------------ download
def call(url: str, method: str, params, timeout: int = 45):
    q = urllib.request.Request(url, json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode(),
                               {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(q, timeout=timeout) as r:
            b = r.read()
            b = gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b
    except urllib.error.HTTPError as e:
        if e.code in (400, 413):
            raise TooMany() from e
        raise
    r = json.loads(b)
    if "result" not in r or r["result"] is None:
        m = str(r.get("error")).lower()
        raise TooMany() if any(w in m for w in ("range", "more than", "too many results", "limit", "size")) and "rate" not in m else OSError(m[:200])
    return r["result"]


def node_of(part: int, attempt: int) -> int:
    """The two fast nodes in turn; the slow one only after four failures."""
    return (part + attempt) % 2 if attempt < 4 else 2


def node_rpc(tokens: list, node: int, ask=None, pause: float = 1.):
    """One range of at most SPAN blocks; a hanging or failing node is replaced by the next one for this request only."""
    ask = ask or (lambda url, q: call(url, "eth_getLogs", [q], 12))

    def rpc(lo, hi):
        if hi - lo + 1 > SPAN:
            raise TooMany()
        for k in range(6):
            try:
                return ask(NODES[node_of(node, k)][0], {"fromBlock": hex(lo), "toBlock": hex(hi), "address": tokens, "topics": [TOPIC]})
            except OSError:
                if k == 5:
                    raise
                time.sleep(pause * k)
    return rpc


def logs(lo: int, hi: int, rpc) -> list:
    if hi - lo + 1 > SPAN:
        return [x for b in range(lo, hi + 1, SPAN) for x in logs(b, min(b + SPAN - 1, hi), rpc)]
    try:
        return rpc(lo, hi)
    except TooMany:
        if hi == lo:
            raise OSError("one block refused")
        m = (lo + hi) // 2
        return logs(lo, m, rpc) + logs(m + 1, hi, rpc)


def parse(rows: list, index: dict) -> dict:
    out = []
    for x in rows:
        t, d = x["topics"], x["data"][2:]
        if len(t) == 3:
            a, b, v = t[1][-40:], t[2][-40:], d
        elif len(t) == 1 and len(d) >= 192:
            a, b, v = d[24:64], d[88:128], d[128:192]
        else:
            raise ValueError("unknown Transfer layout")
        out.append((int(x["blockNumber"], 16), int(x["logIndex"], 16), index[x["address"].lower()], a, b, float(int(v or "0", 16))))
    out.sort(key=lambda r: r[:2])
    h = [np.frombuffer(bytes.fromhex("".join(r[i] for r in out)), np.uint8).reshape(-1, 20) for i in (3, 4)]
    return {"block": np.array([r[0] for r in out], np.int32), "tok": np.array([r[2] for r in out], np.int16), "src": h[0], "dst": h[1],
            "amt": np.array([r[5] for r in out], float)}


def fetch_part(d: Path, lo: int, hi: int, rpc, index: dict, tries: int = 6) -> bool:
    f = d / f"{lo:09d}.npz"
    if f.exists():
        return True
    for k in range(tries):
        try:
            z = parse(logs(lo, hi, rpc(k) if tries > 1 else rpc), index)
            tmp = f.with_suffix(".tmp")
            with open(tmp, "wb") as h:
                np.savez_compressed(h, **z)
            os.replace(tmp, f)
            return True
        except (OSError, TooMany, ValueError) as e:
            if k + 1 == tries:
                print(lo, "failed:", repr(e)[:120], flush=True)
            else:
                time.sleep(3 * (k + 1))
    return False


def fetch(workers: int = 8) -> int:
    d = store() / "parts"
    d.mkdir(parents=True, exist_ok=True)
    tok = [a.lower() for a in pilot().values()]
    index = {a: i for i, a in enumerate(tok)}
    todo = [b for b in range(FIRST, LAST, PART) if not (d / f"{b:09d}.npz").exists()]
    t0, done = time.time(), 0

    def one(a):
        i, b = a
        return fetch_part(d, b, min(b + PART, LAST) - 1, lambda k: node_rpc(tok, i + k), index)
    with ThreadPoolExecutor(workers) as p:
        for ok in p.map(one, enumerate(todo)):
            done += ok
            if done % 10 == 0:
                print(f"{done}/{len(todo)} parts, {time.time() - t0:.0f} s", flush=True)
    print("left", len(todo) - done, flush=True)
    return len(todo) - done


def block_times() -> tuple:
    f = store() / "times.json"
    if not f.exists():
        def one(b):
            for k in range(8):
                try:
                    return int(call(NODES[k % len(NODES)][0], "eth_getBlockByNumber", [hex(b), False])["timestamp"], 16)
                except (OSError, TooMany):
                    time.sleep(1 + k)
            raise OSError("no block time")
        bl = list(range(FIRST, LAST + 1, PART)) + [LAST]
        with ThreadPoolExecutor(6) as p:
            f.write_text(json.dumps([bl, list(p.map(one, bl))]))
    b, t = json.loads(f.read_text())
    return np.array(b, float), np.array(t, float)


def check(n: int = 20) -> int:
    """Stored rows of n random 1 000-block windows against a node chosen at random."""
    d, tok = store() / "parts", [a.lower() for a in pilot().values()]
    rnd, bad = random.Random(29), 0

    def one(a):
        lo, node = a
        with np.load(d / f"{(lo - FIRST) // PART * PART + FIRST:09d}.npz") as z:
            k = (z["block"] >= lo) & (z["block"] < lo + 1000)
            have = (int(k.sum()), float(z["amt"][k].sum()))
        for j in range(8):
            try:
                r = logs(lo, lo + 999, node_rpc(tok, node + j + 1))
                got = parse(r, {a: i for i, a in enumerate(tok)}) if r else {"amt": np.zeros(0)}
                return have[0] == len(r) and abs(have[1] - float(got["amt"].sum())) <= 1e-9 * max(have[1], 1), have[0]
            except (OSError, TooMany):
                time.sleep(2 + j)
        return None, have[0]
    jobs = [(FIRST + PART * rnd.randrange((LAST - FIRST) // PART) + 1000 * rnd.randrange(PART // 1000), rnd.randrange(4)) for _ in range(n)]
    with ThreadPoolExecutor(5) as p:
        r = list(p.map(one, jobs))
    bad = sum(x[0] is False for x in r)
    print(f"windows {n}: equal {sum(x[0] is True for x in r)}, different {bad}, no answer {sum(x[0] is None for x in r)}, rows {sum(x[1] for x in r)}")
    return bad


# ------------------------------------------------------------------ holders
def balances(z: dict, n: int, weeks: int):
    """End-of-week balances (weeks, n). An address that sends more than was seen arriving had it from the start (a mint without an event)."""
    from itertools import accumulate
    d = np.zeros((weeks, n))
    np.add.at(d, (z["week"], z["dst"]), z["amt"])
    np.add.at(d, (z["week"], z["src"]), -z["amt"])
    b = np.array(list(accumulate(d)))
    low = np.minimum(b.min(0), 0)
    low[0] = 0
    b = b - low
    b[:, 0] = 0
    return b, float(-low.sum())


def hubs(z: dict, n: int, week: int) -> np.ndarray:
    k = (z["week"] <= week) & (z["week"] > week - HUB_WEEKS)
    a, b = z["src"][k].astype(np.int64), z["dst"][k].astype(np.int64)
    p = np.unique(np.r_[a * n + b, b * n + a])
    return np.bincount(p // n, minlength=n) >= HUB_PEERS


def shares(a, b, hub, contract, burn: int = 1) -> dict:
    """Absolute weekly change of everyone in the top at either end, by class. The first `burn` indices are burn addresses."""
    a, b = a.copy(), b.copy()
    a[:burn] = b[:burn] = 0
    top = np.zeros(len(a), bool)
    for x in (a, b):
        i = np.argpartition(-x, min(TOP, len(x) - 1))[:TOP]
        top[i[x[i] > 0]] = True
    d = np.abs(b - a) * top
    s = d.sum()
    if s <= 0:
        return {}
    c = contract & ~hub
    o = ~hub & ~contract
    return {"hub": float(d[hub].sum() / s), "contract": float(d[c].sum() / s), "other": float(d[o].sum() / s),
            "others_moving": int((d[o] > .01 * np.maximum(a[o], b[o])).sum()), "largest_other": float(d[o].max() / s) if o.any() else 0.}


def verdict(token_shares) -> str:
    return "STOP" if float(np.mean(token_shares)) > .5 else "GO_ON"


def load() -> tuple:
    f = sorted((store() / "parts").glob("*.npz"))
    if len(f) != len(range(FIRST, LAST, PART)):
        raise SystemExit("the download is not complete")
    p = []
    for q in f:
        with np.load(q) as z:
            p.append({k: z[k] for k in z.files})
    r = {k: np.concatenate([x[k] for x in p]) for k in p[0]}
    n = len(r["block"])
    u, i = np.unique(np.concatenate([r["src"], r["dst"]]).copy().view("V20").ravel(), return_inverse=True)
    names = np.array([bytes(x).hex() for x in u])
    first = [int(np.flatnonzero(names == b)[0]) for b in BURN if (names == b).any()]
    order = np.r_[first, np.setdiff1d(np.arange(len(u)), first)].astype(int)
    back = np.empty(len(u), int)
    back[order] = np.arange(len(u))
    b, t = block_times()
    sec = np.interp(r["block"], b, t)
    w0 = int(t[0] // WEEK)
    return {"week": (sec // WEEK).astype(int) - w0, "tok": r["tok"], "src": back[i[:n]], "dst": back[i[n:]], "amt": r["amt"]}, names[order], len(first), w0, int(t[-1] // WEEK) - w0


def weeks_of(pair: str, w0: int, last: int) -> np.ndarray:
    """Weeks of 2020-2022 in which the pair traded on Binance spot at both ends."""
    import experiment_p6_newdata as E
    w = np.unique(E.own_bars(pair)["t"] // 1000 // WEEK).astype(int) - w0
    lo = int(np.datetime64("2020-01-01", "s").astype(int) // WEEK) - w0
    return np.array([x for x in w if x > lo and x - 1 in w and x < last], int)


def panel(z, burn, w0, last, contract=None):
    """Per token-week: the shares, or without `contract` the set of addresses that are ever in a top."""
    n = int(max(z["src"].max(), z["dst"].max())) + 1
    parts, out, tops, info = [], [], set(), {}
    for i, pair in enumerate(pilot()):
        k = z["tok"] == i
        u, j = np.unique(np.r_[np.arange(burn), z["src"][k], z["dst"][k]], return_inverse=True)
        j, m = j[burn:], int(k.sum())
        q = {"week": z["week"][k], "src": j[:m], "dst": j[m:], "amt": z["amt"][k]}
        parts.append((pair, u, q))
    H = {}
    if contract is not None:
        for w in range(last + 1):
            h = np.zeros(n, bool)
            for _, u, q in parts:
                h[u[hubs(q, len(u), w)]] = True
            H[w] = h
    for pair, u, q in parts:
        if not len(q["week"]):
            continue
        b, missing = balances(q, len(u), last + 1)
        ww = weeks_of(pair, w0, last)
        ww = ww[ww >= q["week"].min() + MIN_AGE]
        info[pair] = {"transfers": len(q["week"]), "addresses": len(u), "weeks": len(ww),
                      "initial_supply_without_event_share": round(missing / max(float(b[-1][burn:].sum()), 1e-9), 3)}
        for w in ww:
            if contract is None:
                for x in (b[w - 1].copy(), b[w].copy()):
                    x[:burn] = 0
                    t = np.argpartition(-x, min(TOP, len(x) - 1))[:TOP]
                    tops.update(u[t[x[t] > 0]].tolist())
            else:
                s = shares(b[w - 1], b[w], H[w][u], contract[u], burn)
                if s:
                    out.append({"pair": pair, "week": int(w), **s})
    return out, tops, info


def codes(workers: int = 8) -> int:
    z, names, burn, w0, last = load()
    _, tops, info = panel(z, burn, w0, last)
    f = store() / "codes.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    todo = [names[i] for i in sorted(tops) if names[i] not in have]
    print(len(tops), "addresses ever in a top, to ask", len(todo), flush=True)

    def one(a):
        i, x = a
        for k in range(8):
            try:
                return x, len(call(NODES[(i + k) % len(NODES)][0], "eth_getCode", ["0x" + x, "latest"], 20)) > 2
            except (OSError, TooMany):
                time.sleep(1 + k)
        return x, None
    with ThreadPoolExecutor(workers) as p:
        for i, (x, c) in enumerate(p.map(one, enumerate(todo))):
            if c is not None:
                have[x] = c
            if i % 500 == 499:
                f.write_text(json.dumps(have))
                print(i + 1, flush=True)
    f.write_text(json.dumps(have))
    left = sum(names[i] not in have for i in tops)
    print("left", left)
    return left


def run() -> dict:
    z, names, burn, w0, last = load()
    have = json.loads((store() / "codes.json").read_text())
    contract = np.array([have.get(x, False) for x in names], bool)
    r, tops, info = panel(z, burn, w0, last, contract)
    if any(names[i] not in have for i in tops):
        raise SystemExit("codes are not complete")
    by = {}
    for x in r:
        by.setdefault(x["pair"], []).append(x)

    def avg(k):
        return {p: float(np.mean([x[k] for x in v])) for p, v in by.items()}
    m = {k: avg(k) for k in ("hub", "contract", "other", "others_moving", "largest_other")}
    both = {p: m["hub"][p] + m["contract"][p] for p in by}
    return {"tokens": len(by), "token_weeks": len(r), "transfers": len(z["week"]), "hub_or_contract_mean": float(np.mean(list(both.values()))),
            "verdict": verdict(list(both.values())), "tokens_above_half": sum(v > .5 for v in both.values()),
            "mean_of_tokens": {k: float(np.mean(list(v.values()))) for k, v in m.items()},
            "by_token": {p: {"hub": round(m["hub"][p], 3), "contract": round(m["contract"][p], 3), "other": round(m["other"][p], 3), **info[p]} for p in by}}


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["fetch"]:
        return int(fetch() > 0)
    if a[:1] == ["check"]:
        return int(check() > 0)
    if a[:1] == ["codes"]:
        return int(codes() > 0)
    if a[:1] == ["run"]:
        import experiment_p6_newdata as E
        import provenance as PV
        PV.require_clean()
        r = run()
        (E.RES / "HOLDERS_PILOT.json").write_text(json.dumps({"spec": "holders-pilot-1222-spec.md", **r, "provenance": PV.block()}, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
