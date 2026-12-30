"""Trial signals of multi-day trends: purchase, sale and weekly learning (trend-signals-1227-spec.md).

  pyembed/python.exe -X utf8 files/trend_signals.py step     after every closed 4h bar (the bot starts it as its own process)
                                                    learn    new models, each replaces the present one only if it is not worse, and the choice between them
                                                    status   what is open and which model works
Public candles only, no key, no order. State, candles and models live in .runtime/trend/. The bot sends the messages.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import config                     # noqa: E402
import trend_core as C            # noqa: E402
import universe as U              # noqa: E402

FOLDER = HERE.parent / ".runtime" / "trend"
DAY, FIRST = 86_400_000, 1_509_494_400_000            # 2017-11-01, as in the research
TAIL, PURGE, LOOK, MIN_TRADES, LEARN_DAYS = 2600, 120, 365, 5, 7
ARMS = ("MONEY", "START")
LATE_MS = 45 * 60_000
KEYS = ("t", "o", "h", "l", "c", "q")


# ------------------------------------------------------------------ files
def save_json(f: Path, x) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)


def load_json(f: Path, default):
    if not f.exists():
        return default
    return json.loads(f.read_text(encoding="utf-8"))                # a broken file must stop the step, not reset the positions


def journal(row: dict) -> None:
    with open(FOLDER / "journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": int(time.time() * 1000), **row}, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ candles
def _get(sym: str, start: int) -> list:
    url = f"{config.BINANCE_REST}/api/v3/klines?symbol={urllib.parse.quote(sym)}&interval=4h&limit=1000&startTime={start}"
    for k in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read())
        except Exception:
            if k == 2:
                raise
            time.sleep(2 * (k + 1))
    return []


def merge(old, rows: list, now: int) -> tuple:
    """(closed bars, open of the bar that is not closed yet or None)."""
    done = [r for r in rows if int(r[6]) < now]
    live = [r for r in rows if int(r[6]) >= now]
    new = {k: np.array([float(r[i]) for r in done]) for k, i in (("o", 1), ("h", 2), ("l", 3), ("c", 4), ("q", 7))}
    new["t"] = np.array([int(r[0]) for r in done], np.int64)
    if old is not None and len(old["t"]):
        k = new["t"] > old["t"][-1]
        new = {x: np.concatenate([old[x], new[x][k]]) for x in KEYS}
    return new, (int(live[0][0]), float(live[0][1])) if live else None


def refresh(sym: str, now: int):
    f = FOLDER / "bars" / f"{sym}.npz"
    old = None
    if f.exists():
        with np.load(f) as z:
            old = {k: z[k] for k in KEYS}
    live = None
    while True:
        start = int(old["t"][-1]) + C.BAR_MS if old is not None and len(old["t"]) else FIRST
        rows = _get(sym, start)
        n = 0 if old is None else len(old["t"])
        old, live = merge(old, rows, now)
        if len(rows) < 1000 or len(old["t"]) == n:
            break
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **old)
    os.replace(tmp, f)
    return sym, old, live


def refresh_all(coins: list, now: int) -> dict:
    def one(s):
        try:
            return refresh(s, now)
        except Exception as e:
            print(f"{s}: {e}", file=sys.stderr)
            return s, None, None
    with ThreadPoolExecutor(6) as p:
        return {s: (b, live) for s, b, live in p.map(one, coins) if b is not None and len(b["t"])}


# ------------------------------------------------------------------ scores
def table(bars: dict, coins: list, days: int) -> tuple:
    """(first bar ms, features bars x coins x 26, prepared series by coin). The table starts at 00 UTC and ends at the last closed bar."""
    last = max(int(b["t"][-1]) for b, _ in bars.values())
    t0 = (last // DAY - days) * DAY
    n = (last - t0) // C.BAR_MS + 1
    X, S = np.full((n, len(coins), len(C.OWN)), np.nan, np.float32), {}
    for i, sym in enumerate(coins):
        if sym not in bars:
            continue
        g = C.mend(bars[sym][0])[-1]
        g = {k: v[-TAIL:] for k, v in g.items()}
        if len(g["t"]) < 100 * C.BPD:
            continue
        s = S[sym] = C.prepare(g)
        x = C.features(s)
        ok = np.isfinite(s["sd"]) & (np.asarray(s["low"]) >= 0)
        k = ((g["t"] - t0) // C.BAR_MS).astype(int)
        w = (k >= 0) & (k < n)
        X[k[w], i] = np.where(ok[w][:, None], x[w], np.nan)
    return t0, C.market(X, coins.index("BTCUSDT")), S


def outside(bars: dict, coins: list, core_row: np.ndarray, last: int, min_turnover: float) -> np.ndarray:
    """Features (1 x coins x 26) of the last closed bar of the coins outside the core; the market features are those of the core.
    Empty for a coin that is young, behind, or trades less than min_turnover USDT a day over 20 days."""
    k, out = len(C.OWN), np.full((1, len(coins), len(core_row)), np.nan, np.float32)
    m = {q: core_row[k + i] for i, q in enumerate(C.MARKET)}
    for i, sym in enumerate(coins):
        if sym not in bars:
            continue
        g = {q: v[-TAIL:] for q, v in C.mend(bars[sym][0])[-1].items()}
        if len(g["t"]) < 100 * C.BPD or int(g["t"][-1]) != last or g["q"][-20 * C.BPD:].mean() * C.BPD < min_turnover:
            continue
        s = C.prepare(g)
        if not np.isfinite(s["sd"][-1]) or s["low"][-1] < 0:
            continue
        x = C.features(s)[-1]
        out[0, i] = np.r_[x, [x[C.OWN.index("r" + q[3:])] - m["med" + q[3:]] if q.startswith("rel") else m[q] for q in C.MARKET]]
    return out


def score(model, X: np.ndarray) -> np.ndarray:
    have = np.isfinite(X[:, :, C.OWN.index("pos")])
    out = np.full(have.shape, np.nan)
    out[have] = model.predict_proba(X[have])[:, 1] if hasattr(model, "predict_proba") else model.predict(X[have])
    return out


def choose(row: np.ndarray, floor: float, held: set) -> list:
    """Columns bought at this bar: every coin at or above the floor that is not held, best first. No limit on their number."""
    out = []
    if np.isfinite(floor):
        for c in np.argsort(-np.where(np.isfinite(row), row, -np.inf), kind="stable"):
            if not row[c] >= floor:
                break
            if int(c) not in held:
                out.append(int(c))
    return out


def _follow(bars: dict, live, buy_ms: int, price: float):
    """(bars, exit B) of a purchase at the open of the bar buy_ms."""
    g = C.mend(bars)[-1]
    if g["t"][0] > buy_ms:
        return g, {"x": 0, "why": "gap"}
    if live and live[0] > g["t"][-1]:                              # the sale after the last closed bar is at the open of the live one
        g = {k: np.r_[v, live[0] if k == "t" else 0. if k == "q" else live[1]] for k, v in g.items()}
        g["t"] = g["t"].astype(np.int64)
    g = {k: v[-TAIL:] for k, v in g.items()}
    e = int(np.searchsorted(g["t"], buy_ms))
    if e >= len(g["t"]) or e < 1:
        return g, {"x": -1}
    g["o"] = g["o"].copy()
    g["o"][e] = price
    return g, C.exit_b(C.prepare(g), e)


def sale(bars: dict, live, buy_ms: int, price: float):
    """{"ms", "price", "why"} of the sale or None while the coin is held."""
    g, r = _follow(bars, live, buy_ms, price)
    return {"ms": int(g["t"][r["x"]]), "price": float(g["o"][r["x"]]), "why": r["why"]} if r["x"] >= 0 else None


def level(bars: dict, live, buy_ms: int, price: float):
    """The trail of exit B now: a 4h close below it sells. None if unknown."""
    return _follow(bars, live, buy_ms, price)[1].get("level")


# ------------------------------------------------------------------ one step
def advance(st: dict, bars: dict, coins: list, scores, t0: int, floor, model_id: str, late: bool = False, core=None) -> list:
    """Sales first, then purchases of the last closed bar. Changes st, returns the new messages.
    late: the open of the new bar is no longer the price (the bot was off), so nothing is bought.
    core: the coins of the benchmark; a signal of any other coin is marked."""
    core = coins if core is None else core
    mark = lambda s: {} if s in core else {"outside": True}        # noqa: E731
    last, new = t0 + (len(scores) - 1) * C.BAR_MS, []
    for sym in sorted(st.setdefault("open", {})):
        p = st["open"][sym]
        if sym not in bars:
            continue
        x = sale(*bars[sym], p["ms"], p["price"])
        if x is None and last - int(bars[sym][0]["t"][-1]) > 2 * DAY:
            x = {"ms": last, "price": float(bars[sym][0]["c"][-1]), "why": "stopped trading"}
        if x:
            net = 100 * (x["price"] / p["price"] * C.KEEP - 1)
            new.append({"kind": "sell", "id": f"sell {sym} {x['ms']}", "coin": sym, "buy_ms": p["ms"], "buy": p["price"], "ms": x["ms"], "price": x["price"], "why": x["why"],
                        "net": round(net, 3), "days": round((x["ms"] - p["ms"]) / DAY, 1), "market": round(basket(bars, core, p["ms"], x["ms"]), 3), "model": p.get("model"), **mark(sym)})
            del st["open"][sym]
    if last > st.get("last_bar", 0):
        held = {coins.index(s) for s in st["open"] if s in coins}
        for c in [] if late else choose(scores[-1], floor, held):
            sym = coins[c]
            live = bars[sym][1]
            if not live or live[0] != last + C.BAR_MS or int(bars[sym][0]["t"][-1]) != last:
                continue                                           # the bar of the purchase has gone or this coin is behind
            st["open"][sym] = {"ms": live[0], "price": live[1], "model": model_id}
            new.append({"kind": "buy", "id": f"buy {sym} {live[0]}", "coin": sym, "ms": live[0], "price": live[1], "score": round(float(scores[-1, c]), 4), "floor": round(float(floor), 4), "model": model_id, "year": st.get("year"), **mark(sym)})
        st["last_bar"] = last
    for sym, p in st["open"].items():                              # for the portfolio screen only
        if sym in bars:
            q, live = bars[sym]
            p.update(last=live[1] if live else float(q["c"][-1]), asof=live[0] if live else int(q["t"][-1]) + C.BAR_MS, level=level(q, live, p["ms"], p["price"]))
    st["pending"] = (st.get("pending", []) + new)[-500:]
    return new


def basket(bars: dict, coins: list, a: int, b: int) -> float:
    """Net % of an equal purchase of all coins at the open of bar a, sold at the open of bar b."""
    v = []
    for s in coins:
        if s in bars:
            q, live = bars[s]
            o = {int(x): float(y) for x, y in zip(q["t"][-TAIL:], q["o"][-TAIL:])}
            if live:
                o[live[0]] = live[1]
            if a in o and b in o:
                v.append(100 * (o[b] / o[a] * C.KEEP - 1))
    return float(np.mean(v)) if v else float("nan")


def step(now=None) -> list:
    now = int(time.time() * 1000) if now is None else now
    meta = load_json(FOLDER / "model.json", None)
    if meta is None:
        raise SystemExit("no model yet: run learn first")
    arm = sending_arm(meta["arm"])
    core, st = list(config.load_watchlist()), load_json(FOLDER / "state.json", {})
    U.refresh(now)
    coins = U.all_coins()
    coins += [s for s in st.get("open", {}) if s not in coins]     # a held coin is followed to its sale
    bars = refresh_all(coins, now)
    last = now // C.BAR_MS * C.BAR_MS - C.BAR_MS
    fresh = sum(s in bars and int(bars[s][0]["t"][-1]) == last for s in core)
    if fresh < .8 * len(core) or "BTCUSDT" not in bars or int(bars["BTCUSDT"][0]["t"][-1]) != last:
        raise SystemExit(f"candles of only {fresh} of {len(core)} coins, nothing decided")
    t0, X, _ = table({s: bars[s] for s in core if s in bars}, core, C.FLOOR_DAYS)
    model, rest = read_model(arm, meta["files"][arm]), coins[len(core):]
    S = score(model, X)
    pad = np.full((-len(S) % C.BPD, S.shape[1]), np.nan)
    floor = C.floors(np.vstack([S, pad]))[-1]
    if rest and config.TREND_ALL_COINS_ENABLED:
        own = X[-1, np.isfinite(X[-1, :, len(C.OWN)])][0]          # any coin: the market features are the same for all
        S = np.hstack([S, np.full((len(S), len(rest)), np.nan)])
        S[-1, len(core):] = score(model, outside(bars, rest, own, last, config.TREND_OUTSIDE_MIN_TURNOVER))[-1]
    elif rest:
        S = np.hstack([S, np.full((len(S), len(rest)), np.nan)])
    st["year"] = meta["last_year"].get(arm)
    new = advance(st, bars, coins, S, t0, floor, meta["files"][arm], now % C.BAR_MS > LATE_MS, core)
    save_json(FOLDER / "state.json", st)
    journal({"event": "step", "bar": last, "coins": sum(int(b["t"][-1]) == last for b, _ in bars.values()), "scored": int(np.isfinite(S[-1]).sum()), "floor": round(float(floor), 4), "arm": arm, "best": [[coins[c], round(float(S[-1, c]), 4)] for c in np.argsort(-np.nan_to_num(S[-1], nan=-1e9))[:10]], "open": sorted(st["open"]), "new": new})
    notices(bars, core, last)
    return new


def notices(bars: dict, core: list, last: int) -> None:
    """Information about coins that rise for days against the market (multiday-notice-1230-spec.md); an error never stops the signals."""
    if not getattr(config, "MULTIDAY_NOTICE_ENABLED", False):
        return
    try:
        import multiday_notice
        multiday_notice.update(bars, core, last)
    except Exception as e:
        print(f"multiday_notice: {e!r}", file=sys.stderr)


# ------------------------------------------------------------------ learning
def build(bars: dict, coins: list) -> dict:
    """The whole history: features, whether a purchase after the bar was an early one, its result by exit B and the bar of the sale."""
    last = max(int(b["t"][-1]) for b, _ in bars.values())
    n = (last - FIRST) // C.BAR_MS + 1
    X = np.full((n, len(coins), len(C.OWN)), np.nan, np.float32)
    Y, money = np.full((n, len(coins)), np.nan, np.float32), np.full((n, len(coins)), np.nan, np.float32)
    stop = np.full((n, len(coins)), -1, np.int32)
    recent = last - (LOOK + C.FLOOR_DAYS + 5) * DAY
    for i, sym in enumerate(coins):
        if sym not in bars:
            continue
        for g in C.mend(bars[sym][0]):
            if len(g["t"]) < 100 * C.BPD:
                continue
            s = C.prepare(g)
            lab, i0 = C.labels(s), int((g["t"][0] - FIRST) // C.BAR_MS)
            ok = np.isfinite(s["sd"]) & (np.asarray(s["low"]) >= 0)
            X[i0:i0 + len(ok), i] = np.where(ok[:, None], C.features(s), np.nan)
            for j in np.flatnonzero(ok[:-1]).tolist():
                if g["t"][j] < recent and (i0 + j) % 3:
                    continue                                       # not used for training and too old for the comparison
                Y[i0 + j, i] = C.is_early(s, lab, j + 1)
                r = C.exit_b(s, j + 1)
                money[i0 + j, i] = 100 * (r["net"] if r["x"] > 0 else r["last"])
                stop[i0 + j, i] = i0 + r["x"] if r["x"] > 0 else -1
    return {"X": C.market(X, coins.index("BTCUSDT")), "Y": Y, "money": money, "stop": stop, "t": FIRST + np.arange(n, dtype=np.int64) * C.BAR_MS}


def minus_all(V: np.ndarray) -> np.ndarray:
    have = np.isfinite(V)
    return V - (np.where(have, V, 0).sum(1) / np.maximum(have.sum(1), 1))[:, None]


def fit(D: dict, arm: str, cut: int):
    from catboost import CatBoostClassifier, CatBoostRegressor
    Y = D["Y"] if arm == "START" else minus_all(np.clip(D["money"], -30, 30))
    k = np.isfinite(Y) & ((D["t"] < cut) & (np.arange(len(D["t"])) % 3 == 0))[:, None]
    m = (CatBoostClassifier if arm == "START" else CatBoostRegressor)(iterations=300, depth=4, learning_rate=.05, random_seed=42, verbose=0, allow_writing_files=False, thread_count=3)
    return m.fit(D["X"][k], Y[k].astype(int) if arm == "START" else Y[k])


def pick(S: np.ndarray, floor: np.ndarray, stop: np.ndarray) -> list:
    """(bar, coin) of the signals: all above the floor of the day, not while the coin is held (stop = bar of the sale, -1 = still open)."""
    free, out = np.zeros(S.shape[1], int), []
    for j in range(len(S)):
        for c in choose(S[j], floor[j // C.BPD] if j // C.BPD < len(floor) else np.nan, set(np.flatnonzero(free > j).tolist())):
            out.append((j, c))
            free[c] = stop[j, c] if stop[j, c] >= 0 else len(S) + 1
    return out


def last_year(D: dict, arm: str) -> dict:
    """The arm on the last LOOK days, in two halves, each by a model that ended PURGE days before its half. Closed trades only."""
    n, half, v = len(D["t"]), LOOK // 2 * C.BPD, []
    end = n // C.BPD * C.BPD
    for a in (end - 2 * half, end - half):
        m, z = fit(D, arm, int(D["t"][a]) - PURGE * DAY), a - C.FLOOR_DAYS * C.BPD
        q = np.where(D["stop"][z:a + half] >= 0, D["stop"][z:a + half] - z, -1)
        S = score(m, D["X"][z:a + half])
        fl = C.floors(S)
        v += [(j + z, c) for j, c in pick(S, fl, q) if D["stop"][j + z, c] >= 0]
    if not v:
        return {"n": 0, "gap": None, "net": None, "early": None}
    j, c = np.array(v).T
    G, e = minus_all(D["money"]), D["Y"][j, c]
    return {"n": len(j), "gap": round(float(G[j, c].mean()), 3), "net": round(float(D["money"][j, c].mean()), 3), "won": round(float((D["money"][j, c] > 0).mean()), 3),
            "early": round(float(np.nanmean(e)), 3) if np.isfinite(e).any() else None}


def best_arm(table: dict, present=None):
    """The arm whose closed trades of the last year were furthest ahead of all coins; too few trades: the present one stays."""
    ok = {a: r["gap"] for a, r in table.items() if r["n"] >= MIN_TRADES}
    if len(ok) < len(ARMS) and present:
        return present
    return max(ok, key=ok.get) if ok else "MONEY"


def sending_arm(chosen: str) -> str:
    """The arm that sends: the one fixed in the config; with an empty setting the one chosen by the last year."""
    fixed = str(getattr(config, "TREND_SIGNALS_ARM", "") or "")
    if fixed and fixed not in ARMS:
        raise SystemExit(f"unknown TREND_SIGNALS_ARM {fixed!r}, nothing decided")
    return fixed or chosen


def quality(S: np.ndarray, V: np.ndarray, top: int = 5) -> np.ndarray:
    """For every bar: the mean of V over the `top` coins with the best score minus the mean over all coins."""
    out = np.full(len(S), np.nan)
    ok = np.isfinite(S) & np.isfinite(V)
    for j in np.flatnonzero(ok.sum(1) >= 20):
        c = np.flatnonzero(ok[j])
        out[j] = V[j, c[np.argsort(-S[j, c], kind="stable")[:top]]].mean() - V[j, c].mean()
    return out


def judge(old: np.ndarray, new: np.ndarray, block: np.ndarray) -> dict:
    """Difference new - old, weeks drawn at random. Worse = even the upper 80% bound is below zero."""
    d = new - old
    k = np.isfinite(d)
    _, i = np.unique(block[k], return_inverse=True)
    n = int(i.max()) + 1
    s, c = np.bincount(i, d[k], n), np.bincount(i, minlength=n)
    z = np.random.default_rng(1227).integers(0, n, (4000, n))
    q = np.percentile(s[z].sum(1) / c[z].sum(1), [10, 90])
    return {"gap": float(d[k].mean()), "gap_80": [float(v) for v in q], "worse": bool(q[1] < 0)}


def read_model(arm: str, file: str):
    from catboost import CatBoostClassifier, CatBoostRegressor
    m = CatBoostClassifier() if arm == "START" else CatBoostRegressor()
    m.load_model(str(FOLDER / file))
    return m


def learn(now=None) -> dict:
    """A new model for each arm (takes over unless it is worse), then the arm the last year prefers; the config decides which one sends."""
    now = int(time.time() * 1000) if now is None else now
    coins = list(config.load_watchlist())
    D = build(refresh_all(coins, now), coins)
    k, name = D["t"] >= now - PURGE * DAY, time.strftime("%Y-%m-%d-%H%M", time.gmtime(now / 1000))
    week, old = D["t"][k] // (7 * DAY), load_json(FOLDER / "model.json", {"files": {}})
    out = {"id": name, "at": now, "trained_to": now - PURGE * DAY, "files": {}, "against": {}, "last_year": {}}
    for arm in ARMS:
        m, f = fit(D, arm, now - PURGE * DAY), f"{arm}-{name}.cbm"
        m.save_model(str(FOLDER / f))
        before = old["files"].get(arm)
        if before:
            a, b = score(read_model(arm, before), D["X"][k]), score(m, D["X"][k])
            V = {"money": D["money"][k], **({"early": 100 * D["Y"][k]} if arm == "START" else {})}
            out["against"][arm] = {"file": f, **{q: judge(quality(a, v), quality(b, v), week) for q, v in V.items()}}
            if any(out["against"][arm][q]["worse"] for q in V):
                f = before
        out["files"][arm] = f
        out["last_year"][arm] = last_year(D, arm)
    out["best"] = best_arm(out["last_year"], old.get("best", old.get("arm")))       # observation while the arm is fixed
    out["arm"] = sending_arm(out["best"])
    save_json(FOLDER / "model.json", out)
    save_json(FOLDER / "learned.json", {"at": now})
    journal({"event": "learn", **out})
    return out


def learn_due(now: int) -> bool:
    return now - load_json(FOLDER / "learned.json", {"at": 0})["at"] >= LEARN_DAYS * DAY


# ------------------------------------------------------------------ messages (used by the bot)
WHY = {"trail": "цена опустилась ниже скользящего стопа", "zone": "цена вошла в верхнюю часть движения, фиксируем",
       "gap": "перерыв в торгах", "stopped trading": "торги монетой остановлены"}


def _past(y) -> str:
    return f"За последний год по этому правилу {y['n']} закрытых сделок, в среднем {y['net']:+.1f}% после комиссий ({y['gap']:+.1f} п. к среднему по основным монетам).\n" if y and y.get("n") else ""


def _new(group: list) -> str:
    n = [x["coin"] for x in group if x.get("outside")]
    return f"Не из основных 93 монет: {', '.join(n)}. На таких монетах правило проверено отдельно: в 2020–2026 на 0.9 п. лучше их среднего.\n" if n else ""


def _price(x: float) -> str:
    return f"{x:.8f}".rstrip("0").rstrip(".") if x < 1 else f"{x:.6g}"


def text(group: list) -> str:
    """One message for all purchases, or all sales, of one bar."""
    e = group[0]
    when = time.strftime("%d.%m %H:%M", time.gmtime(e["ms"] / 1000))
    many = len(group) > 1
    if e["kind"] == "buy":
        lines = "\n".join(f"• *{x['coin']}* — {_price(x['price'])}" for x in group)
        return (f"🧭 *ПРОБНЫЙ сигнал: многодневный тренд*\n{lines}\nЦены на {when} UTC.\n"
                + (f"Монет сразу {len(group)}: это одно событие рынка, они обычно растут и падают вместе.\n" if many else "")
                + "Держать до сообщения о продаже: обычно несколько дней, иногда недели.\n"
                f"{_past(e.get('year'))}{_new(group)}"
                "Прибыль дают редкие большие движения: обычная сделка — минус около 3%, в плюсе примерно 4 из 10.")
    lines = "\n".join(f"• *{x['coin']}* по {_price(x['price'])}: *{x['net']:+.1f}%* за {x['days']:.1f} дн. (основные монеты в среднем {x['market']:+.1f}%). {WHY.get(x['why'], x['why']).capitalize()}." for x in group)
    return f"🏁 *ПРОБНЫЙ сигнал: тренд закончился, продажа*\n{lines}\n{when} UTC, итоги после комиссий."


_SEEN: dict = {}                                                   # state.json by its time of change: the menu asks every few seconds


def _state():
    """The state of the last step, None if it cannot be read."""
    try:
        f = FOLDER / "state.json"
        at = f.stat().st_mtime_ns
        if _SEEN.get("at") != at:
            _SEEN.update(st=json.loads(f.read_text(encoding="utf-8")), at=at)
        return _SEEN["st"]
    except (OSError, ValueError):
        return None


def open_count() -> int:
    return len((_state() or {}).get("open", {}))


def _nearest(st: dict, top: int = 5) -> str:
    """The floor and the best coins not held, from the journal row of the same bar as the state; "" if there is none."""
    try:
        with open(FOLDER / "journal.jsonl", "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            lines = f.read().splitlines()
    except OSError:
        return ""
    for x in reversed(lines):
        try:
            r = json.loads(x)
        except ValueError:
            continue
        if r.get("event") == "step":
            break
    else:
        return ""
    floor = r.get("floor")
    if r.get("bar") != st.get("last_bar") or not floor or not np.isfinite(floor):
        return ""
    near = [(c, s) for c, s in r.get("best", []) if c not in st.get("open", {})][:top]
    if not near:
        return ""
    rows = "".join(f"  {c}: {s:.3f} ({100 * s / floor:.0f}% порога{', не куплена: расчёт опоздал или не было свежей цены' if s >= floor else ''})\n" for c, s in near)
    return f"\nПорог покупки сейчас {floor:.3f}. Ближе всех к нему:\n{rows}Оценка модели — не вероятность роста.\n"


def portfolio_text(now=None) -> str:
    """The screen "Позиции" (HTML)."""
    now = int(time.time() * 1000) if now is None else now
    utc = lambda ms: time.strftime("%d.%m %H:%M", time.gmtime(ms / 1000))           # noqa: E731
    head, st = "📊 <b>Портфель: сигналы многодневных трендов</b> (пробные)\n", _state()
    if st is None:
        return head + "\n⚠️ Данные последнего расчёта не читаются, открытые сигналы неизвестны."
    at, held = st.get("last_bar", 0) + C.BAR_MS, st.get("open", {})
    note = f"\n⚠️ Последний расчёт был {utc(at)} UTC, данные устарели." if now - at > 9 * 3_600_000 else ""
    if not held:
        return head + f"\nОткрытых сигналов нет. Последний расчёт {utc(at)} UTC, следующий — после закрытия 4-часовой свечи.\n" + _nearest(st) + note
    out = head + f"Открыто: {len(held)}\n"
    foot = "\nПродажа — когда 4-часовая свеча закроется ниже уровня выхода, или раньше, если цена дошла до верхней части движения. Бот пришлёт сообщение."
    for i, (sym, p) in enumerate(sorted(held.items(), key=lambda x: x[1]["ms"])):
        b = f"\n<b>{sym}</b>\n  Покупка: {_price(p['price'])}, {utc(p['ms'])} UTC\n"
        if p.get("last"):
            b += f"  Сейчас: {_price(p['last'])} (<b>{100 * (p['last'] / p['price'] * C.KEEP - 1):+.1f}%</b> после комиссий), {(p['asof'] - p['ms']) / DAY:.1f} дн., на {utc(p['asof'])} UTC\n"
        if p.get("level"):
            b += f"  Уровень выхода: {_price(p['level'])}\n"
        if len(out) + len(b) > 3100:
            out += f"\n…и ещё {len(held) - i}\n"
            break
        out += b
    return out + foot + "\n" + _nearest(st) + note


def report_block(now=None) -> str:
    """Morning report: what the trend rule decided in the last 24 h."""
    now = int(time.time() * 1000) if now is None else now
    st, f = load_json(FOLDER / "state.json", {}), FOLDER / "journal.jsonl"
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()[-60:]] if f.exists() else []
    rows = [r for r in rows if r.get("event") == "step" and r["bar"] + C.BAR_MS > now - DAY]
    head = "<b>Сигналы многодневных трендов</b> (пробные)"
    if not rows:
        return head + "\n⚠️ за сутки расчёт не выполнялся ни разу"
    new = [e for r in rows for e in r["new"]]
    buy, sell = [e["coin"] for e in new if e["kind"] == "buy"], [f"{e['coin']} {e['net']:+.1f}%" for e in new if e["kind"] == "sell"]
    y = st.get("year") or {}
    passed = any(r.get("best") and r["best"][0][1] >= r["floor"] for r in rows)
    return (f"{head}\nЗа сутки расчётов {len({r['bar'] for r in rows})} из 6, монет {rows[-1]['coins']}{', с оценкой ' + str(rows[-1]['scored']) if 'scored' in rows[-1] else ''}. Покупки: {', '.join(buy) or ('нет' if passed else 'нет, порог никто не прошёл')}. "
            f"Продажи: {', '.join(sell) or 'нет'}. Открыто: {', '.join(sorted(st.get('open', {}))) or 'ничего'}."
            + (f"\nНа истории последнего года: {y['n']} сделок, {y['net']:+.1f}% после комиссий, {y['gap']:+.1f} п. к среднему по основным монетам." if y.get("n") else ""))


def ordinary_note() -> str:
    """Line under the ordinary purchase messages while the trend signals are on."""
    return ("\n\nℹ️ _Наблюдение: монета активна сейчас. Это не вход в многодневный тренд — такие сигналы в 2026 году давали в среднем −0.4% на сделку._"
            if enabled() else "")


def enabled() -> bool:
    return bool(getattr(config, "TREND_SIGNALS_ENABLED", False))


async def run_once(send, now_ms=None) -> None:
    """Started by the bot in the background once per 4h bar: a separate process computes, the bot sends what is not sent yet."""
    import asyncio
    import logging
    log = logging.getLogger(__name__)
    if not enabled():
        return
    now = int(time.time() * 1000) if now_ms is None else now_ms

    async def child(name: str, limit: int) -> int:
        p = await asyncio.create_subprocess_exec(sys.executable, "-X", "utf8", str(HERE / "trend_signals.py"), name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                                                 creationflags=0x08004000 if os.name == "nt" else 0)       # no window, low priority
        try:
            _, err = await asyncio.wait_for(p.communicate(), limit)
        except asyncio.TimeoutError:
            p.kill()
            await p.wait()
            log.warning("trend_signals %s: stopped after %d s", name, limit)
            return -1
        if p.returncode:
            log.warning("trend_signals %s: %s", name, (err or b"").decode("utf-8", "replace")[-400:])
        return p.returncode
    if (FOLDER / "model.json").exists():
        await child("step", 900)
    await deliver(send)
    try:
        import multiday_notice
        await multiday_notice.deliver(send)
    except Exception as e:
        log.warning("multiday_notice: %r", e)
    if learn_due(now):
        await child("learn", 5400)


async def deliver(send) -> int:
    """Every signal once, those of one bar together, 40 (sales: 20) a message; a failed message waits for the next bar."""
    import logging
    log = logging.getLogger(__name__)
    sent, groups = load_json(FOLDER / "sent.json", []), []
    for e in load_json(FOLDER / "state.json", {}).get("pending", []):
        if e["id"] in sent:
            continue
        g = groups[-1] if groups else None
        if g and (g[0]["kind"], g[0]["ms"]) == (e["kind"], e["ms"]) and len(g) < (40 if e["kind"] == "buy" else 20):
            g.append(e)
        else:
            groups.append([e])
    n = 0
    for g in groups:
        try:
            await send(text(g))
        except Exception as x:
            log.warning("trend_signals: send failed: %s", x)
            break
        n += len(g)
        sent = (sent + [e["id"] for e in g])[-1500:]
        save_json(FOLDER / "sent.json", sent)
        for e in g:
            try:
                import botlog
                botlog.log_trend_signal(e)
            except Exception as x:
                log.warning("trend_signals: botlog failed: %s", x)
    return n


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a not in (["step"], ["learn"], ["status"]):
        print(__doc__)
        return 0
    os.chdir(HERE)                                                 # config looks for watchlist.json in the working folder
    FOLDER.mkdir(parents=True, exist_ok=True)
    if a == ["status"]:
        print(json.dumps({"model": load_json(FOLDER / "model.json", None), "state": load_json(FOLDER / "state.json", {})}, indent=1, ensure_ascii=False))
        return 0
    lock = FOLDER / "lock"
    if lock.exists() and time.time() - lock.stat().st_mtime < 2 * 3600:
        raise SystemExit("another run is working")
    lock.write_text(str(os.getpid()))
    try:
        print(json.dumps(step() if a == ["step"] else learn(), indent=1))
    finally:
        lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
