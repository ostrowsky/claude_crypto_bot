"""Notice: a coin rises for days against the market (multiday-notice-1231-spec.md). Information, not a signal: nothing is bought, no gate reads it.

update() is called by the step of trend_signals.py (its own process), deliver() by the bot. State: .runtime/trend/notices.json.
The rule is the same text as in trader/multiday_notice.py (the two applications do not import each other; a test compares them).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np

import config
import trend_core as C

FOLDER = Path(__file__).resolve().parent.parent / ".runtime" / "trend"
WEEK, DAY, RISE, FLAT, JUMP, BACK, PAUSE, LEAST = 42, 6, .30, .05, .60, .10, 84, 30
SCAN, OLD_MS, A_MESSAGE = 2 * PAUSE + WEEK, 12 * 3_600_000, 20
# docs/audit/results/MULTIDAY_NOTICE.json: the next 14 days, 2020-23
HISTORY = {"n": 898, "up": 43, "median": -5.5, "worse": 6.8, "fall_first": 62}


def candidates(c, ok) -> np.ndarray:
    """Bars x coins: conditions 1-4 at the close of the bar; the pause is not applied."""
    with np.errstate(invalid="ignore", divide="ignore"):
        g, n = np.log(np.asarray(c, float)), len(c)
        out = np.zeros(g.shape, bool)
        if n <= WEEK:
            return out
        r, d = g[WEEK:] - g[:-WEEK], np.full(g.shape, np.nan)
        d[DAY:] = g[DAY:] - g[:-DAY]
        best = np.stack([d[WEEK - k:n - k] for k in range(WEEK - DAY + 1)]).max(0)
        top = np.stack([g[WEEK - k:n - k] for k in range(WEEK + 1)]).max(0)
        k = np.asarray(ok)[WEEK:] & np.isfinite(r)
        flat = np.array([v.sum() >= LEAST and np.median(x[v]) <= np.log1p(FLAT) for x, v in zip(r, k)], bool)
        out[WEEK:] = k & flat[:, None] & (r >= np.log1p(RISE)) & (best <= JUMP * r) & (g[WEEK:] >= top + np.log1p(-BACK))
    return out


def rule(c, ok) -> np.ndarray:
    m, free = candidates(c, ok), np.zeros(np.shape(c)[1], int)
    for j in np.flatnonzero(m.any(1)):
        m[j] &= j >= free
        free[m[j]] = j + PAUSE
    return m


# --- state and messages
def enabled() -> bool:
    return bool(getattr(config, "MULTIDAY_NOTICE_ENABLED", False))


def _load() -> dict:
    f = FOLDER / "notices.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _save(st: dict) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    tmp = FOLDER / "notices.tmp"
    tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, FOLDER / "notices.json")


def grid(bars: dict, core, last: int) -> tuple:
    """(names, closes, eligible) of the last SCAN bars; the turnover of 20 days decides for coins outside the core."""
    names = sorted(bars)
    c, ok = np.full((SCAN, len(names)), np.nan), np.zeros((SCAN, len(names)), bool)
    for i, s in enumerate(names):
        g = {k: v[-SCAN - 20 * C.BPD:] for k, v in C.mend(bars[s][0])[-1].items()}
        k = ((g["t"] - last) // C.BAR_MS + SCAN - 1).astype(int)
        w = (k >= 0) & (k < SCAN)
        c[k[w], i] = g["c"][w]
        if s in core:
            ok[k[w], i] = True
        elif len(g["q"]) >= 20 * C.BPD:
            q = np.r_[0., np.cumsum(g["q"])]
            t = np.full(len(g["q"]), -1.)
            t[20 * C.BPD - 1:] = (q[20 * C.BPD:] - q[:-20 * C.BPD]) / 20
            ok[k[w], i] = t[w] >= config.TREND_OUTSIDE_MIN_TURNOVER
    return names, c, ok


def update(bars: dict, core, last: int) -> list:
    """Notices of the bar that opened at `last` and is closed now. The first run only learns which coins were due before."""
    names, c, ok = grid(bars, set(core), last)
    st = _load()
    if "seen" not in st:
        old = rule(c[:-1], ok[:-1])
        st["seen"] = {names[i]: int(last - (SCAN - 1 - np.flatnonzero(old[:, i])[-1]) * C.BAR_MS) for i in np.flatnonzero(old.any(0))}
    k = ok[-1] & np.isfinite(c[-1] / c[-1 - WEEK])
    new = []
    for i in np.flatnonzero(candidates(c, ok)[-1]):
        s = names[i]
        if last - st["seen"].get(s, 0) < PAUSE * C.BAR_MS:
            continue
        st["seen"][s] = int(last)
        new.append({"coin": s, "ms": int(last + C.BAR_MS), "price": float(c[-1, i]), "rise": round(100 * float(c[-1, i] / c[-1 - WEEK, i] - 1), 2),
                    "median": round(100 * float(np.median(c[-1, k] / c[-1 - WEEK, k]) - 1), 2)})
    new.sort(key=lambda e: -e["rise"])
    st["pending"] = st.get("pending", []) + new
    _save(st)
    if new:
        with open(FOLDER / "notices_log.jsonl", "a", encoding="utf-8") as f:
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in new)
    return new


def text(group: list) -> str:
    e, h = group[0], HISTORY
    num = lambda x, d=0: f"{x:+.{d}f}".replace("-", "−")            # noqa: E731
    price = lambda x: f"{x:.8f}".rstrip("0").rstrip(".") if x < 1 else f"{x:.6g}"       # noqa: E731
    lines = "\n".join(f"• *{x['coin']}*: {num(x['rise'])}% за 7 дней, цена {price(x['price'])}" for x in group)
    return (f"📈 *Справка: растёт против рынка*\n{lines}\n"
            f"Средняя монета за те же 7 дней: {num(e['median'])}%. Данные на {time.strftime('%d.%m %H:%M', time.gmtime(e['ms'] / 1000))} UTC.\n\n"
            f"*Не сигнал покупки.* Что было через 14 дней после таких случаев в 2020–2023 ({h['n']}): цена выше в {h['up']} из 100, обычный итог {num(h['median'], 1)}%, "
            f"в среднем на {h['worse']} п. хуже остальных монет. Падение на 10% приходило раньше роста на 20% в {h['fall_first']} из 100.")


async def deliver(send, now_ms=None) -> int:
    """Every notice once, those of one bar together; older than 12 hours is dropped, a failed one waits."""
    if not enabled():
        return 0
    now, st, n = int(time.time() * 1000) if now_ms is None else now_ms, _load(), 0
    if not st.get("pending"):
        return 0
    st["pending"] = [e for e in st["pending"] if now - e["ms"] <= OLD_MS]
    while st["pending"]:
        ms = st["pending"][0]["ms"]
        g = [e for e in st["pending"] if e["ms"] == ms][:A_MESSAGE]
        try:
            await send(text(g))
        except Exception as x:
            logging.getLogger(__name__).warning("multiday_notice: send failed: %s", x)
            break
        st["pending"] = [e for e in st["pending"] if e not in g]
        n += len(g)
        _save(st)
    _save(st)
    return n
