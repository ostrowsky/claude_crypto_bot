"""One source of facts for the main block of the morning report (docs/specs/features/report-facts-1230-spec.md).

Everything is counted on the last 14 COMPLETED UTC days, from the journal, the immutable label store and
15m candles; the 14 days before them are the comparison. Reads only; writes its own candle cache.
"""
from __future__ import annotations

import collections
import io
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import incident_analyst as IA  # noqa: E402

DAYS = 14
FEE_PCT = 0.2
DRAWS = 10000
CACHE = HERE.parent / ".runtime" / "pipeline" / "report_facts"
KEEP = ("event", "sym", "tf", "mode", "signal_mode", "price", "pnl_pct", "exit_price", "reason", "reason_code", "signal_type")
ENTERED = ("caught_early", "caught_late")


def windows(today: date, n: int = DAYS) -> tuple[list, list]:
    """(last n completed days, the n days before them)."""
    d = [(today - timedelta(days=i)).isoformat() for i in range(2 * n, 0, -1)]
    return d[n:], d[:n]


def load_journal(since: str, until: str, path: Path | None = None) -> tuple[list, dict]:
    """(slim events in [since, until), active UTC hours per day)."""
    out, hours = [], collections.defaultdict(set)
    with io.open(path or IA.EVENTS, "rb") as fh:
        fh.seek(IA.seek_offset(fh, since))
        for raw in fh:
            m = IA.TS_RE.search(raw)
            if not m:
                continue
            ts = m.group(1).decode("ascii", "replace")
            if not since <= ts < until:
                continue
            hours[ts[:10]].add(ts[11:13])
            if not any(k in raw for k in (b'"entry"', b'"exit"', b'"blocked"', b'"leader_exit_switch"')):
                continue
            try:
                e = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                continue
            if e.get("event") not in ("entry", "exit", "blocked", "leader_exit_switch") or not e.get("sym"):
                continue
            d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            out.append({**{k: e[k] for k in KEEP if e.get(k) is not None}, "_dt": d if d.tzinfo else d.replace(tzinfo=timezone.utc)})
    return out, {k: len(v) for k, v in hours.items()}


def candles(sym: str, day: str) -> list:
    """The day's 15m candles, kept on disk: a completed day does not change."""
    f = CACHE / f"{day}-{sym}.json"
    if f.exists():
        return [(datetime.fromisoformat(b[0]), *b[1:]) for b in json.loads(f.read_text(encoding="utf-8"))]
    b = IA.fetch_15m(sym, day)
    if len(b) == 96:
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([(x[0].isoformat(), *x[1:]) for x in b]), encoding="utf-8")
    return b


def winner_case(day: str, sym: str, eod: float, bars: list, evs: list, hb: list, hb_have: bool, hours: int) -> dict | None:
    """The leader-day as incident_analyst sees it, plus its score. The first purchase of the day carries its OWN result."""
    prof = IA.day_profile(bars, day)
    if prof is None:
        return None
    c = IA.classify_case(day, sym, prof, evs, hb, hb_have, hours)
    c["score"] = c["score_move"] = 0.
    if c["stage"] in ENTERED:
        at = next(e["_dt"] for e in sorted(evs, key=lambda e: e["_dt"]) if e["event"] == "entry" and e["_dt"].strftime("%Y-%m-%d") == day)
        pnl = (c.get("exit") or {}).get("pnl_pct")
        part = min(1., max(0., pnl / eod)) if pnl is not None and eod >= 1 else 0.
        d0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
        c["score"] = part * (1 - at.hour / 24)
        if c.get("t25"):
            span = (datetime.fromisoformat(c["t25"]) - d0).total_seconds()
            c["score_move"] = part * max(0., 1 - (at - d0).total_seconds() / span)
    return c


def summary(cases: list) -> dict:
    st = collections.Counter(c["stage"] for c in cases)
    took = [c for c in cases if c["stage"] in ENTERED]
    done = [(c["exit"]["pnl_pct"], c["move_pct"]) for c in took if (c.get("exit") or {}).get("pnl_pct") is not None and c["move_pct"] > 0]
    n = len(cases)
    return {"n": n, "score": sum(c["score"] for c in cases) / n if n else None, "score_move": sum(c["score_move"] for c in cases) / n if n else None,
            "stages": {k: st[k] for k in IA.STAGE_ORDER if st.get(k)}, "entered": len(took),
            "gates": dict(collections.Counter(c["first_gate"] for c in cases if c["stage"] == "blocked" and c.get("first_gate")).most_common()),
            "n_closed": len(done), "share_of_peak": float(np.mean([p / m for p, m in done])) if done else None,
            "mean_pnl": float(np.mean([p for p, _ in done])) if done else None, "lost_share": float(np.mean([p < 0 for p, _ in done])) if done else None}


def trend(prev: list, cur: list) -> dict:
    """Score of the window minus the score of the window before it; whole days are drawn at random."""
    rng, out = np.random.default_rng(1230), []
    for cs in (prev, cur):
        by = collections.defaultdict(list)
        for c in cs:
            by[c["day"]].append(c["score"])
        if not by:
            return {"n_prev": len(prev), "days_prev": 0, "prev": None, "diff": None, "lo95": None, "hi95": None}
        s, n = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
        i = rng.integers(0, len(s), (DRAWS, len(s)))
        out.append((s.sum() / n.sum(), s[i].sum(1) / n[i].sum(1), len(s)))
    lo, hi = np.percentile(out[1][1] - out[0][1], [2.5, 97.5])
    return {"n_prev": len(prev), "days_prev": out[0][2], "prev": float(out[0][0]), "diff": float(out[1][0] - out[0][0]), "lo95": float(lo), "hi95": float(hi)}


def precision(entries: set, winners: set, days: list, coins: int) -> dict:
    """Share of coin-days with a purchase that were leaders, beside the share a random choice would give."""
    e, w = {k for k in entries if k[0] in days}, {k for k in winners if k[0] in days}
    base = 100 * len(w) / (coins * len(days)) if coins and days else None
    p = 100 * len(e & w) / len(e) if e else None
    return {"entries": len(e), "hits": len(e & w), "precision_pct": p, "base_pct": base, "lift": p / base if p is not None and base else None,
            "entries_per_day": len(e) / len(days) if days else None}


def mode_result(events: list, mode: str, days: list) -> dict:
    p = [float(e["pnl_pct"]) for e in events if e["event"] == "exit" and e.get("mode") == mode and e.get("pnl_pct") is not None and e["_dt"].strftime("%Y-%m-%d") in days]
    return {"n": len(p), "gross": float(np.mean(p)) if p else None, "net": float(np.mean(p)) - FEE_PCT if p else None}


def collect(today: date) -> dict:
    """Facts of the report of `today`; a failure is returned as a reason, never as a number."""
    try:
        return _collect(today)
    except Exception as e:
        return {"available": False, "reason": f"{type(e).__name__}: {e}"[:200]}


def _collect(today: date) -> dict:
    import _compute_early_capture as E
    import immutable_labels as IL
    import not_coins
    cur, prev = windows(today)
    wl = set(E.load_watchlist())
    win, eod = IL.winners_by_day(top_n=20, watchlist=wl, rank_before_filter=True)
    labelled = {d for d, _ in eod}
    if cur[-1] not in labelled:
        return {"available": False, "reason": f"нет меток лидеров за {cur[-1]}"}
    first = (date.fromisoformat(prev[0]) - timedelta(days=IA.LOOKBACK_DAYS)).isoformat()
    events, hours = load_journal(first, today.isoformat())
    by = collections.defaultdict(list)
    for e in events:
        by[e["sym"]].append(e)
    full = [d for d in cur + prev if hours.get(d, 0) >= IA.MIN_ACTIVE_HOURS and d in labelled]
    cases, missing = [], []
    for day, sym in sorted(k for k in win if k[0] in full):
        d0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
        evs = [e for e in by[sym] if d0 - timedelta(days=IA.LOOKBACK_DAYS) <= e["_dt"]]
        hb, have = IA.load_heartbeat(day, {sym})
        try:
            c = winner_case(day, sym, float(eod[(day, sym)]), candles(sym, day), evs, hb.get(sym, []), have, hours[day])
        except OSError:
            c = None
        if c is None:
            missing.append(f"{day}:{sym}")
        else:
            cases.append(c)
    now, before = [c for c in cases if c["day"] in cur], [c for c in cases if c["day"] in prev]
    days = [d for d in cur if d in full]
    pr = precision({(e["_dt"].strftime("%Y-%m-%d"), e["sym"]) for e in events if e["event"] == "entry" and e["sym"] in wl}, win, days, len(wl))
    lead = [-c["lead_hours"] for c in now if c["stage"] in ENTERED and c.get("lead_hours") is not None]
    return {"available": True, "metric": "NS_EarlyCapture_top20_v7" if not_coins.enabled() else "NS_EarlyCapture_top20_v4", "coins_only": not_coins.enabled(), "from": cur[0], "to": cur[-1], "days_window": len(cur), "days_full": len(days), **summary(now),
            "no_candles": sum(m[:10] in cur for m in missing), "trend": {**trend(before, now), "from_prev": prev[0], "to_prev": prev[-1]}, **pr,
            "tts_n": len(lead), "tts_median_h": float(np.median(lead)) if lead else None, "tts_early": sum(c["stage"] == "caught_early" for c in now),
            "mode_impulse_speed": mode_result(events, "impulse_speed", cur),
            "cases": [{k: c.get(k) for k in ("case_id", "stage", "move_pct", "score", "score_move", "first_gate", "exit")} for c in now]}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    f = collect(datetime.now(timezone.utc).date())
    print(json.dumps({k: v for k, v in f.items() if k != "cases"}, ensure_ascii=False, indent=1))
