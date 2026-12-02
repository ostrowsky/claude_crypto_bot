"""ML hard block decided by the GOAL-label model, behind ML_GOAL_GATE_ENABLED (ml-goal-gate-1202-spec.md).

ML-GOAL-SHADOW returned KEEP on 2026-11-23 with a weekly, after-the-fact matched admission. A live gate needs a
causal floor: here it is the GOAL score at rank round(s*n) over the previous ML_GOAL_GATE_WINDOW_DAYS full days of
logged `ml_goal_shadow` rows, where s is the share the OLD rule passed. The nightly shadow run writes it; the live
gate reads it. With the flag off, or without a score or a fresh floor, the old ML rule decides.

Rollback: ML_GOAL_GATE_ENABLED = False + restart.
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import config  # noqa: E402

TAIL_BYTES = 160_000_000          # ~4 weeks of bot_events; the floor needs 7 days


def floor_path() -> Path:
    return HERE / "ml_goal_gate_floor.json"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def compute_gate_floor(rows, day: str, window_days: int, min_rows: int) -> Optional[dict]:
    """rows: [{"dec": datetime, "goal_score": float|None, "live_pass": bool}]. Uses only the days
    [day - window_days, day); None below min_rows."""
    d0 = datetime.strptime(day, "%Y-%m-%d").date()
    lo = d0 - timedelta(days=window_days)
    win = [r for r in rows if lo <= r["dec"].date() < d0]
    if len(win) < min_rows:
        return None
    share = sum(1 for r in win if r["live_pass"]) / len(win)
    ranked = sorted((float(r["goal_score"]) for r in win if r["goal_score"] is not None), reverse=True)
    n = int(round(share * len(win)))
    if n < 1 or not ranked:
        return None
    return {"floor": ranked[min(n, len(ranked)) - 1], "share": share, "n_rows": len(win),
            "from": lo.strftime("%Y-%m-%d"), "to": (d0 - timedelta(days=1)).strftime("%Y-%m-%d")}


def write_floor(info: dict, path: Optional[Path] = None) -> None:
    path = path or floor_path()
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(info), encoding="utf-8")
    tmp.replace(path)


def _age_ok(info: dict, now: datetime, max_age_h: float) -> bool:
    try:
        t = datetime.fromisoformat(str(info["computed_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return False
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return timedelta(0) <= now - t <= timedelta(hours=max_age_h)


def read_floor(path: Optional[Path] = None, now: Optional[datetime] = None, max_age_h: float = 36) -> Optional[dict]:
    """The floor file if it is readable and younger than max_age_h; otherwise None."""
    try:
        info = json.loads((path or floor_path()).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(info, dict) or not isinstance(info.get("floor"), (int, float)):
        return None
    return info if _age_ok(info, now or utc_now(), max_age_h) else None


def gate_decision(*, goal_score, floor_info, ml_proba, ml_min, ml_max, enabled, now, max_age_h):
    """(pass, source, floor). source: 'ml' (flag off), 'goal', or 'ml_fallback' (no score / no fresh floor)."""
    old = not (ml_proba < ml_min or ml_proba > ml_max)
    if not enabled:
        return old, "ml", None
    if goal_score is None or not floor_info or not _age_ok(floor_info, now, max_age_h):
        return old, "ml_fallback", None
    f = float(floor_info["floor"])
    return float(goal_score) >= f, "goal", f


def load_rows(path: Optional[Path] = None, tail_bytes: int = TAIL_BYTES) -> list:
    """`ml_goal_shadow` rows from the tail of bot_events, one per (sym, tf, bar_ts)."""
    path = path or HERE / "bot_events.jsonl"
    if not path.exists():
        return []
    rows = {}
    with io.open(path, "rb") as fh:
        size = os.path.getsize(path)
        fh.seek(max(0, size - tail_bytes))
        if size > tail_bytes:
            fh.readline()
        for raw in fh:
            if b'"ml_goal_shadow"' not in raw:
                continue
            try:
                r = json.loads(raw)
            except Exception:
                continue
            if r.get("event") != "ml_goal_shadow" or not isinstance(r.get("bar_ts"), (int, float)):
                continue
            rows[(r.get("sym"), r.get("tf"), int(r["bar_ts"]))] = {
                "dec": datetime.fromtimestamp(int(r["bar_ts"]) / 1000, timezone.utc),
                "goal_score": r.get("goal_score"), "live_pass": bool(r.get("live_pass"))}
    return list(rows.values())


def nightly_floor(model_trained_at=None) -> Optional[dict]:
    """Called by ml_goal_shadow.main after training: computes and writes today's floor."""
    now = utc_now()
    info = compute_gate_floor(load_rows(), now.strftime("%Y-%m-%d"),
                              int(getattr(config, "ML_GOAL_GATE_WINDOW_DAYS", 7)),
                              int(getattr(config, "ML_GOAL_GATE_MIN_ROWS", 300)))
    if info is None:
        return None
    info.update(computed_at=now.isoformat(timespec="seconds"), model_trained_at=model_trained_at)
    write_floor(info)
    return info
