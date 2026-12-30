"""Shared utilities for the bot-improvement pipeline (L1..L6).

Single source of truth for file paths, status thresholds and tiny helpers.
Anything that pipeline scripts need in common goes here so individual scripts
stay short and readable.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
FILES_DIR = REPO_ROOT / "files"
PYEMBED   = REPO_ROOT / "pyembed" / "python.exe"
RUNTIME   = REPO_ROOT / ".runtime"
REPORTS   = RUNTIME / "reports"
PIPELINE  = RUNTIME / "pipeline"

# CRYPTOBOT_PIPELINE_NAMESPACE allows stress tests / replays to redirect ALL
# writable state (decisions, hypotheses, shadow_runs, ...) into an isolated
# subdirectory so synthetic runs never pollute production logs. Read-only
# inputs (do_not_touch, learning_progress, critic history) are unaffected.
_NS = os.environ.get("CRYPTOBOT_PIPELINE_NAMESPACE", "").strip()
_NS_ROOT = (PIPELINE / "namespaces" / _NS) if _NS else PIPELINE

HEALTH      = _NS_ROOT / "health"
BASELINE    = _NS_ROOT / "baseline"
HYPOTHESES  = _NS_ROOT / "hypotheses"
SHADOW_RUNS = _NS_ROOT / "shadow_runs"
DECISIONS_DIR = _NS_ROOT / "decisions"
DECISIONS_LOG = DECISIONS_DIR / "decisions.jsonl"
ALREADY_TRIED = DECISIONS_DIR / "already_tried.jsonl"
DO_NOT_TOUCH = PIPELINE / "do_not_touch.json"   # always the prod copy

LEARNING_PROGRESS = RUNTIME / "learning_progress.jsonl"
METRICS_DAILY     = RUNTIME / "metrics_daily.jsonl"
CRITIC_HISTORY    = REPORTS / "top_gainer_critic_history.jsonl"
EVAL_OUTPUT_DIR   = REPO_ROOT / "evaluation_output"
PER_MODE_DIR      = EVAL_OUTPUT_DIR / "per_mode"

# Status thresholds — derived from references/metrics.md of signal-efficiency-evaluator
# and from CLAUDE.md success metric (top-20 daily gainer recall + early entry).
THRESHOLDS = {
    "watchlist_top_bought_pct":       {"green": 0.66, "yellow": 0.50, "red": 0.33},
    "watchlist_top_early_capture_pct":{"green": 0.40, "yellow": 0.25, "red": 0.15},
    "false_positive_rate":            {"green": 0.30, "yellow": 0.50, "red": 0.70, "lower_is_better": True},
    "median_capture_ratio":           {"green": 0.60, "yellow": 0.40, "red": 0.20},
    "median_buy_lateness_pct":        {"green": 0.10, "yellow": 0.25, "red": 0.40, "lower_is_better": True},
    "recall_at_20":                   {"green": 0.80, "yellow": 0.60, "red": 0.40},
    "ucb_separation":                 {"green": 0.10, "yellow": 0.05, "red": 0.02},
    "model_auc_top20":                {"green": 0.90, "yellow": 0.80, "red": 0.70},
}


def classify(value: float | None, key: str) -> str:
    """Return one of: green | yellow | red | critical | unknown."""
    if value is None:
        return "unknown"
    t = THRESHOLDS.get(key)
    if not t:
        return "unknown"
    lower_better = t.get("lower_is_better", False)
    g, y, r = t["green"], t["yellow"], t["red"]
    if lower_better:
        if value <= g: return "green"
        if value <= y: return "yellow"
        if value <= r: return "red"
        return "critical"
    else:
        if value >= g: return "green"
        if value >= y: return "yellow"
        if value >= r: return "red"
        return "critical"


def status_emoji(status: str) -> str:
    return {
        "green":    "🟢",
        "yellow":   "🟡",
        "red":      "🔴",
        "critical": "🚨",
        "unknown":  "❓",
    }.get(status, "❓")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iter_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_do_not_touch() -> dict:
    """Return parsed do_not_touch.json or an empty stub if missing."""
    d = read_json(DO_NOT_TOUCH)
    if not d:
        return {"gates": [], "config_keys_locked": []}
    return d


GATE_ACTIVE_DAYS = 14


def recently_active_gates(days: int = GATE_ACTIVE_DAYS, events_path: "Path | None" = None,
                          now: "datetime | None" = None) -> "set[str] | None":
    """Gate names that blocked at least one candidate in the last `days` days.

    Read from bot_events.jsonl (every blocked event's reason_code AND signal_type,
    so both naming schemes match). Returns None when the log cannot be read --
    callers then keep their old behaviour instead of silently dropping flags.

    Why (2026-09-29): the over-blocking scout reads the WHOLE critic dataset, so
    the entry_score gate -- which has blocked nothing since June (soft gate) --
    kept a daily "over-blocks" red flag from 2 475 March-May rows, and the L2 agent
    built hypotheses on it.
    """
    import re as _re
    from datetime import timedelta as _td
    path = Path(events_path) if events_path else FILES_DIR / "bot_events.jsonl"
    now = now or datetime.now(timezone.utc)
    cutoff = (now - _td(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
    ts_re = _re.compile(rb'"ts":\s*"([^"]+)"')
    active: set = set()
    try:
        with open(path, "rb") as fh:
            for raw in fh:
                if b'"blocked"' not in raw:
                    continue
                m = ts_re.search(raw)
                if not m or m.group(1).decode("ascii", "replace")[:19] < cutoff:
                    continue
                try:
                    e = json.loads(raw.decode("utf-8", "replace"))
                except Exception:
                    continue
                if e.get("event") != "blocked":
                    continue
                for k in ("reason_code", "signal_type"):
                    v = e.get(k)
                    if v:
                        active.add(str(v))
    except OSError:
        return None
    return active


def active_over_blockers(over_blocking: list, active: "set[str] | None") -> tuple:
    """Split scout over-blocking rows into (active, inactive) by recent gate activity."""
    if active is None:
        return list(over_blocking), []
    keep = [ob for ob in over_blocking if ob.get("gate") in active]
    drop = [ob for ob in over_blocking if ob.get("gate") not in active]
    return keep, drop


def load_already_tried() -> list[dict]:
    return list(iter_jsonl(ALREADY_TRIED))


# ---- accepted proposals waiting for the operator (accepted-proposals-1225-spec.md)

def live_config_value(key: str):
    """Current value of a config constant, None when unknown."""
    try:
        import config
        return getattr(config, key, None)
    except Exception:
        return None


def change_direction(diff: "dict | None"):
    """+1 / -1 for a numeric change, the target itself otherwise."""
    d = diff or {}
    try:
        delta = float(d.get("to")) - float(d.get("from"))
        return (delta > 0) - (delta < 0)
    except (TypeError, ValueError):
        return str(d.get("to"))


ACCEPT_VALID_DAYS = 60      # an accept older than this was measured on another bot and market


def inactive_key(key) -> bool:
    """The floors of the old ML filter are read only when the goal model has no score."""
    return str(key or "").startswith("ML_GENERAL_HARD_BLOCK_") and bool(live_config_value("ML_GOAL_GATE_ENABLED"))


def _still_accepted(res: dict) -> bool:
    import exit_validator
    return exit_validator.still_accepted(res)


def awaiting_decision() -> list[dict]:
    """Proposals L3 accepted and nobody has decided yet, newest per (key, direction).

    Until 2026-12-25 nothing read them: L3 marks an accept `validated` while the
    reports listed only `pending_validation`.
    """
    decided, covered = set(), {}        # covered: (key, direction) -> time of the last decision
    for d in iter_jsonl(DECISIONS_LOG):
        decided.update(x for x in (d.get("hypothesis_id"), d.get("defers")) if x)
        if d.get("config_key"):
            slot = (d["config_key"], change_direction(d.get("diff")))
            covered[slot] = max(covered.get(slot, ""), str(d.get("ts") or ""))
    locked = set((load_do_not_touch() or {}).get("config_keys_locked", []))
    oldest = (datetime.now(timezone.utc) - timedelta(days=ACCEPT_VALID_DAYS)).isoformat()
    newest: dict = {}
    for p in sorted(HYPOTHESES.glob("h-*.json")):
        h = read_json(p) or {}
        key, diff = h.get("config_key"), h.get("diff") or {}
        res = (h.get("validation_report") or {}).get("result") or {}
        if h.get("status") != "validated" or res.get("verdict") != "accept" or not _still_accepted(res) or key in locked or inactive_key(key) \
                or h.get("hypothesis_id") in decided:
            continue
        if str((h.get("validation_report") or {}).get("generated_at") or "") < oldest:
            continue
        live = live_config_value(key) if key else None
        if live is not None and diff.get("from") is not None and live != diff["from"]:
            continue                    # the setting moved since: the tested step no longer exists
        slot = (key, change_direction(diff))
        if str(h.get("generated_at") or "") < covered.get(slot, ""):
            continue                    # an older copy of a decided idea
        if slot not in newest or str(h.get("generated_at") or "") >= str(newest[slot].get("generated_at") or ""):
            newest[slot] = h
    return list(newest.values())
