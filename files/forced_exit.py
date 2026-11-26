"""Real reasons for forced exits (spec: docs/specs/features/forced-exit-label-1126-spec.md).

The correlation_guard prune and the ML rotation close a position by raising its trail stop
just above the price; the next poll exits through the ordinary ATR-trail branch. Without a
mark that exit is reported, logged and learned from as "ATR-трейл пробит". `mark` records
why the stop was raised; `exit_texts` gives the real reason at exit time -- but only while the
stop is still the forced one: if the trail later ratcheted above it, the exit is a real trail exit.
"""
from __future__ import annotations

import re
from typing import Any, Optional, Tuple

import config

KINDS = {
    # kind: (Telegram reason prefix -- no Markdown specials, log/event reason prefix)
    "corr_prune": ("Кластерный прунинг (гард корреляций)", "corr_guard prune"),
    "rotation": ("Ротация портфеля (rotation)", "portfolio rotation"),
}
# Words that readers of the exit reason take for a trail exit (EX1, incident_analyst, rl_bootstrap).
_TRAIL_WORDS = re.compile(r"atr|трейл|trail", re.IGNORECASE)


def _clean(detail: str) -> str:
    # backticks removed: the Telegram text puts the detail inside a code span (legacy Markdown,
    # no plain-text fallback in bot._send -- an unbalanced '_' or '`' would drop the SELL message)
    return _TRAIL_WORDS.sub("stop", str(detail or "")).replace("`", "'").strip()[:160]


def mark(pos: Any, kind: str, detail: str = "") -> None:
    """Record that `pos.trail_stop` was just raised to force an exit, and why."""
    if kind not in KINDS:
        raise ValueError("unknown forced exit kind: %r" % (kind,))
    pos.forced_exit_kind = kind
    pos.forced_exit_stop = float(getattr(pos, "trail_stop", 0.0) or 0.0)
    pos.forced_exit_detail = _clean(detail)


def exit_texts(pos: Any) -> Optional[Tuple[str, str]]:
    """(Telegram reason, log reason) for a forced exit, or None to keep the ATR-trail text."""
    if not bool(getattr(config, "FORCED_EXIT_LABEL_ENABLED", False)):
        return None
    kind = getattr(pos, "forced_exit_kind", "") or ""
    if kind not in KINDS:
        return None
    forced = float(getattr(pos, "forced_exit_stop", 0.0) or 0.0)
    stop = float(getattr(pos, "trail_stop", 0.0) or 0.0)
    if forced <= 0 or stop > forced * (1 + 1e-9):
        return None
    tg, lg = KINDS[kind]
    detail = (getattr(pos, "forced_exit_detail", "") or "").replace("`", "'")
    tg_tail = (": `%s`" % detail) if detail else ""
    lg_tail = (": " + detail) if detail else ""
    return ("%s%s (стоп `%.6g`)" % (tg, tg_tail, stop), "%s%s (стоп %.6g)" % (lg, lg_tail, stop))
