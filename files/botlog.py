from __future__ import annotations

"""
Structured event logger for the crypto trend bot.

Writes one JSON object per line to bot_events.jsonl
Each event has: ts (ISO UTC), event type, and relevant fields.

Event types:
  analysis_done  — результат market_scan
  bull_day       — определение характера дня
  entry          — открытие позиции
  exit           — закрытие позиции
  blocked        — сигнал был, но не прошёл условие (только топ-причины)
  forward        — результат T+N прогноза
  cooldown       — повторный вход заблокирован кулдауном
  reanalyze      — авто-реанализ завершён

Usage:
  from botlog import log_entry, log_exit, log_blocked, log_analysis, log_forward

Анализ логов: скопируй bot_events.jsonl и загрузи в чат.
"""

import json
import logging
import numpy as _np


class _SafeEncoder(json.JSONEncoder):
    """Конвертирует numpy типы в Python-примитивы перед сериализацией."""
    def default(self, obj):
        if isinstance(obj, _np.bool_):     return bool(obj)
        if isinstance(obj, _np.integer):   return int(obj)
        if isinstance(obj, _np.floating):  return float(obj)
        if isinstance(obj, _np.ndarray):   return obj.tolist()
        return super().default(obj)
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

LOG_FILE = Path("bot_events.jsonl")
_pylog   = logging.getLogger("botlog")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write(event: Dict[str, Any]) -> None:
    event.setdefault("ts", _now())
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, cls=_SafeEncoder) + "\n")
    except Exception as e:
        _pylog.warning("botlog write error: %s", e)


# ── Public API ─────────────────────────────────────────────────────────────────

def log_bull_day(is_bull: bool, btc_price: float, btc_ema50: float,
                 eff_range_max: float, eff_rsi_hi: float) -> None:
    """П5: характер дня — вызывать после is_bull_day() в market_scan."""
    _write({
        "event":         "bull_day",
        "is_bull":       is_bull,
        "btc_price":     round(btc_price, 2),
        "btc_ema50":     round(btc_ema50, 2),
        "btc_vs_ema50":  round((btc_price / btc_ema50 - 1) * 100, 2),
        "eff_range_max": eff_range_max,
        "eff_rsi_hi":    eff_rsi_hi,
    })


def log_analysis(n_scanned: int, n_confirmed: int, n_signal_now: int,
                 n_setup: int, n_early: int, is_bull: bool,
                 confirmed_symbols: list[str]) -> None:
    """Результат market_scan."""
    _write({
        "event":             "analysis_done",
        "n_scanned":         n_scanned,
        "n_confirmed":       n_confirmed,
        "n_signal_now":      n_signal_now,
        "n_setup":           n_setup,
        "n_early":           n_early,
        "is_bull_day":       is_bull,
        "confirmed_symbols": confirmed_symbols,
    })


def log_entry(sym: str, tf: str, mode: str, price: float,
              ema20: float, slope: float, rsi: float, adx: float,
              vol_x: float, macd_hist: float, daily_range: float,
              trail_k: float, max_hold_bars: int,
              ml_proba: Optional[float] = None,
              # Logger-fix 2026-04-30: ranker outputs for post-hoc validation
              # Spec: docs/specs/features/entry-event-logger-fix-spec.md
              ranker_top_gainer_prob: Optional[float] = None,
              ranker_ev: Optional[float] = None,
              ranker_quality_proba: Optional[float] = None,
              ranker_final_score: Optional[float] = None,
              signal_mode: Optional[str] = None,
              candidate_score: Optional[float] = None,
              score_floor: Optional[float] = None,
              # Decoupling shadow feature (2026-05-07) — for bandit shadow-replay.
              # Report: docs/reports/2026-05-07-decoupling-validation.md
              decoupling_score: Optional[float] = None,
              decoupling_flag: Optional[bool] = None,
              decoupling_corr: Optional[float] = None,
              # trend_quality forecast-0 relaxation (2026-09-25, p0-validation-0925-spec.md):
              # True when this entry passed trend_quality ONLY because forecast 0 = no data
              tq_zero_forecast_relaxed: Optional[bool] = None) -> None:
    """Открытие позиции."""
    rec: Dict[str, Any] = {
        "event":        "entry",
        "sym":          sym,
        "tf":           tf,
        "mode":         mode,         # trend/strong_trend/retest/breakout
        "price":        price,
        "ema20":        round(ema20, 8),
        "slope_pct":    round(slope, 3),
        "rsi":          round(rsi, 1),
        "adx":          round(adx, 1),
        "vol_x":        round(vol_x, 2),
        "macd_hist":    round(macd_hist, 8),
        "daily_range":  round(daily_range, 2),
        "trail_k":      trail_k,
        "max_hold_bars":max_hold_bars,
    }
    if ml_proba is not None:
        rec["ml_proba"] = round(float(ml_proba), 4)
    # Ranker outputs (nullable; absent if ranker did not run)
    if ranker_top_gainer_prob is not None:
        rec["ranker_top_gainer_prob"] = round(float(ranker_top_gainer_prob), 4)
    if ranker_ev is not None:
        rec["ranker_ev"] = round(float(ranker_ev), 4)
    if ranker_quality_proba is not None:
        rec["ranker_quality_proba"] = round(float(ranker_quality_proba), 4)
    if ranker_final_score is not None:
        rec["ranker_final_score"] = round(float(ranker_final_score), 4)
    if signal_mode is not None:
        rec["signal_mode"] = signal_mode
    if candidate_score is not None:
        rec["candidate_score"] = round(float(candidate_score), 2)
    if score_floor is not None:
        rec["score_floor"] = round(float(score_floor), 2)
    if decoupling_score is not None:
        rec["decoupling_score"] = round(float(decoupling_score), 4)
    if decoupling_flag is not None:
        rec["decoupling_flag"] = bool(decoupling_flag)
    if decoupling_corr is not None:
        rec["decoupling_corr"] = round(float(decoupling_corr), 4)
    if tq_zero_forecast_relaxed is not None:
        rec["tq_zero_forecast_relaxed"] = bool(tq_zero_forecast_relaxed)
    _write(rec)


def log_exit(sym: str, tf: str, mode: str, entry_price: float,
             exit_price: float, reason: str, bars_held: int,
             trail_k: float) -> None:
    """Закрытие позиции."""
    pnl = round((exit_price / entry_price - 1) * 100, 3) if entry_price > 0 else 0.0
    _write({
        "event":       "exit",
        "sym":         sym,
        "tf":          tf,
        "mode":        mode,
        "entry_price": entry_price,
        "exit_price":  exit_price,
        "pnl_pct":     pnl,
        "reason":      reason,
        "bars_held":   bars_held,
        "trail_k":     trail_k,
    })


def log_forward(sym: str, tf: str, mode: str, horizon: int,
                entry_price: float, forward_price: float, correct: bool) -> None:
    """Результат форвард-прогноза T+N."""
    pnl = round((forward_price / entry_price - 1) * 100, 3) if entry_price > 0 else 0.0
    _write({
        "event":         "forward",
        "sym":           sym,
        "tf":            tf,
        "mode":          mode,
        "horizon":       horizon,
        "entry_price":   entry_price,
        "forward_price": forward_price,
        "pnl_pct":       pnl,
        "correct":       correct,
    })


def log_cooldown_realert(sym: str, tf: str, exit_price: float,
                         cur_price: float, cont_pct: float) -> None:
    """Info re-alert during cooldown (no re-entry). Logged so the decision's
    usefulness is measurable post-hoc (was invisible in bot_events before)."""
    _write({
        "event":      "cooldown_realert",
        "sym":        sym,
        "tf":         tf,
        "exit_price": exit_price,
        "price":      cur_price,
        "cont_pct":   round(cont_pct, 3),
        "ts":         _now(),
    })


def log_leader_exit_switch(sym: str, tf: str, price: float, reason: str, stop: float, pnl_pct: float) -> None:
    """A held position switched to leader exit mode (leader_exit.py, X-7b)."""
    _write({
        "event":   "leader_exit_switch",
        "sym":     sym,
        "tf":      tf,
        "price":   price,
        "reason":  reason,
        "stop":    stop,
        "pnl_pct": round(float(pnl_pct), 4),
    })


def log_weak_exit_shadow(sym: str, tf: str, mode, bar_ts: int, price: float, pnl_pct: float,
                         would_hold: bool, threshold: float, trail_stop: float, trail_k: float,
                         leader_mode: bool, reason: str) -> None:
    """The bot exits on an RSI divergence; would the accepted hold rule have held it?
    SHADOW only (weak-exit-shadow-1020-spec.md); no decision reads this event."""
    _write({
        "event":       "weak_exit_shadow",
        "sym":         sym,
        "tf":          tf,
        "mode":        mode,
        "bar_ts":      int(bar_ts),
        "price":       price,
        "pnl_pct":     round(float(pnl_pct), 4),
        "would_hold":  bool(would_hold),
        "threshold":   float(threshold),
        "trail_stop":  float(trail_stop),
        "trail_k":     float(trail_k),
        "leader_mode": bool(leader_mode),
        "reason":      reason,
    })


def log_mode_range_shadow(sym: str, tf: str, mode: str, price: float, reason: str) -> None:
    """mode_range_quality is OFF; this candidate is one it would have blocked."""
    _write({
        "event": "mode_range_shadow",
        "sym": sym,
        "tf": tf,
        "mode": mode,
        "price": price,
        "reason": reason,
    })


def log_ml_goal_shadow(sym: str, tf: str, bar_ts: int, mode, price: float, goal_score, ml_proba: float,
                       ml_min: float, ml_max: float, live_pass: bool, model_trained_at,
                       goal_floor=None, gate_source=None, gate_pass=None) -> None:
    """The GOAL-label model's score beside the ML gate decision (ml-goal-shadow-1012-spec.md).
    live_pass is always the OLD rule's decision; gate_source / gate_pass say what the gate did
    (ml-goal-gate-1202-spec.md)."""
    _write({
        "event": "ml_goal_shadow",
        "sym": sym,
        "tf": tf,
        "bar_ts": bar_ts,
        "mode": mode,
        "price": price,
        "goal_score": goal_score,
        "ml_proba": ml_proba,
        "ml_min": ml_min,
        "ml_max": ml_max,
        "live_pass": live_pass,
        "model_trained_at": model_trained_at,
        "goal_floor": goal_floor,
        "gate_source": gate_source,
        "gate_pass": gate_pass,
    })


def log_corr_cap_relaxed(sym: str, tf: str, price: float, cluster_size: int, max_rho: float, peer_sym: str) -> None:
    """A candidate passed correlation_guard that the old cluster cap would have blocked
    (corr-cap3-live-1016-spec.md). No decision reads it."""
    _write({"event": "corr_cap_relaxed", "sym": sym, "tf": tf, "price": price,
            "cluster_size": cluster_size, "max_rho": max_rho, "peer_sym": peer_sym})


def log_corr_prune(sym: str, reason: str) -> None:
    """An enforced correlation-cluster prune (until 2026-10-16 only in stderr)."""
    _write({"event": "corr_prune", "sym": sym, "reason": reason})


def log_ml_model_reload(old_model, new_model, label_version, mtime: float) -> None:
    """The live ML model was swapped without a restart (monitor._maybe_reload_ml_model)."""
    _write({
        "event": "ml_model_reload",
        "old_model": old_model,
        "new_model": new_model,
        "label_version": label_version,
        "file_mtime": mtime,
    })


def log_ml_floor_calibration(model_name, label_version, calibration: dict,
                              live_floor: float, enabled: bool) -> None:
    """The loaded ML model's calibrated floor, beside the floor the gate uses
    (agent-tasks-0929-spec.md §7). One event per model load; the shadow readout
    replays the calibrated floor on every candidate's logged ml_proba."""
    _write({
        "event": "ml_floor_calibration",
        "model": model_name,
        "label_version": label_version,
        "calibrated_floor": (calibration or {}).get("floor"),
        "target_recall": (calibration or {}).get("target_recall"),
        "calibration": calibration or {},
        "live_floor": live_floor,
        "calibrated_floor_live": bool(enabled),
    })


def log_leader_alert(sym: str, price: float, rank: int, ret: float, hold_bars: int,
                     bar_ts: int, n_ranked: int) -> None:
    """Info alert "leader of the day" (leader_alert.py) -- not a buy signal.
    Logged so the live hit rate (does it end the day in the top-3?) can be read
    against the backtest's ~70%. Spec: docs/specs/features/leader-alert-spec.md"""
    _write({
        "event":     "leader_alert",
        "sym":       sym,
        "tf":        "15m",
        "price":     price,
        "rank":      int(rank),
        "ret_since_open": round(float(ret), 5),
        "hold_bars": int(hold_bars),
        "bar_ts":    int(bar_ts),
        "n_ranked":  int(n_ranked),
    })


def log_crash_alert(bar_ts: int, price_bar_ts: int, share: float, n: int) -> None:
    """Trial message "the whole market crashed" (crash_alert.py) -- not a buy signal. Spec: crash-alert-1227-spec.md."""
    _write({"event": "crash_alert", "sym": "MARKET", "tf": "15m", "bar_ts": int(bar_ts), "price_bar_ts": int(price_bar_ts),
            "share": round(float(share), 4), "n": int(n)})


def log_trend_signal(e: dict) -> None:
    """Trial purchase / sale message of a multi-day trend (trend_signals.py). Spec: trend-signals-1227-spec.md."""
    _write({"event": "trend_signal_" + e["kind"], "sym": e["coin"], "tf": "4h", **{k: v for k, v in e.items() if k not in ("kind", "coin")}})


def log_impulse_15m_shadow(sym: str, bar_ts: int, price: float) -> None:
    """IMPULSE_15M_ENABLED is False; this candidate passed the gates and would have reached the portfolio check."""
    _write({"event": "impulse_15m_shadow", "sym": sym, "tf": "15m", "bar_ts": int(bar_ts), "price": float(price)})


def log_crash_alert_result(bar_ts: int, exit_ms: int, mean_pct: float, won_pct: float, n: int) -> None:
    """Result of an equal purchase of all coins 24 h after the message, costs included."""
    _write({"event": "crash_alert_result", "sym": "MARKET", "tf": "15m", "bar_ts": int(bar_ts), "exit_ms": int(exit_ms),
            "mean_pct": round(float(mean_pct), 3), "won_pct": round(float(won_pct), 1), "n": int(n)})


def log_tq_zero_forecast_pass(sym: str, tf: str, price: float, bar_ts: Optional[int] = None) -> None:
    """A 15m trend candidate that trend_quality would have blocked on forecast 0.000
    and now lets through as "no data" (TREND_15M_QUALITY_ZERO_FORECAST_AS_NO_DATA).
    Joined with the later blocked/entry event of the same coin-bar, this is how the
    live effect of the relaxation is read. Spec: p0-validation-0925-spec.md."""
    _write({
        "event":  "tq_zero_forecast_pass",
        "sym":    sym,
        "tf":     tf,
        "price":  price,
        "bar_ts": bar_ts,
    })


def log_blocked(sym: str, tf: str, price: float, reason: str,
                rsi: Optional[float] = None, adx: Optional[float] = None,
                vol_x: Optional[float] = None, daily_range: Optional[float] = None,
                signal_type: str = "buy",
                # Structured-block fields (P0.1 2026-05-07)
                # Spec: docs/specs/features/structured-blocked-logging-spec.md
                reason_code: Optional[str] = None,
                gate: Optional[str] = None,
                slope_pct: Optional[float] = None,
                macd_hist: Optional[float] = None,
                ema20: Optional[float] = None,
                ema50: Optional[float] = None,
                ema200: Optional[float] = None,
                price_edge_ema20_pct: Optional[float] = None,
                atr_pct: Optional[float] = None,
                ml_proba: Optional[float] = None,
                ranker_top_gainer_prob: Optional[float] = None,
                ranker_ev: Optional[float] = None,
                ranker_quality_proba: Optional[float] = None,
                ranker_final_score: Optional[float] = None,
                candidate_score: Optional[float] = None,
                score_floor: Optional[float] = None,
                is_bull_day: Optional[bool] = None,
                btc_vs_ema50: Optional[float] = None,
                market_regime: Optional[str] = None,
                extra: Optional[Dict[str, Any]] = None) -> None:
    """
    Сигнал был (все основные условия выполнены), но что-то заблокировало вход.
    Логируем только когда блокировка случилась в мониторинге (не в анализе) —
    иначе будет слишком много записей.
    signal_type: "buy"/"retest"/"breakout" — какой тип сигнала проверялся

    All new fields are optional / nullable; older callers continue to work
    unchanged. New callers should pass `reason_code` and `gate` for
    structured aggregation downstream.
    """
    # Feed the status panel: which gate last rejected this symbol. An in-memory
    # dict write only -- this runs on the hot path for every gate on every poll.
    try:
        import ui_leaders
        ui_leaders.note_block(sym, reason_code, reason)
    except Exception:
        pass
    rec: Dict[str, Any] = {
        "event":       "blocked",
        "sym":         sym,
        "tf":          tf,
        "signal_type": signal_type,
        "price":       price,
        "reason":      reason,
    }
    if rsi         is not None: rec["rsi"]        = round(rsi, 1)
    if adx         is not None: rec["adx"]        = round(adx, 1)
    if vol_x       is not None: rec["vol_x"]      = round(vol_x, 2)
    if daily_range is not None: rec["daily_range"] = round(daily_range, 2)
    if reason_code is not None: rec["reason_code"] = str(reason_code)
    if gate        is not None: rec["gate"] = str(gate)
    if slope_pct   is not None: rec["slope_pct"]   = round(float(slope_pct), 3)
    if macd_hist   is not None: rec["macd_hist"]   = round(float(macd_hist), 8)
    if ema20       is not None: rec["ema20"]       = round(float(ema20), 8)
    if ema50       is not None: rec["ema50"]       = round(float(ema50), 8)
    if ema200      is not None: rec["ema200"]      = round(float(ema200), 8)
    if price_edge_ema20_pct is not None:
        rec["price_edge_ema20_pct"] = round(float(price_edge_ema20_pct), 3)
    if atr_pct     is not None: rec["atr_pct"]     = round(float(atr_pct), 4)
    if ml_proba    is not None: rec["ml_proba"]    = round(float(ml_proba), 4)
    if ranker_top_gainer_prob is not None:
        rec["ranker_top_gainer_prob"] = round(float(ranker_top_gainer_prob), 4)
    if ranker_ev   is not None: rec["ranker_ev"]   = round(float(ranker_ev), 4)
    if ranker_quality_proba is not None:
        rec["ranker_quality_proba"] = round(float(ranker_quality_proba), 4)
    if ranker_final_score is not None:
        rec["ranker_final_score"] = round(float(ranker_final_score), 4)
    if candidate_score is not None:
        rec["candidate_score"] = round(float(candidate_score), 2)
    if score_floor is not None: rec["score_floor"] = round(float(score_floor), 2)
    if is_bull_day is not None: rec["is_bull_day"] = bool(is_bull_day)
    if btc_vs_ema50 is not None: rec["btc_vs_ema50"] = round(float(btc_vs_ema50), 4)
    if market_regime is not None: rec["market_regime"] = str(market_regime)
    if extra:
        # Merge but don't overwrite top-level keys
        for k, v in extra.items():
            if k not in rec and v is not None:
                rec[k] = v
    _write(rec)


def log_peak_risk_shadow(sym: str, tf: str, price: float,
                         entry_price: float, pnl_pct: float,
                         score: float, mode: Optional[str] = None,
                         **components) -> None:
    """P1.2 (2026-05-07): peak-risk shadow event for open position.

    Logged when _peak_risk_score crosses bucket thresholds (50/70/90).
    Components (rsi, price_edge_pct, macd_now, etc.) flow as kwargs.
    Used to validate detector before activating Phase 2 (TG alerts +
    trail tightening).

    Spec: docs/specs/features/peak-risk-shadow-spec.md
    """
    rec: Dict[str, Any] = {
        "event":        "peak_risk_shadow",
        "sym":          sym,
        "tf":           tf,
        "price":        price,
        "entry_price":  entry_price,
        "pnl_pct":      round(pnl_pct, 3),
        "score":        round(float(score), 1),
    }
    if mode is not None:
        rec["mode"] = str(mode)
    for k, v in (components or {}).items():
        if v is not None and k not in rec:
            try:
                if isinstance(v, (int, float)):
                    rec[k] = round(float(v), 4)
                else:
                    rec[k] = v
            except Exception:
                rec[k] = v
    _write(rec)


def log_surge_shadow_win(sym: str, tf: str, price: float,
                         selected_mode: str,
                         would_be_mode: str = "trend_surge",
                         **context) -> None:
    """P0.3 (2026-05-07): trend_surge precedence shadow counter.

    Bot is currently using `selected_mode` (e.g. "trend"), but if
    TREND_SURGE_PRECEDENCE_ENABLED were True, surge would have won and
    classified as `would_be_mode`. Used to gather acceptance evidence
    (≥5 events/7d) before flipping the flag.

    Spec: docs/specs/features/trend-surge-precedence-spec.md §4
    """
    rec: Dict[str, Any] = {
        "event":         "surge_shadow_win",
        "sym":           sym,
        "tf":            tf,
        "price":         price,
        "selected_mode": selected_mode,
        "would_be_mode": would_be_mode,
    }
    for k, v in (context or {}).items():
        if v is not None and k not in rec:
            rec[k] = v
    _write(rec)


def log_ranker_shadow(
    sym: str,
    tf: str,
    mode: str,
    price: float,
    candidate_score: float,
    score_floor: float,
    ranker_proba: float,
    ranker_threshold: float,
    bot_action: str,
    reason: str = "",
    ranker_final_score: Optional[float] = None,
    ranker_ev: Optional[float] = None,
    ranker_expected_return: Optional[float] = None,
    ranker_expected_drawdown: Optional[float] = None,
) -> None:
    rec: Dict[str, Any] = {
        "event": "ranker_shadow",
        "sym": sym,
        "tf": tf,
        "mode": mode,
        "price": round(price, 8),
        "candidate_score": round(candidate_score, 4),
        "score_floor": round(score_floor, 4),
        "ranker_proba": round(ranker_proba, 6),
        "ranker_threshold": round(ranker_threshold, 6),
        "ranker_take": bool(ranker_proba >= ranker_threshold),
        "bot_action": bot_action,
        "reason": reason,
    }
    if ranker_final_score is not None:
        rec["ranker_final_score"] = round(float(ranker_final_score), 6)
    if ranker_ev is not None:
        rec["ranker_ev"] = round(float(ranker_ev), 6)
    if ranker_expected_return is not None:
        rec["ranker_expected_return"] = round(float(ranker_expected_return), 6)
    if ranker_expected_drawdown is not None:
        rec["ranker_expected_drawdown"] = round(float(ranker_expected_drawdown), 6)
    _write(rec)


def log_cooldown(sym: str, tf: str, bars_remaining: int, first: bool = False) -> None:
    """
    Вход заблокирован кулдауном. Логируется только при first=True
    (первое срабатывание) чтобы не спамить одинаковыми записями.
    """
    if not first:
        return
    _write({
        "event":          "cooldown_start",
        "sym":            sym,
        "tf":             tf,
        "bars_remaining": bars_remaining,
    })


def log_reanalyze(n_confirmed: int, n_dropped: int,
                  dropped_symbols: list[str]) -> None:
    """Авто-реанализ: сколько монет подтверждено, сколько выпало."""
    _write({
        "event":          "reanalyze",
        "n_confirmed":    n_confirmed,
        "n_dropped":      n_dropped,
        "dropped_symbols":dropped_symbols,
    })
