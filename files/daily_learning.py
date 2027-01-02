"""
daily_learning.py — Daily Top Gainer Learning Pipeline

Orchestrates the full daily learning cycle:
  1. Fetch 24h tickers from Binance → identify top gainers
  2. Compute features for ALL watchlist symbols → add to dataset
  3. Resolve pending bandit decisions with actual top gainer data
  4. Train entry bandit on ALL symbols (universal learning)
  5. Retrain top_gainer_model (CatBoost)
  6. Evaluate bandit prediction accuracy
  7. Generate progress report → send to Telegram

Scheduled to run:
  - EOD full cycle at 00:30 UTC (after labels available)
  - Intraday snapshot at 06, 12, 18 UTC (features only, no labels)

Usage:
    python daily_learning.py              # full EOD cycle
    python daily_learning.py --snapshot   # intraday snapshot only
    python daily_learning.py --report     # report only (no training)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from backfill_top_gainer_dataset import (
    fetch_24hr_tickers,
    rank_gainers,
    compute_snapshot_features,
    DATASET_FILE,
    BINANCE_REST,
)
from strategy import fetch_klines

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("daily_learning")

ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
RUNTIME_DIR = WORKSPACE_ROOT / ".runtime"
REPORT_DIR = RUNTIME_DIR / "reports"
CHAT_IDS_FILE = ROOT / ".chat_ids"
PROGRESS_FILE = RUNTIME_DIR / "learning_progress.jsonl"


# ── Telegram ────────────────────────────────────────────────────────────────

def _load_chat_ids() -> list[int]:
    if not CHAT_IDS_FILE.exists():
        return []
    try:
        payload = json.loads(CHAT_IDS_FILE.read_text(encoding="utf-8-sig"))
    except Exception:
        return []
    out: list[int] = []
    for item in payload:
        try:
            out.append(int(item))
        except Exception:
            continue
    return sorted(set(out))


async def _send_telegram(text: str) -> None:
    # 2026-05-12: folded into the unified daily report (pipeline_notify.py).
    # Gating here, not at every call site, so /test commands and ad-hoc
    # invocations also respect the flag.
    if not bool(getattr(config, "DAILY_LEARNING_TELEGRAM_REPORTS_ENABLED", True)):
        log.info("daily_learning telegram disabled (DAILY_LEARNING_TELEGRAM_REPORTS_ENABLED=False)")
        return
    token = str(getattr(config, "TELEGRAM_BOT_TOKEN", "") or "").strip()
    if not token:
        log.warning("No TELEGRAM_BOT_TOKEN — skipping notification")
        return
    chat_ids = _load_chat_ids()
    if not chat_ids:
        log.warning("No chat IDs — skipping notification")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    timeout = aiohttp.ClientTimeout(total=20)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for chat_id in chat_ids:
            payload = {
                "chat_id": chat_id,
                "text": text[:4000],
                "disable_web_page_preview": True,
            }
            try:
                async with session.post(url, json=payload) as resp:
                    resp.raise_for_status()
            except Exception as exc:
                log.warning("Telegram send failed for %s: %s", chat_id, exc)


# ── Step 1: Collect today's data ────────────────────────────────────────────

async def _fetch_quote_volumes(session: aiohttp.ClientSession) -> Dict[str, float]:
    """
    Fetch 24h quote volume for all USDT pairs from the same spot endpoint used
    for labels (keeps universe consistent with rank_gainers). Applies the same
    SCAN_EXCLUDE filter. Returns {symbol: quoteVolume}. Best-effort: {} on error.
    """
    url = f"{BINANCE_REST}/api/v3/ticker/24hr"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status != 200:
                log.warning("quote-volume fetch returned %d", resp.status)
                return {}
            data = await resp.json()
    except Exception as e:
        log.warning("quote-volume fetch failed: %s", e)
        return {}

    import not_coins
    other = not_coins.load()          # tokenized shares and stablecoins (leader-labels-coins-only-0102-spec.md)
    out: Dict[str, float] = {}
    for t in data:
        sym = str(t.get("symbol", ""))
        if sym in other:
            continue
        if not sym.endswith("USDT"):
            continue
        if any(ex in sym for ex in config.SCAN_EXCLUDE):
            continue
        if sym in set(getattr(config, "LEARNING_UNIVERSE_EXTRA_EXCLUDE", [])):
            continue
        try:
            out[sym] = float(t.get("quoteVolume", 0.0))
        except (ValueError, TypeError):
            continue
    return out


async def build_learning_universe(
    session: aiohttp.ClientSession,
    watchlist: List[str],
) -> List[str]:
    """
    Learning universe = live watchlist UNION top-N USDT pairs by 24h quote volume
    (floored at LEARNING_UNIVERSE_MIN_QUOTE_VOL). DATA COLLECTION ONLY — this does
    not affect which symbols monitor.py trades. Falls back to the watchlist if the
    feature is disabled or volume data is unavailable.
    """
    if not bool(getattr(config, "LEARNING_UNIVERSE_ENABLED", False)):
        return list(watchlist)

    vols = await _fetch_quote_volumes(session)
    if not vols:
        log.warning("learning universe: no volume data, falling back to watchlist")
        return list(watchlist)

    top_n = int(getattr(config, "LEARNING_UNIVERSE_TOP_N", 300))
    min_vol = float(getattr(config, "LEARNING_UNIVERSE_MIN_QUOTE_VOL", 1_000_000.0))
    ranked = sorted(vols.items(), key=lambda kv: kv[1], reverse=True)
    by_volume = [s for s, v in ranked if v >= min_vol][:top_n]

    # Union: never drop a watchlist symbol (preserves live-relevant coverage),
    # watchlist first so collection order is stable/auditable.
    seen = set()
    universe: List[str] = []
    for s in list(watchlist) + by_volume:
        if s not in seen:
            seen.add(s)
            universe.append(s)
    log.info(
        "learning universe: %d symbols (watchlist=%d + top%d-by-vol>=%.0fM=%d new)",
        len(universe), len(watchlist), top_n, min_vol / 1e6,
        len(universe) - len(watchlist),
    )
    return universe


async def collect_today_snapshot(
    session: aiohttp.ClientSession,
) -> Dict:
    """
    Collect features + 24h returns for the LEARNING UNIVERSE (watchlist + top-N by
    volume — data collection only; live trading watchlist is unchanged).
    Returns dict with tickers, top gainers, and count of records logged.
    """
    tickers = await fetch_24hr_tickers(session)
    if not tickers:
        return {"status": "error", "error": "no tickers fetched"}

    top5, top10, top20, top50 = rank_gainers(tickers)
    watchlist = config.load_watchlist()
    universe = await build_learning_universe(session, watchlist)

    # BTC context
    btc_data = await fetch_klines(session, "BTCUSDT", "1h", limit=10)
    btc_ret_1h = 0.0
    btc_ret_4h = 0.0
    if btc_data is not None and len(btc_data) >= 5:
        btc_close = btc_data["c"].astype(float)
        i = len(btc_close) - 2
        btc_ret_1h = (btc_close[i] - btc_close[i - 1]) / btc_close[i - 1] * 100 if btc_close[i - 1] > 0 else 0
        btc_ret_4h = (btc_close[i] - btc_close[max(0, i - 4)]) / btc_close[max(0, i - 4)] * 100 if btc_close[max(0, i - 4)] > 0 else 0

    count = 0
    batch_size = 10
    for batch_start in range(0, len(universe), batch_size):
        batch = universe[batch_start:batch_start + batch_size]
        tasks = [
            compute_snapshot_features(session, sym, btc_ret_1h, btc_ret_4h)
            for sym in batch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for sym, result in zip(batch, results):
            if isinstance(result, Exception) or result is None:
                continue

            eod_return = tickers.get(sym, 0.0)
            record = {
                "ts": int(time.time() * 1000),
                "symbol": sym,
                "features": {k: round(v, 6) for k, v in result.items()},
                "label_top5": int(sym in top5),
                "label_top10": int(sym in top10),
                "label_top20": int(sym in top20),
                "label_top50": int(sym in top50),
                "eod_return_pct": round(eod_return, 4),
            }

            with open(DATASET_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

        await asyncio.sleep(0.5)

    # Coverage of the GLOBAL top-20 by the learning universe (honest recall base)
    top20_in_universe = [s for s in top20 if s in set(universe)]
    top20_in_watchlist = [s for s in top20 if s in set(watchlist)]
    top20_returns = {s: tickers.get(s, 0.0) for s in top20_in_universe}

    log.info(
        "Collected %d records (universe=%d). Global top20 covered: %d/%d universe, %d/%d watchlist",
        count, len(universe), len(top20_in_universe), len(top20),
        len(top20_in_watchlist), len(top20),
    )
    return {
        "status": "ok",
        "n_records": count,
        "n_universe": len(universe),
        "n_watchlist": len(watchlist),
        "top5": top5,
        "top10": top10,
        "top20": top20,
        "top20_in_universe": top20_in_universe,
        "top20_in_watchlist": top20_in_watchlist,
        "top20_returns": top20_returns,
    }


# ── Step 1b: keep the immutable label store current ─────────────────────────

def refresh_label_store() -> Dict:
    """Append the newly CLOSED UTC days to the immutable label store.

    Added 2026-09-21. The store was built once, on 2026-08-17, and ends at
    2026-08-16; nothing ever extended it. Two things read it and both degraded
    without a single error:

      * top_gainer training joins immutable labels onto the dataset, and kept
        exactly 106 507 rows on every one of 34 nights while 26 534 newer rows
        were dropped -- the model retrained daily on frozen data;
      * the North Star's primary value needs winner-days inside its 14-day
        window. From 2026-08-30 there were none, and `primary = res_imm or
        res_top20` quietly published the old rolling-24h metric under the same
        job (see _compute_early_capture.py).

    build_global_labels.py never touches an existing (symbol, day) record and
    skips an unfinished day, so re-running over a 30-day window is idempotent:
    it only appends what has newly closed. Best effort -- a failure is logged
    and the cycle continues, and the freshness table then reports the store as
    stale instead of the cycle pretending it worked.
    """
    try:
        import subprocess, sys
        from pathlib import Path
        files_dir = Path(__file__).resolve().parent
        cmd = [sys.executable, str(files_dir / "build_global_labels.py"), "--days", "30"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800,
                              encoding="utf-8", errors="replace")
        tail = (proc.stdout or "").strip().splitlines()[-3:]
        if proc.returncode != 0:
            log.error("label store refresh failed (exit %s): %s",
                      proc.returncode, (proc.stderr or "")[-400:])
            return {"status": "error", "stderr": (proc.stderr or "")[-400:]}
        log.info("label store refreshed: %s", " | ".join(tail)[:300])
        out = {"status": "ok", "tail": tail}
        # Intraday tier: hourly timing for the move-relative North Star. Built
        # from the long 1h store, which the 06:20 task refreshes -- at 02:30 the
        # day just closed is still partial there, so this tier lags one day.
        try:
            import json, io
            import label_store as LS
            wl = json.load(io.open(files_dir / "watchlist.json", encoding="utf-8"))
            wl = wl if isinstance(wl, list) else wl.get("symbols", wl)
            since = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
            res = LS.build_intraday_from_store(wl, since_day=since)
            log.info("intraday label tier: %s", {k: v for k, v in res.items() if k != "path"})
            out["intraday"] = res
        except Exception as e:
            log.error("intraday label tier failed: %s", e)
        return out
    except Exception as e:
        log.error("label store refresh exception: %s", e)
        return {"status": "error", "error": str(e)}


# ── Step 2: Resolve bandit + train ──────────────────────────────────────────

def resolve_and_train(top_gainer_syms: List[str]) -> Dict:
    """
    Resolve pending decisions, then run full offline training.
    Returns combined results.
    """
    from offline_rl import run_offline_training

    results = {}

    # 2026-09-21: the "resolve pending bandit decisions" step was removed. It
    # raised (21,21) vs (18,18) on every one of 99+ nights since 2026-06-01 and
    # never resolved a single decision; the entry bandit is rebuilt from the
    # dataset each night, so nothing it wrote would have survived anyway.

    # Refresh impulse_speed regime-curtail state (auto-revive): pause the mode
    # while its trailing realized pnl is negative, re-enable when positive.
    try:
        from impulse_speed_curtail import compute_and_write as _ic_compute
        _ic_rec = _ic_compute()
        results["impulse_speed_curtail"] = {
            "curtailed": _ic_rec.get("curtailed"),
            "trailing_mean_pnl": _ic_rec.get("trailing_mean_pnl"),
            "n_trades": _ic_rec.get("n_trades"),
        }
        log.info("impulse_speed curtail: curtailed=%s trailing_pnl=%s n=%s",
                 _ic_rec.get("curtailed"), _ic_rec.get("trailing_mean_pnl"),
                 _ic_rec.get("n_trades"))
    except Exception as e:
        log.error("impulse_speed curtail refresh failed: %s", e)

    # Run full offline training (includes universal entry bandit)
    try:
        train_results = run_offline_training()
        results.update(train_results)
    except Exception as e:
        log.error("Offline training failed: %s", e)
        results["training_error"] = str(e)

    return results


# ── Step 3: Retrain top_gainer_model ────────────────────────────────────────

def retrain_top_gainer_model() -> Dict:
    """Retrain the CatBoost top gainer model on accumulated dataset."""
    try:
        from train_top_gainer import train_and_save
        result = train_and_save()
        log.info("Top gainer model retrained: %s", result.get("status"))
        return result
    except ImportError:
        log.warning("train_top_gainer module not available")
        return {"status": "skipped", "reason": "module_not_found"}
    except Exception as e:
        log.error("Top gainer model retrain failed: %s", e)
        return {"status": "error", "error": str(e)}


def retrain_ml_signal_model() -> Dict:
    """
    19.04.2026: retrain per-segment ML signal model nightly so it doesn't
    go stale (was last refreshed manually). Reads ml_dataset.jsonl,
    writes ml_signal_model.json + ml_signal_report.json.
    """
    try:
        import subprocess, sys
        from pathlib import Path
        files_dir = Path(__file__).resolve().parent
        cmd = [
            sys.executable,
            str(files_dir / "ml_signal_model.py"),
            "--dataset", str(files_dir / "ml_dataset.jsonl"),
            "--model-out", str(files_dir / "ml_signal_model.json"),
            "--report-out", str(files_dir / "ml_signal_report.json"),
        ]
        # 1800, not 600: the peak label resolves every row against klines, and
        # on 2026-09-08 that pushed the first post-switch run past the old limit
        # (measured warm: 221s, of which 146s was kline I/O). The peak cache below
        # removes most of that cost; this margin covers a cold cache under load.
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            log.error("ml_signal_model retrain failed: %s", proc.stderr[-500:])
            return {"status": "error", "stderr": proc.stderr[-500:]}
        log.info("ml_signal_model retrained")
        # Read the report to surface delta
        try:
            import json, io
            r = json.load(io.open(files_dir / "ml_signal_report.json", encoding="utf-8"))
            imp = r.get("improvement_delta", {})
            return {"status": "ok", "ret5_delta": imp.get("ret5_avg_delta"),
                    "wr_delta": imp.get("win_rate_delta")}
        except Exception:
            return {"status": "ok"}
    except Exception as e:
        log.error("ml_signal_model retrain exception: %s", e)
        return {"status": "error", "error": str(e)}


def retrain_ml_goal_shadow() -> Dict:
    """GOAL-label ML model in SHADOW (ml-goal-shadow-1012-spec.md): retrained nightly
    after the live gate model; best-effort, never breaks the cycle."""
    try:
        import config as _cfg
        if not getattr(_cfg, "ML_GOAL_SHADOW_ENABLED", False):
            return {"status": "disabled"}
        import subprocess, sys
        from pathlib import Path
        files_dir = Path(__file__).resolve().parent
        proc = subprocess.run([sys.executable, str(files_dir / "ml_goal_shadow.py")],
                              capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            log.error("ml_goal_shadow retrain failed: %s", proc.stderr[-500:])
            return {"status": "error", "stderr": proc.stderr[-500:]}
        log.info("ml_goal_shadow retrained: %s", proc.stdout.strip()[-300:])
        return {"status": "ok"}
    except Exception as e:
        log.error("ml_goal_shadow retrain exception: %s", e)
        return {"status": "error", "error": str(e)}


def retrain_ml_candidate_ranker() -> Dict:
    """
    19.04.2026: retrain candidate ranker nightly. Was a constant predictor
    (tree_count=1, importance=0) until eval_metric/early_stopping fix.
    """
    try:
        import subprocess, sys
        from pathlib import Path
        files_dir = Path(__file__).resolve().parent
        cmd = [sys.executable, str(files_dir / "ml_candidate_ranker.py")]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                              cwd=str(files_dir))
        if proc.returncode != 0:
            log.error("ml_candidate_ranker retrain failed: %s", proc.stderr[-500:])
            return {"status": "error", "stderr": proc.stderr[-500:]}
        log.info("ml_candidate_ranker retrained")
        try:
            import json, io
            r = json.load(io.open(files_dir / "ml_candidate_ranker_report.json", encoding="utf-8"))
            imp = r.get("improvement_delta", {})
            return {"status": "ok", "ret5_delta": imp.get("ret5_avg_delta"),
                    "ev_delta": imp.get("ev_avg_delta")}
        except Exception:
            return {"status": "ok"}
    except Exception as e:
        log.error("ml_candidate_ranker retrain exception: %s", e)
        return {"status": "error", "error": str(e)}


def refresh_rl_memory() -> Dict:
    """
    19.04.2026: rl_memory.jsonl was stale (live monitor doesn't write to it).
    Backfill from bot_events.jsonl entry/exit pairs so CMA-ES optimizer has
    fresh experiences to work with on the next cycle.
    """
    try:
        from rl_bootstrap import bootstrap
        n = bootstrap(events_file="bot_events.jsonl", run_optimize=False)
        log.info("rl_memory refreshed: +%d experiences", n)
        return {"status": "ok", "new_experiences": n}
    except Exception as e:
        log.error("rl_memory refresh failed: %s", e)
        return {"status": "error", "error": str(e)}


# ── Step 4: Build progress report ──────────────────────────────────────────

def build_progress_report(
    collect_result: Dict,
    train_result: Dict,
    model_result: Dict,
) -> str:
    """Build human-readable progress report for Telegram."""
    now = datetime.now(timezone.utc)
    lines = [f"Daily Learning Report — {now.strftime('%Y-%m-%d %H:%M UTC')}"]
    lines.append("")

    # Collection
    cr = collect_result
    if cr.get("status") == "ok":
        n_uni = cr.get("n_universe", cr.get("n_watchlist", 0))
        lines.append(f"Data: {cr['n_records']}/{n_uni} symbols collected (watchlist={cr.get('n_watchlist', 0)})")
        top20 = cr.get("top20", [])
        top20_uni = cr.get("top20_in_universe", [])
        top20_wl = set(cr.get("top20_in_watchlist", []))
        if top20:
            lines.append(
                f"Global top20 coverage: {len(top20_uni)}/{len(top20)} universe, "
                f"{len(top20_wl)}/{len(top20)} watchlist"
            )
        top20_ret = cr.get("top20_returns", {})
        if top20_uni:
            lines.append(f"Top20 captured ({len(top20_uni)}):")
            for s in sorted(top20_uni, key=lambda x: top20_ret.get(x, 0), reverse=True)[:10]:
                tag = "" if s in top20_wl else "  (universe-only)"
                lines.append(f"  {s:<14} {top20_ret.get(s, 0):+.1f}%{tag}")
    else:
        lines.append(f"Data collection: {cr.get('error', 'failed')}")

    lines.append("")

    # Training
    eb = train_result.get("entry_bandit", {})
    if eb.get("status") == "ok":
        lines.append("Entry Bandit Training:")
        lines.append(f"  samples: {eb.get('n_universal_samples', 0)} universal + {eb.get('n_signal_samples', 0)} signal")
        lines.append(f"  top gainers: {eb.get('n_universal_top_gainers', 0)} universal + {eb.get('n_signal_top_gainers', 0)} signal")
        lines.append(f"  days: {eb.get('n_days', 0)}  total_updates: {eb.get('total_updates', 0)}")
        stats = eb.get("arm_stats", [])
        for s in stats:
            lines.append(f"  [{s['name']}] n={s['n_updates']}  theta_norm={s['theta_norm']}  bias={s['bias_est']}")

    # Bandit diagnostic. This runs after fitting on the same accumulated data;
    # never present it as holdout accuracy or as live capability.
    ba = train_result.get("bandit_accuracy", {})
    if ba.get("status") == "ok":
        _oos = ba.get("evaluation_scope") == "out_of_sample_time_holdout"
        lines.append("")
        if _oos:
            lines.append(
                f"Bandit (OUT-OF-SAMPLE, trained on {ba.get('train_days', '?')} earlier "
                f"days, label={ba.get('label', '?')}):")
        else:
            lines.append(
                f"Bandit Post-fit Diagnostic (IN-SAMPLE, not achievement; "
                f"scope={ba.get('evaluation_scope', 'unknown')}):")
        lines.append(f"  recall@20: {ba['overall_recall_top20']*100:.1f}% ({ba['total_top20_enter']}/{ba['total_top20']})")
        lines.append(
            f"  ENTER rate: {ba.get('action_rate', 0)*100:.1f}% "
            f"({ba.get('total_enter', 0)}/{ba.get('total_rows', 0)}) | "
            f"top20 base: {ba.get('base_rate', 0)*100:.1f}% | "
            f"recall lift vs action-rate: {ba.get('lift', 0):.2f}x | "
            f"precision: {ba.get('precision', 0)*100:.1f}%"
        )
        lines.append(f"  UCB gap: top_gainers={ba['avg_ucb_gap_top_gainers']:+.4f}  others={ba['avg_ucb_gap_non_top']:+.4f}")
        lines.append(f"  separation: {ba['ucb_separation']:+.4f} (higher = better discrimination)")
        daily = ba.get("daily", [])
        if daily:
            lines.append("  Per day:")
            for d in daily[:7]:
                lines.append(f"    {d['day']}: recall={d['recall_top20']*100:.0f}% ({d['n_top20_enter']}/{d['n_top20']})")

    lines.append("")

    # Model retrain
    if model_result.get("status") == "ok":
        lines.append("")
        lines.append("Top Gainer Model Retrained:")
        for k in ["n_records", "auc_top20", "recall_at_03_top20", "precision_at_03_top20"]:
            if k in model_result:
                lines.append(f"  {k}: {model_result[k]}")
        lines.append("  ⚠ label=current 24h leaderboard at snapshot; "
                     "tg_return_since_open can encode it. AUC is diagnostic, "
                     "not proof of forecasting the final leaderboard.")

    return "\n".join(lines)


# ── Step 5: Save progress ──────────────────────────────────────────────────

def save_progress(
    collect_result: Dict,
    train_result: Dict,
    model_result: Dict,
) -> None:
    """Append progress record to learning_progress.jsonl for trend tracking."""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    ba = train_result.get("bandit_accuracy", {})
    eb = train_result.get("entry_bandit", {})
    _top20 = collect_result.get("top20", [])
    _eval_days = [str(d["day"]) for d in (ba.get("daily") or [])
                  if isinstance(d, dict) and d.get("day")]
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "n_collected": collect_result.get("n_records", 0),
        "n_universe": collect_result.get("n_universe", 0),
        "n_top20_global": len(_top20),
        "n_top20_in_universe": len(collect_result.get("top20_in_universe", [])),
        "n_top20_in_watchlist": len(collect_result.get("top20_in_watchlist", [])),
        "bandit_recall_top20": ba.get("overall_recall_top20"),
        "bandit_evaluation_scope": ba.get("evaluation_scope"),
        "bandit_action_rate": ba.get("action_rate"),
        "bandit_top20_base_rate": ba.get("base_rate"),
        "bandit_recall_lift": ba.get("lift"),
        "bandit_precision": ba.get("precision"),
        "bandit_ucb_separation": ba.get("ucb_separation"),
        # The recall's denominator and the days it was graded on, so a trend
        # can print n and compare only disjoint evaluation windows (TH-01,
        # TH-05; learning-progress-comparable-1118-spec.md). Absent before
        # 2026-11-19.
        "bandit_n_positive": ba.get("total_positive"),
        "bandit_eval_first_day": min(_eval_days) if _eval_days else None,
        "bandit_eval_last_day": max(_eval_days) if _eval_days else None,
        # Which label produced the numbers above. Rows written before
        # 2026-08-13 used `label_top20`, whose positives were mostly days
        # already over — their recall is not comparable with what follows.
        "bandit_label": ba.get("label"),
        "bandit_n_dropped_decided": eb.get("n_dropped_decided"),
        "bandit_total_updates": eb.get("total_updates"),
        "bandit_n_universal": eb.get("n_universal_samples", 0),
        "bandit_n_signal": eb.get("n_signal_samples", 0),
        "model_status": model_result.get("status"),
        "model_auc_top20": model_result.get("auc_top20"),
        "model_evaluation_scope": model_result.get("evaluation_scope"),
        "model_label_timing": model_result.get("label_timing"),
        "model_label_encoding_features": model_result.get("label_encoding_features"),
    }
    with PROGRESS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ── Main orchestrator ──────────────────────────────────────────────────────

async def run_full_cycle(
    *,
    retrain_model: bool = True,
    send_telegram: bool = True,
) -> Dict:
    """
    Full daily learning cycle:
      1. Collect features + returns for all watchlist symbols
      2. Resolve pending bandit decisions
      3. Train entry bandit (universal)
      4. Optionally retrain top_gainer_model
      5. Evaluate bandit accuracy
      6. Generate + send progress report
    """
    log.info("=== Daily Learning Cycle START ===")

    # Step 1: Collect
    async with aiohttp.ClientSession() as session:
        collect_result = await collect_today_snapshot(session)

    # Step 1b: extend the immutable label store BEFORE anything trains on it
    label_result = refresh_label_store()

    # Step 2+3: Resolve + Train
    top20 = collect_result.get("top20", [])
    train_result = resolve_and_train(top20)

    # Step 4: Model retrain
    model_result = {}
    if retrain_model:
        # 2026-10-05 (model-health-1005-spec.md): one run manifest per retrain --
        # model hash before/after, git HEAD, config hash, dataset size, result.
        # Best-effort like the retrains themselves; a manifest never breaks a cycle.
        mh, files_dir = None, Path(__file__).resolve().parent
        try:
            import config as _cfg
            if getattr(_cfg, "MODEL_HEALTH_ENABLED", False):
                import model_health as mh
        except Exception as e:
            log.warning("model_health unavailable: %s", e)
        plan = (("top_gainer_model", "top_gainer_model.json", "top_gainer_dataset.jsonl"),
                ("ml_signal_model", "ml_signal_model.json", "ml_dataset.jsonl"),
                ("ml_candidate_ranker", "ml_candidate_ranker.json", "critic_dataset.jsonl"))
        before = {n: (mh.sha256_file(files_dir / m) if mh else None) for n, m, _ in plan}
        model_result = retrain_top_gainer_model()
        # 19.04.2026: also refresh ml_signal_model, candidate ranker, rl_memory.
        # All best-effort — failures don't break the cycle.
        sig_result = retrain_ml_signal_model()
        # Before the long steps: the live ML goal gate drops to the old rule when this model's floor is over 36 h old
        # (goal-model-order-1223-spec.md; on 2026-12-22 it waited 17 h for the ranker and rl_memory).
        goal_result = retrain_ml_goal_shadow()    # ml-goal-shadow-1012-spec.md
        rk_result = retrain_ml_candidate_ranker()
        mem_result = refresh_rl_memory()
        model_result["ml_signal_model"] = sig_result
        model_result["ml_goal_shadow"] = goal_result
        model_result["ml_candidate_ranker"] = rk_result
        model_result["rl_memory"] = mem_result
        if mh:
            results = {"top_gainer_model": {k: v for k, v in model_result.items()
                                            if not isinstance(v, dict)},
                       "ml_signal_model": sig_result, "ml_candidate_ranker": rk_result}
            for n, m, ds in plan:
                mh.record_retrain(n, files_dir / m, before[n], dataset_path=files_dir / ds,
                                  result=results.get(n))

    # Step 5: Report
    report_text = build_progress_report(collect_result, train_result, model_result)
    # A retrain that fails logs an ERROR and the cycle carries on, so a stalled
    # model can sit unnoticed for weeks (it sat one day on 2026-09-08 only
    # because someone asked). Printing the freshness table into the nightly
    # report puts every learning input's age in front of whoever reads it.
    try:
        import artifact_freshness  # noqa: PLC0415
        report_text += chr(10) * 2 + artifact_freshness.render(artifact_freshness.check())
    except Exception as exc:
        log.error("artifact freshness check failed: %s", exc)
    log.info("\n%s", report_text)

    # Save report
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    report_path = REPORT_DIR / f"daily_learning_{today}.txt"
    report_path.write_text(report_text, encoding="utf-8")

    # Save progress for trend tracking
    save_progress(collect_result, train_result, model_result)

    # Telegram
    if send_telegram:
        await _send_telegram(report_text)

    log.info("=== Daily Learning Cycle DONE ===")
    return {
        "collect": collect_result,
        "train": train_result,
        "model": model_result,
        "report_path": str(report_path),
    }


async def run_snapshot_only() -> Dict:
    """Intraday snapshot: collect features + returns, no training."""
    log.info("=== Intraday Snapshot START ===")
    async with aiohttp.ClientSession() as session:
        result = await collect_today_snapshot(session)
    log.info("=== Intraday Snapshot DONE: %d records ===", result.get("n_records", 0))
    return result


async def run_report_only() -> None:
    """Generate and send report without training."""
    from offline_rl import evaluate_bandit_accuracy
    ba = evaluate_bandit_accuracy(n_recent_days=7)

    lines = [f"Bandit Status Report — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"]
    lines.append("")
    if ba.get("status") == "ok":
        lines.append("post-fit diagnostic (IN-SAMPLE; not achievement)")
        lines.append(f"recall@20: {ba['overall_recall_top20']*100:.1f}% ({ba['total_top20_enter']}/{ba['total_top20']})")
        lines.append(f"ENTER rate: {ba.get('action_rate', 0)*100:.1f}% | "
                     f"base rate: {ba.get('base_rate', 0)*100:.1f}% | "
                     f"lift: {ba.get('lift', 0):.2f}x | "
                     f"precision: {ba.get('precision', 0)*100:.1f}%")
        lines.append(f"UCB separation: {ba['ucb_separation']:+.4f}")
        daily = ba.get("daily", [])
        for d in daily[:7]:
            lines.append(f"  {d['day']}: recall={d['recall_top20']*100:.0f}% ({d['n_top20_enter']}/{d['n_top20']})")
    else:
        lines.append(f"Status: {ba.get('status')}")

    # Progress trend
    if PROGRESS_FILE.exists():
        recent = []
        for line in PROGRESS_FILE.read_text(encoding="utf-8").strip().splitlines()[-7:]:
            try:
                recent.append(json.loads(line))
            except Exception:
                pass
        if recent:
            lines.append("")
            lines.append("Learning Progress (last 7):")
            for r in recent:
                recall = r.get("bandit_recall_top20")
                sep = r.get("bandit_ucb_separation")
                ts = r.get("ts", "")[:10]
                recall_str = f"{recall*100:.0f}%" if recall is not None else "n/a"
                sep_str = f"{sep:+.3f}" if sep is not None else "n/a"
                lines.append(f"  {ts}: recall={recall_str}  sep={sep_str}")

    text = "\n".join(lines)
    log.info("\n%s", text)
    await _send_telegram(text)


# ── CLI ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Daily Top Gainer Learning Pipeline")
    parser.add_argument("--snapshot", action="store_true", help="Intraday snapshot only (no training)")
    parser.add_argument("--report", action="store_true", help="Report only (no collection/training)")
    parser.add_argument("--no-telegram", action="store_true", help="Skip Telegram notification")
    parser.add_argument("--no-model-retrain", action="store_true", help="Skip top_gainer_model retraining")
    args = parser.parse_args()

    if args.report:
        asyncio.run(run_report_only())
        return 0

    if args.snapshot:
        result = asyncio.run(run_snapshot_only())
        return 0 if result.get("status") == "ok" else 1

    result = asyncio.run(run_full_cycle(
        retrain_model=not args.no_model_retrain,
        send_telegram=not args.no_telegram,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
