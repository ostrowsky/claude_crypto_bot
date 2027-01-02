"""Pipeline Orchestrator — единственная точка входа для расписания.

Запускает все слои в правильной последовательности.

Режимы:
    --daily   (default): L1 health -> L4 shadow snapshot -> L5 critic -> L7 monitor
    --weekly:            всё что daily + L2 hypotheses -> L3 validate each
    --bootstrap:         как weekly, но с --min-persistent-days 1 (для bootstrap <7d данных)

Usage:
    pyembed\\python.exe files\\pipeline_run.py --daily
    pyembed\\python.exe files\\pipeline_run.py --weekly
    pyembed\\python.exe files\\pipeline_run.py --bootstrap

Exit codes:
    0 — все слои отработали (даже если L2 не выдал гипотез)
    1 — фатальная ошибка хоть в одном слое (script crash, не verdict)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import config
import pipeline_lib as PL

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ORCH_DIR = PL.PIPELINE / "orch"
ORCH_DIR.mkdir(parents=True, exist_ok=True)

# report_metrics_daily.py runs nine scripts inside its own budget
# (DEFAULT_BUDGET_SEC) and writes its row before that budget ends. This
# timeout must sit above the budget: at 600 s it killed the script every
# morning from 2026-10-12 to 10-19 before it could write anything.
L0_METRICS_TIMEOUT_SEC = 1800


def run_step(name: str, args: list[str], timeout: int = 300) -> dict:
    started = time.time()
    print(f"[orch] === {name} ===")
    print(f"[orch] cmd: {' '.join(args)}")
    try:
        res = subprocess.run(
            args, cwd=PL.REPO_ROOT, capture_output=True, text=True,
            timeout=timeout, encoding="utf-8", errors="replace",
        )
        duration = time.time() - started
        ok = res.returncode == 0
        print(f"[orch] {name} returncode={res.returncode} duration={duration:.1f}s")
        # Print last lines of stdout to give operator a glimpse without flooding
        last = "\n".join(res.stdout.splitlines()[-10:])
        if last:
            print(f"[orch] tail-stdout:\n{last}")
        if res.stderr.strip():
            last_err = "\n".join(res.stderr.splitlines()[-5:])
            print(f"[orch] tail-stderr:\n{last_err}")
        return {
            "step": name, "ok": ok, "returncode": res.returncode,
            "duration_sec": round(duration, 2),
            "stdout_tail": last, "stderr_tail": res.stderr[-500:],
        }
    except subprocess.TimeoutExpired:
        # Printed: for eight days the log showed only "cmd:" and then the next
        # step, so a step killed every morning read as one that ran.
        print(f"[orch] {name} TIMEOUT after {timeout}s -- killed, its output is lost")
        return {"step": name, "ok": False, "error": "timeout", "duration_sec": timeout}
    except OSError as e:
        print(f"[orch] {name} failed to start: {e}")
        return {"step": name, "ok": False, "error": str(e)}


def labels_ready(today: str, day_counts: dict) -> bool:
    """Yesterday is in the label store almost as fully as the day before it."""
    d = datetime.strptime(today, "%Y-%m-%d")
    last, before = (day_counts.get((d - timedelta(days=i)).strftime("%Y-%m-%d"), 0) for i in (1, 2))
    return last > 0 and last >= .95 * before


def wait_for_labels(max_min: float, counts=None, sleep=time.sleep, clock=time.monotonic) -> dict:
    """After a missed start the report and the nightly learning begin together (leader-labels-coins-only-0102-spec.md)."""
    if counts is None:
        import label_store as LS
        counts = lambda: LS.coverage_by_day(LS.LabelStore().records())          # noqa: E731
    today, t0, ready = datetime.now(timezone.utc).strftime("%Y-%m-%d"), clock(), False
    while True:
        try:
            ready = labels_ready(today, counts())
        except Exception as e:                  # the file is being written, or there is none: look again
            print(f"[orch] labels: {type(e).__name__}: {e}")
        if ready or clock() - t0 >= 60 * max_min:
            break
        sleep(60)
    s = clock() - t0
    print(f"[orch] labels of yesterday {'ready' if ready else 'NOT ready'} after {s:.0f}s")
    return {"step": "wait labels", "ok": ready, "returncode": 0 if ready else 1, "duration_sec": round(s, 2), "stdout_tail": "", "stderr_tail": ""}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--daily", action="store_true", help="L1+L4+L5+L7")
    g.add_argument("--weekly", action="store_true", help="daily + L2 hypotheses + L3 validate")
    g.add_argument("--bootstrap", action="store_true", help="weekly with min-persistent=1")
    ap.add_argument("--run-evaluator", action="store_true",
                    help="also run _run_signal_evaluator.py (slow ~3 min)")
    args = ap.parse_args()

    if not (args.daily or args.weekly or args.bootstrap):
        args.daily = True

    started = datetime.now(timezone.utc)
    results = []

    py = str(PL.PYEMBED)
    files = str(PL.FILES_DIR)

    results.append(wait_for_labels(float(getattr(config, "PIPELINE_WAIT_LABELS_MIN", 0))))

    # L0 — canonical metrics (North Star + business metrics).
    # MUST run before L1: bot_health_report.py reads metrics_daily_latest
    # for the North Star value. Historically report_metrics_daily.py was
    # created (2026-05-02) but never scheduled — metrics_daily.jsonl went
    # 16 days stale, making the project's primary success metric invisible
    # and Q1 of the progress analyzer unanswerable. Wiring it as the first
    # daily step closes that data-honesty gap (CLAUDE.md §0).
    # Runs at ~01:00 UTC, ~30 min after the EOD learning job (00:30 UTC)
    # resolves critic_dataset labels, so the backtests see fresh outcomes.
    results.append(run_step(
        "L0 metrics", [py, f"{files}/report_metrics_daily.py"],
        timeout=L0_METRICS_TIMEOUT_SEC))

    # L1 — daily health
    l1_args = [py, f"{files}/bot_health_report.py"]
    if args.run_evaluator:
        l1_args.append("--run-evaluator")
    results.append(run_step("L1 health", l1_args, timeout=600))

    # L4 — shadow snapshot
    results.append(run_step("L4 shadow", [py, f"{files}/pipeline_shadow.py", "--window-days", "7"]))

    # L5 — blind critic for any unevaluated decisions
    results.append(run_step("L5 critic", [py, f"{files}/pipeline_blind_critic.py", "--all-pending"]))

    # L4 sim refresh — re-run counterfactual sim for every pending hypothesis
    # daily, NOT just weekly. The dataset (critic_dataset.jsonl) grows every
    # day via the EOD learning job, so yesterday's verdict can flip. Skipping
    # this in daily means the operator sees stale numbers in Telegram.
    # Cost: ~5 sec/hypothesis × usually <=3 pending = under 20 sec.
    for hp in sorted(PL.HYPOTHESES.glob("h-*.json")):
        h = PL.read_json(hp) or {}
        if h.get("status") != "pending_validation":
            continue
        hid = h.get("hypothesis_id")
        if not hid:
            continue
        results.append(run_step(
            f"L4 refresh {hid}",
            [py, f"{files}/pipeline_shadow.py", "--simulate-from-hypothesis", hid,
             "--window-days", "60", "--min-events", "30"],
            timeout=300,
        ))

    # L7 — monitor (legacy naive before/after — keep for backward compat)
    results.append(run_step("L7 monitor", [py, f"{files}/pipeline_monitor.py", "--check-after-days", "7"]))

    # Drift detection (RM-14) — KS test on ranker_proba etc. distributions.
    # Cheap (sub-second) and catches market-regime shift BEFORE recall@20
    # collapses. Drift reports go to .runtime/pipeline/drift/.
    results.append(run_step("drift", [py, f"{files}/pipeline_drift.py"]))
    # 2026-10-05 (model-health-1005-spec.md): the KS step above says "drift" on
    # 164 of 166 runs and nobody reads it. model_health measures drift by effect
    # size (PSI) and whether ml_proba still ranks candidates (IC vs ret_10);
    # notify prints its block. Honours MODEL_HEALTH_ENABLED.
    results.append(run_step("model health", [py, f"{files}/model_health.py"], timeout=900))

    # Attribution — normalised delta + bootstrap CI for every approved decision
    # that has both a pinned baseline and >= 4 post-apply health reports.
    # Skips silently for fresh decisions ("needs_data" verdict).
    results.append(run_step("attribution", [py, f"{files}/pipeline_attribution.py", "--all-due", "--days-after", "14"]))

    # Improvement agent, 2026-09-29 (agent-tasks-0929-spec.md): where the bot
    # lost yesterday's winners, and the pre-registered readouts of live changes.
    # Both before notify, which prints them. Each honours its own flag.
    results.append(run_step("incidents", [py, f"{files}/incident_analyst.py"], timeout=600))
    # 2026-10-01: nine delisted pairs sat in the watchlist for 45-533 days unseen
    results.append(run_step("watchlist liveness", [py, f"{files}/watchlist_liveness.py"], timeout=300))
    # 2026-10-21: the pre-registered oi_1h recheck (LEADER-POSITIONING-OI) needs the
    # 15m grid; it runs here with its own timeout and does nothing before its due date,
    # readouts.py then only reads its result file.
    results.append(run_step("leader positioning oi",
                            [py, f"{files}/_readout_leader_positioning_oi.py", "--if-due"], timeout=1500))
    results.append(run_step("readouts", [py, f"{files}/readouts.py"], timeout=900))

    # Telegram delivery — sends today's L1 health.tg.txt + brief attribution
    # block. Idempotent by day via tg_send_dedup.json. Silently no-ops if
    # token/chat_ids/health report are missing — never blocks the orchestrator.
    results.append(run_step("notify", [py, f"{files}/pipeline_notify.py"]))

    if args.weekly or args.bootstrap:
        l2_args = [py, f"{files}/pipeline_hypothesis.py", "--window-days", "7", "--max", "3"]
        if args.bootstrap:
            l2_args += ["--min-persistent-days", "1"]
        results.append(run_step("L2 hypotheses", l2_args))

        # L3 — validate each fresh hypothesis (status=pending_validation)
        for hp in sorted(PL.HYPOTHESES.glob("h-*.json")):
            h = PL.read_json(hp) or {}
            if h.get("status") != "pending_validation":
                continue
            results.append(run_step(
                f"L3 validate {h.get('hypothesis_id')}",
                [py, f"{files}/pipeline_validator.py", "--hypothesis-file", str(hp)],
                timeout=1200,   # goal/exit validators replay the maximum period (2026-09-29)
            ))

        # Weekly does NOT need to re-sim — the daily step above already
        # refreshes every pending hypothesis. This loop used to duplicate it.

    finished = datetime.now(timezone.utc)
    summary = {
        "run_id": f"orch-{started.strftime('%Y-%m-%dT%H%M%SZ')}",
        "mode": "weekly" if args.weekly else ("bootstrap" if args.bootstrap else "daily"),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_sec": round((finished - started).total_seconds(), 2),
        "n_steps": len(results),
        "n_failed": sum(1 for r in results if not r.get("ok")),
        "steps": results,
    }
    out = ORCH_DIR / f"{summary['run_id']}.json"
    PL.write_json(out, summary)
    print()
    print(f"[orch] done: {summary['n_steps']} steps, {summary['n_failed']} failed, {summary['duration_sec']}s")
    print(f"[orch] wrote {out}")
    sys.exit(1 if summary["n_failed"] > 0 else 0)


if __name__ == "__main__":
    main()
