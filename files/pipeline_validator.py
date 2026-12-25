"""L3 — Backtest Validator (numerical config diffs).

Принимает hypothesis с `config_key` + `diff` и валидирует на ≥60 дней истории.

Архитектура — dispatcher:
  - для каждого config_key (или семейства gate_*) есть свой validator-функция
  - validator делает Pareto sweep вокруг proposed value, считает recall@20 + Sharpe×√n
  - возвращает структуру validation_report, которая прикрепляется к hypothesis

Reject criteria (общие, могут переопределяться per-validator):
  - recall@20 на hold-out 14 дней падает > 2pp → REJECT
  - Sharpe×√n не растёт vs current → REJECT
  - delta вне expected_delta range → WARNING (но не reject)

Если validator для config_key не зарегистрирован — emit `pending_manual_validation`
с инструкцией: какой backtest скрипт надо написать.

Usage:
    pyembed\\python.exe files\\pipeline_validator.py --hypothesis h-2026-05-11-foo
    pyembed\\python.exe files\\pipeline_validator.py --hypothesis-file path/to/h.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pipeline_lib as PL


REJECT_RECALL_DROP_PP = 0.02       # > 2pp recall@20 drop = reject
REJECT_IF_SHARPE_NOT_IMPROVED = True
GRID_POINTS = 5
HOLDOUT_DAYS = 14
BACKTEST_DAYS = 60


# ---------------------------------------------------------------------------
# Validators — one per supported config_key family
# Each returns a validation_report dict.
# ---------------------------------------------------------------------------


def _make_grid(lo: float, hi: float, n: int = GRID_POINTS) -> list[float]:
    if n < 2:
        return [lo]
    step = (hi - lo) / (n - 1)
    return [round(lo + step * i, 4) for i in range(n)]


def _run_existing_script(script_name: str, extra_args: list[str] | None = None,
                          full_stdout: bool = False) -> dict:
    """Run an existing backtest script, capture stdout+stderr.

    By default stdout is truncated to last 2000 chars (diagnostic context).
    Pass full_stdout=True when caller needs to parse the entire output (e.g. JSON).
    """
    script = PL.FILES_DIR / script_name
    if not script.exists():
        return {"ok": False, "error": f"script not found: {script}"}
    try:
        res = subprocess.run(
            [str(PL.PYEMBED), str(script)] + (extra_args or []),
            cwd=PL.REPO_ROOT, capture_output=True, text=True, timeout=300,
            encoding="utf-8", errors="replace",
        )
        return {
            "ok": res.returncode == 0,
            "stdout": res.stdout if full_stdout else res.stdout[-2000:],
            "stderr": res.stderr[-500:],
            "returncode": res.returncode,
        }
    except (subprocess.TimeoutExpired, OSError) as e:
        return {"ok": False, "error": str(e)}


def validate_entry_score_floor(hyp: dict) -> dict:
    """Real replay: call _replay_entry_score.py with grid around proposed value.

    Uses bot_events.jsonl entries blocked by entry_score (their candidate_score and
    ranker_top_gainer_prob are known) to project what would happen at each floor.
    """
    diff = hyp.get("diff", {})
    cur = diff.get("from")
    target = diff.get("to")
    if cur is None or target is None:
        return {"verdict": "reject", "reason": "diff.from / diff.to missing"}

    grid_vals = _make_grid(min(cur, target), max(cur, target))
    grid_csv = ",".join(str(v) for v in grid_vals)

    rep = _run_existing_script("_replay_entry_score.py", [
        "--window-days", str(BACKTEST_DAYS),
        "--grid", grid_csv,
    ], full_stdout=True)
    if not rep.get("ok"):
        return {
            "validator": "validate_entry_score_floor",
            "verdict": "pending_manual_validation",
            "reason": "_replay_entry_score.py failed",
            "details": rep,
        }

    try:
        replay_data = json.loads(rep["stdout"])
    except (json.JSONDecodeError, KeyError):
        return {
            "validator": "validate_entry_score_floor",
            "verdict": "pending_manual_validation",
            "reason": "could not parse replay output",
            "raw_stdout": rep.get("stdout", "")[:1000],
        }

    grading = replay_data.get("grading", {})
    return {
        "validator": "validate_entry_score_floor",
        "verdict": grading.get("verdict", "pending_manual_validation"),
        "reason":  grading.get("reason", "replay completed"),
        "best_grid_point": grading.get("best"),
        "grid_results":    replay_data.get("grid_results"),
        "current_floor":   replay_data.get("current_floor"),
        "floor_distribution": replay_data.get("floor_distribution"),
        "n_blocked_events_in_window": replay_data.get("total_blocked_by_entry_score"),
        "window_days": replay_data.get("window_days"),
    }


def _blocked_bucket_counterfactual(gate: str) -> dict:
    """L3-c honest sweep: for a `reason_code==gate` blocked bucket in
    critic_dataset, compute forward 5-bar return vs the live `take`
    baseline. This is the project-canonical over-blocking test
    (CLAUDE.md §4/§9, same maths as analyze_blocked_gates.py) — now
    usable for an automatic verdict because RM-1/RM-2 made every blocked
    event carry `reason_code` + the critic fills `labels.ret_5`.

    A gate is over-blocking iff the events it rejected would, on average,
    have out-returned our actual entries (miss_vs_take > 0) with a
    statistically meaningful Sharpe×√n.
    """
    import math

    crit = PL.FILES_DIR / "critic_dataset.jsonl"
    take: list[float] = []
    bucket: list[float] = []
    if not crit.exists():
        return {"available": False, "reason": "critic_dataset.jsonl missing"}
    for e in PL.iter_jsonl(crit):
        dec = e.get("decision") or {}
        lab = e.get("labels") or {}
        r5 = lab.get("ret_5")
        if r5 is None:
            continue
        try:
            r5 = float(r5)
        except (TypeError, ValueError):
            continue
        act = dec.get("action")
        if act == "take":
            take.append(r5)
        elif act == "blocked" and dec.get("reason_code") == gate:
            bucket.append(r5)

    if len(bucket) < 20:
        return {"available": False, "n": len(bucket),
                "reason": f"only {len(bucket)} blocked events for '{gate}' (need >=20)"}

    def _avg(xs): return sum(xs) / len(xs) if xs else 0.0

    take_avg = _avg(take)
    b_avg = _avg(bucket)
    b_win = 100.0 * sum(1 for x in bucket if x > 0) / len(bucket)
    if len(bucket) > 1:
        mean = b_avg
        sd = (sum((x - mean) ** 2 for x in bucket) / len(bucket)) ** 0.5
    else:
        sd = 0.0
    sharpe = (b_avg / sd * math.sqrt(len(bucket))) if sd > 0 else 0.0
    miss = b_avg - take_avg
    return {
        "available": True,
        "n": len(bucket),
        "take_baseline_avg_r5": round(take_avg, 4),
        "blocked_avg_r5": round(b_avg, 4),
        "blocked_win_pct": round(b_win, 1),
        "miss_vs_take": round(miss, 4),
        "sharpe_sqrt_n": round(sharpe, 2),
    }


def validate_gate_threshold(hyp: dict) -> dict:
    """L3-c generic gate-threshold relax — now emits a real verdict from
    the honest blocked-bucket counterfactual (no longer pending_manual)."""
    gate = hyp.get("rule", "").replace("relax_gate_", "")
    if not gate:
        return {"verdict": "reject", "reason": "could not extract gate name from rule"}

    dnt = {g["name"] for g in PL.load_do_not_touch().get("gates", [])}
    if gate in dnt:
        return {"verdict": "reject", "reason": f"gate '{gate}' is in do_not_touch list"}

    cf = _blocked_bucket_counterfactual(gate)
    base = {"validator": "validate_gate_threshold", "gate": gate, "counterfactual": cf}

    if not cf.get("available"):
        # Not enough data for an honest verdict — say so, don't guess.
        return {**base, "verdict": "pending_manual_validation",
                "reason": cf.get("reason", "insufficient data for L3-c sweep")}

    miss = cf["miss_vs_take"]
    sharpe = cf["sharpe_sqrt_n"]
    n = cf["n"]
    MISS_MIN = 0.05      # blocked bucket must beat take by >0.05pp avg ret_5
    SHARPE_SIG = 2.0     # ~2σ — statistically meaningful over-block

    if miss <= MISS_MIN:
        verdict, reason = "reject", (
            f"gate '{gate}' works correctly: blocked avg_r5={cf['blocked_avg_r5']:+.4f}% "
            f"is not better than take baseline {cf['take_baseline_avg_r5']:+.4f}% "
            f"(miss {miss:+.4f}pp) — relaxing would admit non-better events")
    elif sharpe < SHARPE_SIG:
        verdict, reason = "needs_review", (
            f"gate '{gate}' over-blocks (miss {miss:+.4f}pp) but weakly: "
            f"Sharpe×√n={sharpe:+.2f} < {SHARPE_SIG} (n={n}) — positive signal, "
            f"low confidence; operator decides")
    elif n >= 200 and sharpe >= 3.0:
        verdict, reason = "accept", (
            f"strong over-block: {n} blocked events would avg "
            f"{cf['blocked_avg_r5']:+.4f}% vs take {cf['take_baseline_avg_r5']:+.4f}% "
            f"(miss {miss:+.4f}pp, Sharpe×√n={sharpe:+.2f}, win {cf['blocked_win_pct']:.0f}%)")
    else:
        verdict, reason = "needs_review", (
            f"data-supported over-block: {n} blocked events avg "
            f"{cf['blocked_avg_r5']:+.4f}% vs take {cf['take_baseline_avg_r5']:+.4f}% "
            f"(miss {miss:+.4f}pp, Sharpe×√n={sharpe:+.2f}, win {cf['blocked_win_pct']:.0f}%) "
            f"— moderate n; recommend approve with monitoring")

    return {**base, "verdict": verdict, "reason": reason}


def validate_tighten_proba(hyp: dict) -> dict:
    """Tighten ML proba threshold for a losing mode."""
    return {
        "validator": "validate_tighten_proba",
        "verdict": "pending_manual_validation",
        "reason": "v1 emits checklist; needs per-mode replay",
        "manual_steps": [
            f"1. config_key={hyp.get('config_key')}: identify current proba_min value",
            f"2. Sweep [current, current+0.02, current+0.05, current+0.08]",
            f"3. For each, use _backtest_signal_precision.py with --mode-filter <mode> --proba-min <v>",
            f"4. Pick smallest tightening where mode realized_pnl_pct > 0 on hold-out",
        ],
    }


# Dispatcher: rule → validator
VALIDATORS: dict[str, Callable[[dict], dict]] = {
    "entry_score_floor_relax":   validate_entry_score_floor,
}
# Prefix-based dispatchers
PREFIX_VALIDATORS = [
    ("relax_gate_",     validate_gate_threshold),
    ("tighten_proba_",  validate_tighten_proba),
]


def _with_goal_verdict(hyp: dict, peak: dict) -> dict:
    """Let the goal validator decide when it can replay the key (2026-09-29).

    The peak replay grades a proxy (4h peak); the goal validator grades the
    project's criterion -- winner-days entered before the +2.5% crossing plus
    per-trade non-inferiority (agent-tasks-0929-spec.md). The peak result is kept
    beside the verdict as secondary evidence. Rollback: L3_GOAL_VALIDATOR_ENABLED = False.
    """
    try:
        import config as _cfg
        if not getattr(_cfg, "L3_GOAL_VALIDATOR_ENABLED", False):
            return peak
        import pipeline_replay_validator as RV
        if str(hyp.get("config_key") or "") not in RV.REPLAY_SPECS:
            return peak                      # unvalidatable key: the peak reject stands
        import goal_validator as GV
        try:
            goal = GV.validate(hyp)
        except Exception as e:               # never lose the peak verdict to a crash
            goal = {"error": repr(e)[:300]}
        return GV.combine(goal, peak)
    except Exception as e:
        print(f"[L3] goal validator skipped: {e}")
        return peak


def _exit_verdict(hyp: dict) -> dict | None:
    """Exit / leader-mode keys go to exit_validator (2026-09-29, task 3).

    Until then no exit key had a replay, so L2 was never offered one and the exit
    side -- where the bot keeps ~8% of a rocket's move -- was outside the loop.
    Returns None for any other key, or when L3_EXIT_VALIDATOR_ENABLED is off.
    """
    try:
        import config as _cfg
        if not getattr(_cfg, "L3_EXIT_VALIDATOR_ENABLED", False):
            return None
        import exit_validator as EV
        if str(hyp.get("config_key") or "") not in EV.KEYS:
            return None
        return EV.validate(hyp)
    except Exception as e:
        print(f"[L3] exit validator failed: {e}")
        return {"validator": "exit_validator", "verdict": "needs_data",
                "reason": f"exit validator error, re-run next week: {e!r}"[:300]}


def dispatch(hyp: dict) -> dict:
    """Rule-name validators first; anything they cannot decide goes to the
    config_key replay validator.

    Until 2026-09-18 a rule name with no registered validator returned
    `pending_manual_validation` and waited forever: eleven weekly runs
    (2026-06-21 .. 09-06) produced zero automatic verdicts, and the one
    queued hypothesis had waited a month. L2 invents rule names freely but
    always supplies config_key + diff, so the fallback keys on those. It never
    parks: an unknown key or one the event log cannot replay is REJECTED with
    the reason, and thin data is `needs_data`, re-run on the next pass.
    """
    rule = hyp.get("rule", "")
    primary = None
    if rule in VALIDATORS:
        primary = VALIDATORS[rule](hyp)
    else:
        for prefix, fn in PREFIX_VALIDATORS:
            if rule.startswith(prefix):
                primary = fn(hyp)
                break
    if primary is not None and primary.get("verdict") != "pending_manual_validation":
        return primary
    exit_res = _exit_verdict(hyp)
    if exit_res is not None:
        return exit_res
    import pipeline_replay_validator as RV
    out = RV.validate(hyp)
    out = _with_goal_verdict(hyp, out)
    if primary is not None:
        out["superseded"] = {"validator": primary.get("validator"),
                             "verdict": primary.get("verdict"),
                             "reason": primary.get("reason")}
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def record_rejection(hyp: dict, vr: dict) -> None:
    """Remember an L3 reject in already_tried.jsonl (CLAUDE.md section 0: memory is mandatory).

    Until 2026-09-29 L3 set status=rejected but wrote nothing to already_tried,
    whose 30-day window is what stops L2 from proposing the same (rule,
    config_key) again next week -- the last entry there was from 2026-06-26.
    """
    try:
        PL.append_jsonl(PL.ALREADY_TRIED, {
            "ts": PL.utc_now_iso(),
            "rule": hyp.get("rule"),
            "config_key": hyp.get("config_key"),
            "stage": "rejected",
            "hypothesis_id": hyp.get("hypothesis_id"),
            "note": str(vr.get("reason") or "")[:300],
        })
    except Exception as e:  # memory must not break validation
        print(f"[L3] already_tried write failed: {e}")


def record_acceptance(hyp: dict, vr: dict) -> None:
    """Remember an L3 accept too: L2 re-proposed accepted ideas for weeks (accepted-proposals-1225-spec.md)."""
    try:
        PL.append_jsonl(PL.ALREADY_TRIED, {
            "ts": PL.utc_now_iso(), "rule": hyp.get("rule"), "config_key": hyp.get("config_key"),
            "diff": hyp.get("diff"), "stage": "accepted", "hypothesis_id": hyp.get("hypothesis_id"),
            "note": str(vr.get("reason") or "")[:300],
        })
    except Exception as e:  # memory must not break validation
        print(f"[L3] already_tried write failed: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hypothesis", help="hypothesis_id (looked up in .runtime/pipeline/hypotheses)")
    ap.add_argument("--hypothesis-file", help="explicit path to hypothesis JSON")
    ap.add_argument("--print", dest="do_print", action="store_true")
    args = ap.parse_args()

    if args.hypothesis_file:
        hp = Path(args.hypothesis_file)
    elif args.hypothesis:
        hp = PL.HYPOTHESES / f"{args.hypothesis}.json"
    else:
        ap.error("--hypothesis or --hypothesis-file required")

    hyp = PL.read_json(hp)
    if not hyp:
        print(f"[L3] hypothesis not found: {hp}")
        sys.exit(1)

    print(f"[L3] validating {hyp['hypothesis_id']} (rule={hyp.get('rule')})", file=sys.stderr)
    vr = dispatch(hyp)
    report = {
        "validator_run_id": f"val-{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')}",
        "generated_at": PL.utc_now_iso(),
        "hypothesis_id": hyp["hypothesis_id"],
        "config": {
            "reject_recall_drop_pp": REJECT_RECALL_DROP_PP,
            "grid_points": GRID_POINTS,
            "holdout_days": HOLDOUT_DAYS,
            "backtest_days": BACKTEST_DAYS,
        },
        "result": vr,
    }

    hyp["validation_report"] = report
    if vr.get("verdict") == "accept":
        hyp["status"] = "validated"
        record_acceptance(hyp, vr)
    elif vr.get("verdict") == "reject":
        hyp["status"] = "rejected"
        record_rejection(hyp, vr)
    else:
        hyp["status"] = "pending_validation"
    PL.write_json(hp, hyp)
    print(f"[L3] verdict={vr.get('verdict')} status={hyp['status']}")
    print(f"[L3] attached to {hp}")

    if args.do_print:
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
