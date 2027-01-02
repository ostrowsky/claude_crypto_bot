# Auto-Improvement Loop — full spec, living document

- **Slug:** `auto-improvement-loop`
- **Status:** **LEGACY / AS-BUILT** (2026-08-14) — describes what exists and how
  it got here. It is **no longer the normative target**; that is
  [`continuous-improvement-agent-spec.md`](continuous-improvement-agent-spec.md).
- **Created:** 2026-05-12
- **Last updated:** 2026-12-23 (ML-order: the goal model is trained before the long nightly steps; earlier: 2026-11-18, L1-h: learning-progress analyzer compares only comparable windows; earlier: 2026-08-13 Truth Harness shipped)
- **Owner:** Vasiliy Ostrovsky + Claude
- **North Star:** composite `EarlyCapture@top20` (target 0.40; provisional until immutable later-EOD labels, see [PROJECT_CONTEXT.md](../../../PROJECT_CONTEXT.md))
- **Project priority:** P0 (founding principle, see [CLAUDE.md §0](../../../CLAUDE.md))

> **Normative status changed on 2026-08-14.** This document remains the record
> of what is *wired up* and how each piece was validated, and PRs touching a
> loop component must still update it. It is **not** the design to build toward.
> Where it disagrees with
> [`continuous-improvement-agent-spec.md`](continuous-improvement-agent-spec.md),
> that spec wins.
>
> **Retired from this document, as directly contradicting the target
> architecture:**
>
> - **RM-4 as an auto-execution enabler.** The runtime-override channel it
>   describes is real and live, but it is now classified as defect #0 in
>   [`docs/ARCHITECTURE.md`](../../ARCHITECTURE.md): `decisions.jsonl` is both
>   research memory and an execution channel, and no LLM component may write to
>   it until the four-store split lands. RM-4 stays here as as-built history,
>   not as a goal.
> - **RM-5 auto-rollback** — same channel, same block.
> - **RM-18 canary "5% → 25% → 100% by trades-per-day"** — incoherent for this
>   product twice over: the bot has no position sizing, so "trades per day" is
>   not an exposure dial; and splitting traffic by symbol or trade is invalid
>   here because slots, rotation, cluster caps, cooldowns and the alert budget
>   are shared, so treatment changes what control could have done. The target
>   design uses a shadow twin with independent state, then time-switchback.
>
> Every PR that touches a loop component must update:
>
> 1. The component's status row in §3.
> 2. The North Star progress table in §4 (one new row per measurable change).
> 3. The `Last updated` header above.
> 4. The roadmap in §5 (mark items done, add follow-ups discovered while shipping).

---

## 1. Mission

A closed loop that, without daily human babysitting:

1. **Measures** the bot's behaviour against the North Star every day.
2. **Detects** systematic problems (red flags + per-mode incidents).
3. **Generates** candidate config changes (rules + Claude).
4. **Validates** them on historical data before exposing to the operator.
5. **Surfaces** validated proposals in one unified Telegram message.
6. **Applies** approved changes (today: operator presses a button; future: runtime override).
7. **Measures** the actual effect with bootstrap CI and market-drift normalisation.
8. **Rolls back** when measured effect contradicts expectation.
9. **Remembers** outcomes so the next iteration neither repeats failed work nor loses successful patterns.

The loop's success is judged exclusively on its effect on the North Star —
not on how many hypotheses it generates, not on how clever any single
prediction is.

---

## 2. Architecture — 7 layers + memory + delivery

```
                       ┌─────────────────────────┐
                       │  bot_events.jsonl        │  ← raw signal of truth
                       │  critic_dataset.jsonl    │
                       │  top_gainer_critic_*.json│
                       │  evaluation_output/      │
                       └────────┬─────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  L1 — daily metrics + red flags                              │
   │  bot_health_report.py                                        │
   └────────────────────────────┬─────────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  L2 — hypothesis generator (rules + Claude + incidents boost)│
   │  pipeline_hypothesis.py · pipeline_claude_client.py          │
   └────────────────────────────┬─────────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  L3 — backtest validator (Pareto sweep, per-rule)            │
   │  pipeline_validator.py                                       │
   └────────────────────────────┬─────────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  L4 — counterfactual / shadow                                │
   │  pipeline_shadow.py  (sim_handlers + bot-side shadow events) │
   └────────────────────────────┬─────────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  L5 — blind regression critic (rule + Claude in parallel)    │
   │  pipeline_blind_critic.py                                    │
   └────────────────────────────┬─────────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  L6 — operator approval (safety_checks + Claude advisor)     │
   │  pipeline_approve.py · pipeline_baseline.py                  │
   └────────────────────────────┬─────────────────────────────────┘
                                │  ⤴ baseline pinned at apply
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  L7 — outcome attribution + rollback recommendations         │
   │  pipeline_monitor.py · pipeline_attribution.py               │
   └────────────────────────────┬─────────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  Memory   decisions.jsonl · already_tried.jsonl ·            │
   │           do_not_touch.json · baselines/  · attribution.jsonl│
   └──────────────────────────────────────────────────────────────┘
                                │
   ┌────────────────────────────▼─────────────────────────────────┐
   │  Delivery — one unified Telegram message per day             │
   │  pipeline_notify.py                                          │
   └──────────────────────────────────────────────────────────────┘
```

---

## 3. Component status matrix

Legend: ✅ done · 🟡 partial · ❌ not implemented · ⏸ deferred

### L1 — Metrics collection

2026-09-29: L1b `incident_analyst.py` (per-winner loss stage, daily) and
`readouts.py` (pre-registered readouts of live changes, daily; anomalies at once)
run in `pipeline_run.py --daily` before notify. Spec: [`agent-tasks-0929`](agent-tasks-0929-spec.md).

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| L1-a | `bot_health_report.py` daily snapshot | ✅ | `test_bot_health_critic_phase.py` (6), `test_canonical_ex1.py` (7), `test_portfolio_alpha.py` (11) | reads `top_gainer_critic_*_final` preferred over `_midday`. **`portfolio_alpha` is computed since 2026-08-17** (`portfolio_alpha.compute`, MAX_OPEN equal slots vs equal-weight watchlist buy-and-hold from the immutable store) instead of reading `unknown` off a stale evaluator report. First honest reading: alpha **negative on every window** (30d -6.24%, 180d -15.97%) against a benchmark that was itself negative. Reported as a diagnostic, not an optimisation target; an uncomputable window stays `unknown`, never 0%. Spec: [`portfolio-alpha`](portfolio-alpha-spec.md). **2026-08-19:** the `_v2` rename blanked `north_star` in the morning report — four lookups keyed on the old name. Fixed with a base-name fallback in the loader plus `_north_star_metric()` at every consumer, and provenance/status now read from the payload instead of a hardcoded string that contradicted it. **EX1 2026-08-17:** the aggregator now passes `--use-zigzag` (it passed no arguments at all, so the canonical mode was unreachable); `realized_potential` publishes only above a stated coverage bar and otherwise reports `unknown` with the cause — after per-trade diagnosis and a 1h history refresh, 19 of 27 matched (coverage 0.52). Root cause was 58-day stale 1h klines — the daily backfill task runs `--tf 15m` only. One row short of the pre-declared bar. Spec: [`canonical-ex1-zigzag`](canonical-ex1-zigzag-spec.md) |
| L1-b | Training evidence (recall@20, UCB sep, AUC) | 🟡 | `test_truth_harness.py`, `test_bot_health_report_integrity.py` | legacy recall is post-fit/in-sample; AUC uses same-snapshot target and answer-encoding feature; report now suppresses/labels diagnostics; honest temporal holdout remains P0 |
| L1-c | Deployment health (early_capture, FPR, …) | ✅ | indirect | from critic final |
| L1-d | Per-mode signal evaluator | ✅ | — | `_weekly_signal_eval_with_tg.py` writes `evaluation_output/per_mode/<mode>/report.json` |
| L1-e | Red flag detection (persistent ≥4d) | ✅ | — | `bot_health_report.detect_red_flags()` |
| L1-f | Training-to-live gap explicit metric | 🟡 | `test_bot_health_report_integrity.py` | fail-closed: unavailable until training side is `out_of_sample_time_holdout` |
| L1-g | Truth Harness (state + staged change profiles) | ✅ | `test_truth_harness.py` (7+) | TH-01…TH-12; tracked pre-commit hook; project skill; blocking findings remain visible rather than passed |
| L1-h | Strategic learning-progress analyzer truth gating | ✅ | `test_learning_progress_truth.py`, `test_learning_progress_comparable.py` (30) | provisional NS and non-OOS recall/AUC render `UNKNOWN`, never improving/degrading. **2026-11-18:** trends had compared points across label changes (NS `IMPROVING 0.0743 -> 0.1242` from an April legacy-label point; recall `DEGRADING 0.754 -> 0.133` across the label-store freeze) and the UCB line printed a thirds-mean delta beside single endpoints. Now only comparable rows (same NS definition, label store covering the window, bandit/model epoch from 2026-09-22), disjoint windows with n each, pooled halves with a 95% CI -> IMPROVING / DEGRADING / INCONCLUSIVE / INSUFFICIENT; UCB and AUC are DIAGNOSTIC. Q5 reports the target spec and the trader roadmap; this matrix is flagged as legacy. `daily_learning` now logs the recall's n and eval span. **Same day, §6:** Q3/Q6 called five May `pending_manual_validation` records a structural blocker (2 superseded, 2 rejected, 1 on a key never in `config.py`); a blocker is now the latest record of its thread with an open stage and a key in `config.py`, the rest are listed by reason (live: 5 -> 0). Spec [`learning-progress-comparable-1118`](learning-progress-comparable-1118-spec.md) |

### L2 — Hypothesis generator

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| L2-a | Rule-based: `entry_score_floor_relax` | ✅ | — | `rule_entry_score_floor` |
| L2-b | Rule-based: `tighten_proba_<mode>` | ✅ | — | `rule_losing_mode_disable` (misnamed; produces tighten) |
| L2-c | Rule-based: `relax_gate_<gate>` | ✅ | `test_gate_activity.py` (6) | `rule_overblock_gate`. **2026-09-29:** the over-block red flag (L1 RF5) and L2 now require the gate to have blocked something in the last 14 days (`PL.recently_active_gates`) — the scout reads the whole critic history, so `entry_score` (0 blocks since June) kept a daily flag from 2 475 March–May rows and L2 built three hypotheses on it. Spec: [`gate-activity-overblock`](gate-activity-overblock-spec.md) |
| L2-d | Claude augmentation (≤3 extra hypotheses) | ✅ | — | gated by `pipeline_claude_client.is_enabled()`. **2026-09-29:** silent 30.08–27.09 (credit balance exhausted); after the top-up a manual run generated 3 (L3: 2 rejected, 1 needs_review) |
| L2-e | already_tried 30d cooldown | ✅ | — | `filter_already_tried()` |
| L2-f | do_not_touch enforcement | ✅ | — | `filter_locked_keys()` |
| L2-g | Incident → severity bump (premature/losers/missed) | ✅ | indirect | `_attach_incident_evidence()` |
| L2-h | New rule types from incidents (`loosen_trail_k_*`, `lower_entry_floor_*`) | 🟡 | `test_exit_validator.py` | **2026-09-29:** exit side unblocked — L2 is offered `LEADER_EXIT_*` and `TRAIL_MIN_BUFFER_PCT_<MODE>` (validated by L3-exit); entry-side rule types still wait |
| L2-i | Outcome-aware hypothesis priority (learn from hits/misses) | ❌ | — | future |
| L2-j | Concrete cases as L2 input (`incidents_14d`) | ✅ | `test_agent_tasks_0929.py` | **2026-09-29:** L2 saw only aggregate red flags, so all it could propose was a threshold move. `incident_analyst.py` (daily, L1b) classifies where each immutable top-20 winner of the day was lost; its 14-day roll-up goes into the Claude payload, the prompt requires case_ids and a `gaps` list for losses no key reaches (`decisions/l2_gaps.jsonl`). First 4 days: 25 winner-days, 24% caught before +2.5%, 68% late. Spec: [`agent-tasks-0929`](agent-tasks-0929-spec.md) |

### L3 — Backtest validator

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| L3-goal | Goal validator decides L3 (`goal_validator.py`) | ✅ | `test_agent_tasks_0929.py` | **2026-09-29:** the peak replay graded a proxy (chop 22->20: 1.72x, needs_review) while the project's criterion rejects it (goal +0.00 pp on 401 winner-days, per-trade -0.100 [-0.475, +0.288]). Now winner-days entered before the +2.5% crossing + non-inferiority decide; the peak verdict travels beside. Also fixed in BOTH validators: rows the gate never judged were counted as admitted (9 of 46 chop rows). Rollback `L3_GOAL_VALIDATOR_ENABLED=False`. Spec: [`agent-tasks-0929`](agent-tasks-0929-spec.md) |
| L3-scout | trend-scout auto-apply gated by L3 | ✅ | `test_scout_l3_and_ml_gate.py` | **2026-09-29:** the only loop that edited `config.py` by itself (every 4h, RL worker) judged by a proxy (ret5 >= 0, win >= 40% over 4h); CLONE_SIGNAL_GUARD_MAX_SIMILAR drifted 4 -> 23. Now applies only on an L3 `accept`; unreplayable keys held. Rollback `TREND_SCOUT_AUTO_APPLY_REQUIRES_L3=False`. Spec: [`agent-tasks-0929`](agent-tasks-0929-spec.md) §5. **2026-10-02:** its Telegram report is sent only for an applied change or an L3-accepted risky proposal (`TREND_SCOUT_TG_ONLY_ACTIONABLE`; the COOLDOWN 19->15 proxy proposal prompted it) — [`scout-tg-actionable-1002`](scout-tg-actionable-1002-spec.md) |
| L1-live | Watchlist liveness check | ✅ | `test_watchlist_dead_1001.py` (9) | **2026-10-01:** nine delisted pairs (BREAK, dead 45-533 d) were polled unseen; removed (102 -> 93), fallback list cleaned; daily `watchlist_liveness.py` -> P1 step in the morning report. Spec [`watchlist-dead-1001`](watchlist-dead-1001-spec.md) |
| L6-mrq | First decision taken from a goal re-judgement: mode_range_quality OFF | ✅ | `test_mrq_off_1001.py` (9) | **2026-10-01:** operator chose +3.43 pp early winner-days over ~+6.6 msg/day; guard kept in shadow (`mode_range_shadow`), decision + baseline recorded, readout MRQ-OFF due 10-16. Spec [`mrq-off-1001`](mrq-off-1001-spec.md) |
| L3-gateoff | Gate locks re-judged by the goal (`validate_gate_off`) | ✅ | `test_valid_proposals_1001.py` (8) | **2026-10-01:** do_not_touch evidence 126 d stale and proxy-based. Gate removed entirely, L3 criterion: chop / open_cluster_cap / ml_proba_zone confirmed; mode_range_quality unsupported (+3.43 pp, non-inferior) but +6.6 msg/day at 1.1% precision -> `contested`, operator decision. Alert-budget ranking refuted (precision up, early catches 0-1 of 18). Spec [`valid-proposals-1001`](valid-proposals-1001-spec.md) |
| L1-valid | Morning report states nothing invalid | ✅ | `test_report_validity_1001.py` (9) | **2026-10-01:** status "measured" vs "verified" printed four false statements daily (provisional metric, rolling-24h ground truth, critical red flag, P0 "build labels"); funnel/precision/time-to-signal on leaky labels under the global-top20 name -> v2 on immutable labels; unmeasured attribution read as harm; gap of a switched-off bandit. Later the same day (operator: only worthwhile steps) the unknown-EX1 step was dropped -- capture is already measured by the North Star and the exit validator. Spec [`report-validity-1001`](report-validity-1001-spec.md) |
| L1-notify | Morning report survives its own length | ✅ | `test_notify_split.py` (8) | **2026-10-01:** the agent blocks pushed the report to 3 963 chars; the old truncation cut through an HTML tag and Telegram rejected the whole message (400) -- no report that morning, and the log said only "errors=1". Now split into several messages at part boundaries, tag-safe truncation, error body logged. Spec §9 |
| L0-metricsdaily | `report_metrics_daily.py` daily row + stale guard | ✅ | `test_metrics_daily_staleness.py` (12), `test_truth_harness.py` (+3) | **2026-10-20:** the L0 step had been killed at 600 s on every run since 10-12, so no row was written and the report presented the 10-11 North Star as today's, `verified`. The scripts now run inside one 1500 s budget (L0 timeout 1800 s), with the North Star first, and the row is always appended (`skipped_budget` marks what the budget did not reach). Values older than 36 h are reported `stale` with `as_of`; the harness checks TH05_STALE_METRICS and TH05_METRICS_DAILY_NOT_REFRESHED. Spec: [`metrics-daily-stale-1020`](metrics-daily-stale-1020-spec.md) |
| L0-corrcap3 | correlation_guard cluster cap 3 | 🟡 live, readout | `test_corr_cap3_live_1016.py` | **2026-10-16:** the guard was enforced on an 11-day shadow and never judged by the goal; judged now over its enforcement period, removing it gains +2.8 pp early winner-days at +23-30% drawdown, while cap 3 gains +1.08 pp at +9.9% (pre-registered, marginal). Operator-approved; readout CORR-CAP3 due 2026-11-13. Rollback `CORR_MAX_PER_CLUSTER=2`. Specs [`corr-guard-goal-1016`](corr-guard-goal-1016-spec.md), [`corr-guard-compromise-1016`](corr-guard-compromise-1016-spec.md), [`corr-cap3-live-1016`](corr-cap3-live-1016-spec.md) |
| L0-goalshadow | GOAL-label ML model in shadow | 🟡 shadow | `test_ml_goal_shadow_1012.py` | **2026-10-12:** the live gate learns `peak5_2.0`, a volatility label; a model on the goal itself (early row of a top-20 day) reached +7.05 pp more winner-days before the crossing in a walk-forward backtest, on looked-at data. Trained nightly by `daily_learning`, scored and logged at the ML gate, read by no decision; readout ML-GOAL-SHADOW due 2026-11-23. Rollback `ML_GOAL_SHADOW_ENABLED=False`. Spec [`ml-goal-shadow-1012`](ml-goal-shadow-1012-spec.md) |
| L0-mlreload | ML model hot reload | ✅ | `test_ml_hot_reload.py` (12) | **2026-09-29:** the nightly retrain never reached the live gate before a restart (model read once per process). Now reloaded on a settled, complete file change; readout ML-HOT-RELOAD flags a blackout day (>= 85%: catches 08-20 at 88.6%, nothing else since June). Rollback `ML_MODEL_HOT_RELOAD_ENABLED=False`. Spec §8 |
| L0-mlfloor | Per-model ML floor (shadow) | 🟡 | `test_ml_floor_calibration.py` | **2026-09-29:** floor as an operating point (admit R of peak-label movers) converted per model. Walk-forward did not support it (fixed floor more stable; +1 winner-day of 27) -> SHADOW: calibration stored in the model, logged at load, readout ML-FLOOR-SHADOW due 2026-10-21. Also found: the bot loads the ML model once per process. Spec §7 |
| L0-mlgate | Nightly ML model promotion gate | ✅ | `test_scout_l3_and_ml_gate.py` | **2026-09-29:** the retrained ML signal model overwrote the live one unconditionally. Now kept out if clearly worse on AUC / recall / precision at the live floor on the trainer's test rows. First run: precision 0.308 -> 0.271 (admitted 62% -> 82%) -> incumbent kept. Rollback `ML_PROMOTION_GATE_ENABLED=False`. Spec §6 |
| L3-exit | Exit / leader-mode validator (`exit_validator.py`) | ✅ | `test_exit_validator.py` (13) | **2026-09-29:** no exit key had a replay, so the exit side (bot keeps ~8% of a rocket's move) was outside the loop. Every real 15m trade since 03-01 (4 286) replayed under current vs proposed params; paired rocket-day difference > 0, all trades >= -0.10 pp, months. Reproduces X-9c vs X-7b: +0.45 pp [+0.22, +0.73] (hand backtest +0.42). Rollback `L3_EXIT_VALIDATOR_ENABLED=False`. Spec: [`agent-tasks-0929`](agent-tasks-0929-spec.md) §3 |
| L3-mem | Rejects remembered in `already_tried.jsonl` | ✅ | `test_l3_memory_and_chop.py` (5) | **2026-09-29:** L3 set `status=rejected` but never wrote the memory L2 filters by (last entry 2026-06-26), so a rejected (rule, key) could return next week. `record_rejection` now writes every reject. Spec: [`chop-bull-adx`](chop-bull-adx-spec.md) |
| L3-a | `validate_entry_score_floor` (per-coin replay) | ✅ | — | the only fully wired validator |
| L3-b | `validate_gate_threshold` (generic) | 🟡 | — | emits diagnostic only, no verdict |
| L3-c | Universal Pareto sweep over any gate | 🟡 | — | **UNBLOCKED** (RM-1/RM-2 done; sweep proven on live data via `_backtest_blocked_breakdown.py`). Remaining: integrate as a formal L3 validator + close 740 `<none>` sites via branch-merge of c479a4c |
| L3-d | `disable_mode_*` validator | ⏸ | — | covered by L4 sim instead |

### L4 — Counterfactual / shadow

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| L4-a | `sim_disable_mode` (critic_dataset counterfactual) | ✅ | `test_pipeline_shadow.py` (7) | uses `labels.ret_5` |
| L4-b | `sim_widen_watchlist_match_tolerance` (upper-bound) | ✅ | `test_pipeline_shadow.py` (6) | marked with `_caveat` |
| L4-c | `sim_loosen_trail_k_*` | ❌ | — | needs bar-level price data per trade |
| L4-d | Auto-run sim after L3 for pending hypotheses | ✅ | — | wired in `pipeline_run.py --daily` |
| L4-e | Recency split (full + last-half-window) | ✅ | — | helps detect "fixes already worked" |
| L4-f | Volume context (% of all signals) | ✅ | `test_pipeline_notify.py` | `_count_total_takes_in_window` |
| L4-g | Bot-side real shadow events (`event: shadow`) | 🟡 | — | exists for `H5_TRAILING_ONLY`, `TREND_SURGE_PRECEDENCE`, `PEAK_RISK_EXIT`; no universal per-config-key shadow |

### L5 — Blind regression critic

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| L5-a | Rule-based blind verdict | ✅ | — | `critique()` in `pipeline_blind_critic.py` |
| L5-b | Sensitive-metric regression check | ✅ | — | 2pp drop on early_capture / bought / recall@20 |
| L5-c | Claude parallel blind verdict | ✅ | — | `claude_critique()` — both see only numbers |
| L5-d | Agreement check → downgrade to `needs_review` | ✅ | — | the highest-value feature in L5 |

### L6 — Approval

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| L6-a | Interactive y/N prompt | ✅ | — | |
| L6-b | `safety_checks()` (locked_keys / no_validation / L3=reject / terminal) | ✅ | — | |
| L6-c | Claude advisor (full context, never gating) | ✅ | — | logged to `approve_advisory.jsonl` |
| L6-d | Baseline pin (14d pre + 30d ref) | ✅ | — | `pipeline_baseline.py` |
| L6-e | Apply instructions printed for operator | ✅ | — | manual edit + restart |
| L6-f | Auto-apply approved changes | ❌ | — | deferred; needs runtime override system to avoid daemon writing to `config.py` |
| L6-g | `--rollback` recording | ✅ | — | writes decision + already_tried |

### L7 — Attribution + rollback

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| L7-a | Naive before/after (legacy) | ✅ | — | `pipeline_monitor.py` |
| L7-b | Normalised delta (raw − market_drift) | ✅ | — | `pipeline_attribution.py` |
| L7-c | Bootstrap CI95 over difference of medians | ✅ | — | 1000 resamples, no scipy dependency |
| L7-d | Sensitive-metric regression check | ✅ | — | orthogonal to expected-hit |
| L7-e | Pipeline meta-metric `hit_rate` | ✅ | — | weighted hits / (hits + misses + regressions) |
| L7-f | Rollback recommendations log | ✅ | — | `monitor/rollback_recommendations.jsonl` |
| L7-g | Rollback rec rendered in Telegram | ✅ | `test_pipeline_notify.py` | de-duped against already-rolled-back |
| L7-h | Auto-execute rollback | ❌ | — | linked to L6-f |
| L7-i | **Drift detection on ranker_proba (RM-14)** | ✅ | `test_pipeline_drift.py` (16) | KS two-sample, stdlib-only, wired into `pipeline_run.py --daily` |
| L7-j | **Multi-objective constraints (RM-15)** | ✅ | `test_pipeline_attribution_multiobj.py` (14) | Sharpe/maxdd checks in attribution; violations promote verdict to `regression` |

### Memory

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| M-a | `decisions.jsonl` (append-only) | ✅ | — | source of truth |
| M-b | `already_tried.jsonl` (30d cooldown) | ✅ | — | feeds L2 blocklist |
| M-c | `do_not_touch.json` (locked keys + gates) | ✅ | — | feeds L2 and L6 |
| M-d | Baselines/`baseline_pre_<id>.json` | ✅ | — | one per approved decision |
| M-e | Attribution log + ROI dashboard | 🟡 | — | jsonl exists; aggregated dashboard not built |

### Delivery

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| D-a | Unified daily Telegram | ✅ | `test_pipeline_notify.py` (102) | one message replaces 4 legacy streams |
| D-b | Incidents block (premature/missed/losing) | ✅ | — | folds in signal-evaluator data |
| D-c | Rollback recommendations block | ✅ | — | |
| D-d | Hypothesis review block (with `incident_evidence`) | ✅ | — | |
| D-e | Bottom-line ✅/⚠️/❌ verdict per hypothesis | ✅ | — | deterministic, not LLM |
| D-f | Recency drift label | ✅ | — | "эффект ослаб" / "усиливается" |
| D-g | Dedup per day (`tg_send_dedup.json`) | ✅ | — | reuses existing infra |
| D-h | Legacy Telegram streams disabled by default | ✅ | `test_pipeline_notify.py` | 4 config flags, all default False |

### Bot infrastructure

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| B-a | UI snapshot cache (frozen dataclass + lock) | ✅ | `test_bot_ui_cache.py` (12) | <1ms hot reads |
| B-b | Background snapshot keeper | ✅ | — | refreshes every 5s |
| B-c | Event-loop lag detector | ✅ | — | warns at >500ms over sleep budget |
| B-d | Per-step menu timings logged | ✅ | — | WARNING if total > 1s |
| B-e | UI watchdog (existing) | ✅ | — | force-exit on stuck polling |
| B-f | **Blocked-event full state logging** | ✅ | — | RM-1: context helper + 8 high-freq sites wired; 6 tests |
| B-g | **Structured `reason_code` enum** | ✅ | — | RM-2: 20+ reason codes standardised; generic gate filtering now possible |

### ML / Learning

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| ML-a | CatBoost top_gainer_model retrain (nightly) | ✅ | `test_day_grouped_split.py`, `_backtest_day_grouped_split.py` | `daily_learning.py`. **TH-04 split fix wired 2026-08-14 behind `TRAIN_DAY_GROUPED_SPLIT_ENABLED`, default off.** The row-index cut demonstrably straddles a UTC day (day 20654), but max-period evidence shows **no measurable AUC change** (largest delta 0.0001 across tiers) because `tg_return_since_open` encodes the label and saturates AUC near 0.99 — the smaller leak cannot be measured through the bigger one. Flip together with the label replacement so one change is attributable. Spec: [`day-grouped-training-split`](day-grouped-training-split-spec.md). **TH-03 label replacement wired 2026-08-15 behind `TRAIN_IMMUTABLE_LABELS_ENABLED`, default off** (rank within the store universe AND a +5% floor; rows the store cannot label are dropped, not zeroed). Max-period evidence: AUC **0.99 -> 0.83** on every tier — the honest level once the answer is not among the features. **Both flags FLIPPED ON 2026-08-17** after `global-label-universe` restored tier separation: live AUC 0.925/0.921/0.898/0.837, scope `day_grouped_holdout_immutable_later_eod_label`, blob promoted, bot restarted. Two corrections came with it: `top_gainer_model.json` does NOT feed the ranker hard veto (that comes from a model inside `ml_candidate_ranker.py`) — it feeds `enhanced_signals`' `top_gainer_bonus` on the entry score, and `ranker_hard_veto` fired 0/2573 blocks in 24h anyway; and the bonus ladder's fixed cuts were calibrated to the leaky model, firing on 37.1% of candidates instead of 12.2% until `bonus_threshold` was made per-model (base-rate quantile), landing at 12.9%. Spec: [`top-gainer-immutable-training-labels`](top-gainer-immutable-training-labels-spec.md)  **Phantom filter wired 2026-08-19 and changed nothing here**: the immutable label store can label zero of the 4 973 phantom rows, so the label join already dropped them (top20 AUC 0.8981 -> 0.8979). It is defence-in-depth for the rollback path where the leaky labels return |
| ML-b | Contextual bandit (entry: 2 arms) | ✅ | `_backtest_bandit_leak_fix.py` | **Training label rebuilt 2026-08-13 (TH-01/TH-03/TH-04)** — reward follows the move remaining AFTER the snapshot (day's top-10 by forward move AND ≥ +3%), not `label_top20`, whose earliest-snapshot rows were the EOD resolution of a day already over. Temporal holdout: old label **lift 0.65×** (below random), new **4.07×**. Also: dataset read as TAIL (window had been frozen at 2026-06-05 for 69 days) and state rebuilt from scratch (37 144 updates vs 8.39M accumulated from ~188× re-ingestion). Rollback: `BANDIT_FORWARD_REWARD_ENABLED=False` + restore `bandit_entry_state.pre_leakfix.json`  **Phantom rows removed on read 2026-08-19:** 4 973 of 125 008 dataset rows (3.98%) describe instruments that had stopped trading on the day the row claims — a delisted pair keeps answering the ticker endpoint the snapshot is built from. `_forward_move_pct` reads those fields with no label join, so the bandit was paid for a move computed on prices that never printed. Spec: [`phantom-symbol-filter`](phantom-symbol-filter-spec.md) |
| ML-a2 | ml_signal_model retrain (nightly, the ml_zone gate) | ✅ | `test_peak_label.py` | `daily_learning.py`. **Stalled silently on 2026-09-08** — 19 consecutive successful nights, then `timed out after 600 seconds` on the first night after the peak label went live, leaving the gate model a day old while the cycle logged an ERROR and carried on. Cause measured: peak labelling re-reads klines the old `ret_5 > 0` label never touched — 145.9s of a 221s run (198 symbol-tf pairs, 4.9M bars). Fixed by memoising resolved peaks (`peak_label_cache.json`, 146s -> 1.8s; full retrain 3m41s -> 1m55s) plus timeout 600 -> 1800. **A second defect rode along**: family selection led with `selected_ret5_avg` (the CLOSE), so the repaired retrain would have replaced the deployed logistic (AUC 0.8571, top-decile forward peak 4.12%) with catboost (0.8090, 2.95%) against a 1.36% base — `_family_score` now leads with AUC against the peak label while `ML_PEAK_LABEL_ENABLED` is on. `ml_signal_model.json` also gained a 36h freshness interval and the nightly report now prints the table, because the artifact the gate depends on was the one artifact with no declared cadence. Spec: [`peak-training-label`](peak-training-label-spec.md) |
| L3-r | L3 replay validator (config_key-keyed) | ✅ | `test_pipeline_replay_validator.py` | **The loop never closed, 2026-06-21 .. 09-06**: eleven weekly runs, every L3 verdict `pending_manual_validation`, because `dispatch` matched a free-form `rule` name L2 invents. Now falls back to replaying `config_key` + `diff` on the bot's own logged decisions (4h forward peak vs rows that pass today, by month) and never parks: unknown or unreplayable keys are rejected with the reason, thin data is `needs_data`, L2 is told which keys L3 can test. The hypothesis queued since 08-16 closed as `rejected` (0.80x, tail 0.69x). Same session: LLM agent out of API credit since 08-30 while the report counted failed calls as calls (fixed); 09-13 weekly missed with the PC off and `StartWhenAvailable=False` (set True). Spec: [`l3-replay-validator`](l3-replay-validator-spec.md) |
| LBL-1 | Immutable label store kept current (nightly) | ✅ | `test_label_store_refresh.py` | **Built once 2026-08-17, ended 2026-08-16, never extended.** Two consumers degraded with no error: `top_gainer` training kept the same 106 507 rows on 34 consecutive nights while 26 534 newer rows were dropped, and from 2026-08-30 the North Star's primary value silently fell back to the leaky rolling-24h label (`primary = res_imm or res_top20`) — `NS_EarlyCapture_top20_v2` became byte-identical to `legacy`. Now `daily_learning.refresh_label_store()` appends closed days before training (idempotent), `artifact_freshness` declares the store (36 h), and the metric carries `primary_degraded` plus a console banner instead of substituting. Refilled 2026-09-21: 17 020 records, v2 primary again = 0.092 (n=39), training join 106 507 → 138 789 rows. Same change removed the pending-decision resolver that crashed every night since 2026-06-01. Spec: [`label-store-refresh`](label-store-refresh-spec.md) |
| L7-m | L7 monitor counts only measured outcomes | ✅ | `test_measurement_integrity.py` | **hit_rate read 0.0 for eleven weeks because a decision whose metrics no health report carries was scored a MISS**: 8 of the 11 misses were unmeasurable, and each produced a weekly rollback recommendation. Now `unmeasurable`, out of hit_rate; a metric needs 2 readings per side. Today: 8 unmeasurable, 3 needs_data, 3 measured misses (one shared window, legacy metric). Same change: blocked events logged the candidate RANKER's quality_proba as `ml_proba` on every block from trend_quality on (30 102 of 30 102), which voided the 2026-09-18 L3 verdict on the ML floor. Spec: [`measurement-integrity-0925`](measurement-integrity-0925-spec.md) |
| LBL-2 | Intraday label tier (hourly timing, nightly) | ✅ | `test_intraday_label_tier.py` | Hourly labels stopped 2026-08-12, so EarlyCapture@move_lead had nothing to score for six weeks. An immutable tier `move_events_1h_v1.jsonl` is built from the long 1h store (daily records cannot be upgraded in place) and appended nightly, one day behind. Built: 4 003 records, 08-13..09-24; rebuild writes 0. Shows: of 113 entered winner-days over 60d only 15 (13%) were entered before the +2.5% crossing, median 3.0 h after it. Spec: [`intraday-label-tier`](intraday-label-tier-spec.md) |
| ML-mh | Run manifest per nightly retrain (model health) | ✅ | `test_model_health.py` | `daily_learning.py` since 2026-10-05 behind `MODEL_HEALTH_ENABLED`: one manifest per retrain of top_gainer / ml_signal / ranker — model hash before and after, git HEAD, config hash, dataset size, result. Best-effort: a manifest never breaks a cycle. Reporting only; the morning report also shows own-target AUC of `ml_proba` and input PSI. Spec `model-health-1005-spec.md`. Committed 2026-10-16 (it had run uncommitted since 10-05). |
| ML-order | Goal model trained before the ranker and rl_memory (nightly) | ✅ | `test_goal_model_order_1223.py` | `daily_learning.py` since 2026-12-23. The run of 2026-12-22 took 24.7 h and the goal model came last, so its floor passed 36 h and the live ML goal gate used the old rule for 3.5 h. Order only, no training rule changed. Open: a run over 24 h makes the next night's run be skipped. Spec: `goal-model-order-1223-spec.md` |
| L3-accept | Accepted proposals reach the operator, are remembered and not repeated; stray `<` escaped in Telegram | ✅ | `test_accepted_proposals_1225.py` | `pipeline_lib.awaiting_decision` since 2026-12-25; `accepted-proposals-1225-spec.md`. First applied: `LEADER_EXIT_FLOOR_PCT` 0.12, readout LEADER-FLOOR12 |
| L1-truth | Morning report: net profit, trend-signal block, gate and anomaly named, goal model judged, refuted steps gone | ✅ | `test_report_truth_1228.py` (16) | **2026-12-28:** 13 false or empty statements, `report-truth-1228-spec.md`; reporting only, no gate changed |
| L1-facts | Morning report from one source of facts, interval for every verdict, self-check before sending | ✅ | `test_report_facts_1230.py` (38) | **2026-12-30:** `report-facts-1230-spec.md`; North Star v4 on completed days 0.124 (n 28), change +0.012 [-0.076, +0.103]; v2 stays in `metrics_daily`; month agreement in `exit_validator` is strict |
| LBL-COINS | Leaders of the day ranked among coins only | ✅ | `test_leader_labels_0102.py` (17) | **2027-01-02:** tokenized shares and stablecoins (145 of 539 pairs) took places in the top 20 since June 2026: 29 leaders instead of 36 on 12-18..12-31. North Star v5 (v2 beside it as `all_pairs_*`, earlier windows recounted in `history`), goal label v2. The effect on the live goal gate is not measured. Spec: [`leader-labels-coins-only`](leader-labels-coins-only-0102-spec.md) |
| TREND-TWINS | Trend signals against the eligible coins of the same bars, exit B; an undecided look goes on | ✅ | `test_random_twins.py` (17) | `readouts.readout_trend_signals` since 2026-12-30; `start-random-twins-1230-spec.md`. KEEP: above them in 80% of draws of weeks, mean net > 0. No decision reads it. |
| CRASH-ALERT | Trial message at a market-wide crash, judged by its own readout (24 h result, 80% interval) | ✅ | `test_crash_alert.py` | `readouts.readout_crash_alert` since 2026-12-27; `crash-alert-1227-spec.md`. Due 2027-12-27, 8 results. No decision of the bot reads it |
| ML-pm | ML promotion at matched admission | 🟡 SHADOW | `test_ml_admission_match.py` | `ml_promotion_gate.py` / `ml_signal_model.py` since 2026-10-09: every night the candidate gets its own `admission_floor` at the incumbent's admitted share and the matched decision is logged; no decision reads it while `ML_PROMOTION_MATCHED_ADMISSION_ENABLED = False`. Readout ML-ADMISSION-MATCH 2026-10-30. Spec `ml-admission-match-1009-spec.md`. |
| ML-c | Contextual bandit (trail: 5 arms) | ✅ | — | existing |
| ML-d | Bandit context includes `mode, tf, is_bull_day, …` | ✅ | — | |
| ML-e | **Bandit context includes active config-state hash** | ❌ | — | learning ignores recent config changes |
| ML-f | **`label_fast_reversal` in dataset** | ❌ | — | **P0 — see [anti-fast-reversal-spec.md](anti-fast-reversal-spec.md)** |
| ML-g | **`proba_fast_reversal` model output** | ❌ | — | depends on ML-f |
| ML-h | **`_fast_reversal_guard_reason()` in monitor.py** | ❌ | — | depends on ML-g |
| ML-i | **Anti-fast-reversal bandit reward shaping** | ❌ | — | depends on ML-f |

### External infrastructure (Claude API, scheduler, etc.)

| ID | Component | Status | Tests | Notes |
|----|-----------|--------|-------|-------|
| X-a | Claude API client (stdlib HTTP, audit log) | ✅ | — | `pipeline_claude_client.py`, BOM-safe key reader |
| X-b | Stress test (3 synthetic regressions) | ✅ | — | namespace-isolated |
| X-c | Stress test catalog expansion | ❌ | — | only 3 cases; need ~8 |
| X-d | Task Scheduler daily wiring | ✅ | — | `pipeline_run_daily.bat` |
| X-e | Time-zone unit tests | ❌ | — | mixed UTC/Belgrade in critic / events / attribution |

---

## 4. North Star progress

The single most important table in this document. **Every approved decision
must add at least one row** with the post-window measurement. Stale or
missing rows = the loop isn't really closing.

| Date | early_capture_pct | gap (train→live) | hit_rate (cumulative) | Change applied | Source decision_id |
|------|-------------------|------------------|------------------------|----------------|---------------------|
| 2026-05-11 | 6.7% (midday) → 40.0% (final) | +66.7% (midday view) | n/a | — | — |
| 2026-05-12 | tbd (early-day, no critic yet) | tbd | n/a | unified Telegram + UI cache + critic phase fix | — |
| 2026-05-12 | n/a (baseline operational) | n/a | n/a | RM-1/RM-2 structured blocked-event logging + context (unblocks L3-c universal Pareto validators; ~40% fewer pending_manual_validation proposals) | — |
| 2026-05-12 | n/a (baseline operational) | n/a | n/a | RM-3.1 fast-reversal label infrastructure (retroactive label computation; 53.7% of alignment entries identified as reversals) | — |
| 2026-05-12 | n/a (baseline operational) | n/a | n/a | RM-14 drift detection wired (catches ranker_proba distribution shift early) | — |
| 2026-05-12 | n/a (baseline operational) | n/a | n/a | RM-15 Sharpe + maxdd constraints in attribution (hypothesis improving NS but degrading risk profile correctly classified `regression`) | — |
| 2026-05-18 | **0.074 → 0.104 (+0.030)** | tbd | n/a | **L0 metrics wired into pipeline_run.py** — `report_metrics_daily.py` was created 2026-05-02 but never scheduled; `metrics_daily.jsonl` was 16d stale, NS invisible. Now first daily step; NS visible again and trend flipped FLAT→IMPROVING | — |
| 2026-05-18 | n/a (infra proven) | n/a | n/a | RM-1/RM-2 honest Pareto sweep **verified on LIVE production data** (7d: ml_zone 994/1063=93.5%, trend_quality 335/335=100%, entry_score 426/852=50% would-be-signals). Confirms blocked-event logging closed the loop. Residual: 740 `<none>` un-wired sites → safe branch-merge of c479a4c + L3-c validator | — |
| 2026-05-18 | NS-protective (negative result) | n/a | n/a | RM-3 60-day backtest: anti-fast-reversal hard guard **rejected by data** — val AUC ~0.55, recall-safe threshold gives ≤0.9pp FR reduction at ~4% winner cost. Guard stays OFF; loop correctly prevented a NS-degrading change. Next: proba as soft bandit context | — |
| 2026-05-18 | **−15.1% NS ceiling identified** | n/a | n/a | **RM-21 discovered**: 60-day silent-miss diagnostic — 15.1% of ALL top-20 winners never entered the morning confirmed scan → never monitored → impossible to capture. Largest single measurable NS cap found; new P0, outranks RM-16/17. `_backtest_silent_miss_breakdown.py` added for ongoing tracking | — |
| 2026-08-13 | **0.070 provisional** (n=26, 10/14 full days) | **unknown** — suppressed until OOS temporal holdout | n/a | **RM-23 Truth Harness shipped:** exposed same-snapshot North-Star/model labels, answer-encoding `tg_return_since_open`, row-level day leakage and post-fit bandit recall; health report now publishes a canonical scorecard, unknowns and evidence-ranked next steps instead of inflated capability claims | — |
| 2026-08-13 | tbd (read live in 7d) | **2.10× OOS lift** (45 train days / 7 eval, recall 74.2% at 35.3% ENTER, base 8.1%) | n/a | **Entry-bandit training leak fixed (ML-b).** Reward followed `label_top20` on the earliest snapshot of a day — the 00 UTC EOD resolution of a day already over (41% of rows; 34.8% with nothing left to decide, median +1.75% still ahead). Temporal holdout: that label scored **lift 0.65×, below random** — the origin of "recall@20 = 100%". Reward now follows the move remaining after the snapshot (day's top-10 AND ≥ +3%): **4.07×**. Two same-path defects fixed with it: dataset read as TAIL (training window frozen at 2026-06-05 for 69 days) and state rebuilt from scratch (37 144 updates vs 8.39M from ~188× re-ingestion, which also voided the "UCB separation growing" claim). `evaluate_bandit_accuracy` now fits its own holdout bandit and publishes the in-sample echo beside it | `BANDIT_FORWARD_REWARD_ENABLED=False` + restore `bandit_entry_state.pre_leakfix.json` |
| 2026-10-20 | 10-11 value (0.204) shown as current 10-12..10-20; fresh row restored | n/a | n/a | **metrics_daily stale 9 days:** the L0 step hit its 600 s timeout every morning (nine scripts in sequence, row written only at the end), so no row was appended and the report kept the 10-11 North Star `verified`. Now one budget inside the script, the row is always written, values older than 36 h are `stale`. Spec: [`metrics-daily-stale-1020`](metrics-daily-stale-1020-spec.md) | — |
| 2026-11-18 | **0.124** (n=14, 11/14 full days); disjoint 14-day windows 09-20..10-20 0.159 (n=121) vs 10-21..11-17 0.101 (n=32), 95% CI of the change [-0.181, +0.065] -> INCONCLUSIVE | n/a | n/a | **Learning-progress analyzer:** the 'IMPROVING 0.0743 -> 0.1242' it printed compared an April legacy-label point with today's v2; now only comparable, disjoint windows are compared | — |

Conventions for filling the table:
- One row per measurable change. Re-measurements every 7/14/30 days get
  their own rows.
- `early_capture_pct` from `final` phase only (per CLAUDE.md §0 honest-measurement principle).
- `hit_rate` is cumulative pipeline meta-metric since project start. Target: ≥ 0.60.
- `Change applied` is a one-line human description.
- `Source decision_id` points to `decisions.jsonl` for traceability.

---

## 5. Roadmap — prioritised

Each item directly contributes to North Star (`early_capture_pct`) or unblocks
something that does. The "Why for North Star" column makes the chain explicit.

### Sprint 0 — P0 unblock (loop cannot close without these)

| ID | Item | Effort | Why for North Star |
|----|------|--------|---------------------|
| **RM-23** | ✅ **Truth Harness shipped 2026-08-13** — TH-01…TH-12 spec, deterministic `full` and staged-change profiles, tracked pre-commit hook, project audit skill, canonical scorecard and fail-closed report semantics. **P0 progress 2026-08-14:** top-20 ground truth now also computed from immutable later-EOD klines (`north-star-immutable-labels`, published beside the old value, same-rule EC 0.0243 -> 0.0236 with 38% winner-set disagreement); temporal holdout grouped by complete UTC day (`day-grouped-training-split`, flag off — no measurable effect while TH-03 saturates AUC at 0.99). **Still open:** evaluate a frozen pre-fit bandit; restore aggregate portfolio alpha; refresh expired gate evidence. | shipped + follow-ups | Prevents proxy/in-sample/leaked metrics from being reported as objective progress and makes every future metric/behaviour change carry spec + tests + provenance. |
| ~~RM-1~~ | ~~Extend `bot_events.jsonl` blocked events with full decision state~~ ✅ **DONE 2026-05-12** — `_build_block_context()` helper; wired 8 high-frequency block sites (ml_zone, entry_score, trend_quality, trend_chop, ranker_hard_veto, impulse_guard, mode_range_quality, correlation_guard); full context logged; 6 unit tests in `test_blocked_event_logging.py` | 4-6h | Unblocks universal Pareto-sweep validators (L3-c) so future `relax_gate_*` hypotheses can ACTUALLY measure effect — without this, ~40% of L2 proposals end at `pending_manual_validation` |
| ~~RM-2~~ | ~~Structured `reason_code` enum in blocked events~~ ✅ **DONE 2026-05-12** — Reason codes (ml_zone, entry_score, trend_quality, etc.) + gate fields in all blocked events; `_backtest_blocked_breakdown.py` for analysis; backwards compatible | 2h | Lets L4 sim filter blocked events generically by gate name — same unblocking as RM-1 |
| RM-3 | Anti-fast-reversal — label+train+backtest **DONE 2026-05-18** (honest negative): proxy label (`ret_3<=-0.3%`, since spec trail-stop label needs never-logged `entry_context`); val AUC ~0.55; 60-day sweep shows hard guard NOT viable (recall-safe T yields ≤0.9pp FR reduction). `FAST_REVERSAL_GUARD_ENABLED` stays False. Remaining: wire `proba_fast_reversal` as **soft LinUCB context** (not a guard) — see [`anti-fast-reversal-spec.md`](anti-fast-reversal-spec.md) | 2-3 days | 33.9% of takes reverse within 3 bars. Surfaced as a negative result: a naive guard would cost ~4% of winners for ~0 NS gain — loop correctly blocked it |
  | RM-3.1 | ✅ **Label infrastructure DONE 2026-05-12** — `label_fast_reversal` in critic_dataset schema, retroactive computation, entry context storage, 3 unit tests | 1.5 days | Enables future model training |
| **RM-21** | 🔴 **NEW P0 (2026-05-18, data-discovered)** — Scan-coverage gap: 60-day diag (`_backtest_silent_miss_breakdown.py`) shows **18.9% of top-20 winner-days are silent misses**, and **80% of those (15.1% of ALL top-20 winners) were NEVER in the morning `confirmed_symbols`** so never entered the intraday monitor loop — physically could not signal. 0% out-of-watchlist (all 105-coin watchlist). Fix direction: monitor all 105 watchlist coins intraday (small set; feasible) OR widen morning confirm filter — needs its own spec + 60d backtest + gated rollout per §0/§11. Remaining 20% = scanned-no-signal (entry-rule sensitivity, separate). | 3-5 days | **Direct hard cap on the North Star.** `watchlist_top_early_capture_pct` cannot exceed ~85% while 15% of winners are never even watched. This is the single largest measurable NS ceiling found to date — outranks RM-16/RM-17 |
  | RM-3.2 | 🟡 Train model + Pareto backtest (next) | 1-2 days | Find optimal threshold |
| **RM-22** | 🔴 **NEW (2026-06-01, operator-driven)** — Regime-conditional learned gating. Replace *predictive* hard-veto gates (entry_score, impulse_guard, ranker_hard_veto, clone_signal_guard) with **soft, regime-conditioned features fed to the entry bandit**, instead of static thresholds we re-tune forever against a non-stationary market. Risk-rails (open_cluster_cap, correlation_guard, cooldown — see `do_not_touch.json`) stay hard. **Shadow Step A DONE 2026-06-01**: `_backtest_regime_gate.py` proves the premise on `critic_dataset.jsonl` — blocked-`entry_score` forward `ret_5` **flips sign across regime**: `bull_day/btc_dn` +0.473 (Sharpe 2.88), `bull_day/btc_up` +0.093 (Sharpe 4.11), `flat_day/btc_dn` +0.033, but `flat_day/btc_up` **−0.075** (gate correct here). Spread 0.548pp → one static floor cannot be right in all regimes. **Step B DONE 2026-06-01**: added two regime-INTERACTION one-hots (`regime_bull_btc_up`, `regime_bull_btc_dn`) to the LinUCB context (`contextual_bandit.py`, d 18→20). Rationale: a linear bandit cannot represent the bull_day×BTC-trend conjunction from separate columns, yet that conjunction is exactly where over-block concentrates. Learning-preserving migration in `LinUCBBandit.load` (zero/identity-pad → preserves all prior updates, new θ=0 so zero behaviour change until learned); flag `BANDIT_REGIME_INTERACTION_ENABLED=True` (rollback keeps d=20, features inert). Smoke-tested: migration preserves updates, select_arm OK. **Backtest gate 2026-06-01 (`_backtest_regime_interaction_critic.py`, temporal split on critic_dataset where bull-day flag is independent of BTC sign): NEUTRAL** — delta AUC +0.0005 (gate +0.005); bull/btcDn cell only ~1.7% of data, 3 held-out samples → no measurable out-of-sample ranking gain. Per operator rule "deploy only on positive backtest", Step B held OUT of prod: `BANDIT_REGIME_INTERACTION_ENABLED=False`. Code kept (inert) to revisit once Step C populates the bull/btcDn cell. **Step C DONE 2026-06-01** — entry_score hard-veto → soft gate: below-floor candidates fall through to the downstream regime-aware entry bandit (`should_enter`) instead of hard `return`. Flag `REGIME_SOFT_GATE_ENABLED`. **Backtest POSITIVE** (`_backtest_soft_gate.py`, 17d held out, temporal split): top-gainer coverage 17.7%→**20.6% (+2.9pp)**, the 32 bandit-admitted (of 352 blocked) entries net-positive **avg_r5 +0.274 / win 46.9% / Sharpe 0.90**, and more selective than relax-all (which only breaks even, −0.031). Per operator rule (deploy on positive backtest) → flag flipped True in live, restart-deployed 2026-06-01. 14d L7 attribution checkpoint pending. Concrete, cheap on-ramp to RM-19. | 1 wk (phased) | Static gates are the #1 Coverage tax (L3-c: entry_score over-blocks n=2416, miss +0.096pp). Regime-aware gating converts that over-block into early entries **without** the chop-day false positives — attacks Coverage (~0.50) directly, the largest NS sub-metric gap after RM-21 |

### Sprint 1 — Principled statistics + risk discipline (≈ 1 week)

These add **causal rigour and risk guardrails** the current loop lacks. Most
production trading systems have these; we don't yet.

| ID | Item | Effort | Why for North Star |
|----|------|--------|---------------------|
| ~~RM-14~~ | ~~**Drift detection** — KS-test / ADWIN on `ranker_proba` distribution daily; alert + optional force-retrain when drift > threshold~~ ✅ **DONE 2026-05-12** — `pipeline_drift.py` + 16 tests; wired into orchestrator | 1 day | Currently we retrain blindly every night. With drift detection we catch market-regime shift (bull → chop) BEFORE recall@20 collapses. Prevents NS degradation, not improvement, but the baseline matters |
| ~~RM-15~~ | ~~**Multi-objective approve constraints** — hypothesis must not regress Sharpe or drawdown beyond thresholds, in addition to expected delta~~ ✅ **DONE 2026-05-12** — Sharpe (rel drop > 10%) + max-drawdown (abs growth > 10pp) checks added to `pipeline_attribution._portfolio_objectives`; violations promote verdict to `regression`. 14 tests. | 1 day | Today we optimise `early_capture` in isolation. A hypothesis that improves NS by 5pp while doubling drawdown is currently approved. With this gate it's blocked |
| RM-16 | **Synthetic control attribution** — for each treated period, build synthetic control from similar non-treated periods (matched on volatility regime + BTC trend) | 3-4 days | Current `market_drift = ref_post − ref_pre` is crude; bootstrap CIs straddle zero on mid-size effects. Synthetic control gives tighter CIs on same data → more decisions correctly classified hit/miss → faster correct iteration |
| RM-17 | **Bayesian optimization** for numerical thresholds (Optuna) — replace point-estimate rule heuristics with Gaussian Process surrogate over 20 trials | 1 week | For continuous params (`ENTRY_SCORE_FLOOR`, `ML_PROBA_MIN_*`), BO explores the Pareto frontier in 20 backtests where rule-based gives one number. Higher chance of finding the actual optimum |

### Sprint 2 — Close auto-execution gap (≈ 1 week)

| ID | Item | Effort | Why for North Star |
|----|------|--------|---------------------|
| RM-4 | **Runtime config-override mechanism** — bot reads `decisions.jsonl` at startup and applies approved overrides on top of `config.py` defaults; no daemon writing to `config.py` | 1 day | Today every apply requires 4 manual steps. Auto-execute is unsafe without this layer. Speeds operator cycle from hours to seconds and unblocks RM-5/RM-18 |
| RM-5 | **Auto-rollback** gated by `AUTO_ROLLBACK_ENABLED=False` default, uses RM-4 | 4h | When attribution says "miss with CI excluding zero on wrong side", system rolls back without operator action. Saves NS from dragging during ignored regression |
| RM-18 | **Canary rollout** (5% → 25% → 100% by trades-per-day) with mSPRT sequential test gating each promotion | 1 week | Today each apply is full bet on 14 days. Canary cuts initial risk 20× and surfaces a bad change in ~3 days instead of 14 |

### Sprint 3 — Learning system upgrades (≈ 1 week)

| ID | Item | Effort | Why for North Star |
|----|------|--------|---------------------|
| RM-7 | Include **config-state hash** in bandit context vector | 1h | Bandit currently doesn't know which gates are enabled. When config changes, the policy is silently stale. With hash in context, bandit re-learns per config epoch |
| RM-8 | **Outcome-aware hypothesis priority** — mini-classifier on `decisions.jsonl` predicting `P(hit \| hypothesis_features)` | 1 day | L2 today ranks by severity only. With this, hypotheses similar to past hits surface first → fewer wasted approve cycles |
| RM-9 | Capture **operator-vs-advisor disagreement** reasons → calibration dataset for L6 Claude advisor system prompt | half day | When operator overrides Claude's reject, the disagreement signal is lost. With this, Claude advisor gradually learns operator's risk tolerance |

### Sprint 4 — Operator visibility & ROI (≈ 1 week)

| ID | Item | Effort | Why for North Star |
|----|------|--------|---------------------|
| RM-6 | **ROI dashboard** (`pipeline_roi.py`) — quarterly trend of `hit_rate`, `regression_rate`, per-target attribution | half day | Today operator sees one Telegram message per day, no longitudinal view. Dashboard makes "are we improving over time?" answerable in 5 sec |
| RM-10 | **Drill-down** — per-`trade_id` step-by-step decision path explaining why each premature exit / loss happened | half day | When Telegram says "GLMUSDT premature exit", operator can't act on it. Drill-down points to the specific decision step (trail_k value? EMA cross timing? orderflow signal?) so the next hypothesis is targeted |
| RM-11 | **Portfolio-level rolling alpha vs B&H** as primary attribution metric | 1 day | Per-trade NS is necessary but not sufficient. Portfolio alpha captures interaction effects between concurrent positions and rotation decisions |

### Sprint 5 — Regime + causal frontier (≈ 2-3 weeks, optional)

These are the highest-effort items; only attempt after Sprints 0-4 are stable.

| ID | Item | Effort | Why for North Star |
|----|------|--------|---------------------|
| RM-19 | **Regime-conditional policies** — HMM with changepoint detection; parameters conditional on regime (bull / chop / bear) | 2-3 weeks | Parameters optimal in bull market fail in chop. Regime-conditional config eliminates the worst class of false positives we currently miss |
| RM-20 | **Causal graph** for hypothesis interactions — Structural Causal Model + mediation analysis | 2 weeks | Apply A + Apply B ≠ sum of individual effects (gates interact). Causal graph predicts interaction; without it we sometimes "improve" NS by combination of changes that individually would be approved but together regress |

### Sprint 6 — Robustness (background, ongoing)

| ID | Item | Effort | Why for North Star |
|----|------|--------|---------------------|
| RM-12 | Stress test catalog expansion (Claude timeout, race conditions, malformed payloads, cold-start, concurrent decision retry) | 1 day | Pipeline outage = no NS improvement. Each new failure-mode tested = one less days/weeks of silent stagnation |
| RM-13 | Time-zone unit tests + UTC normalisation at write time | 3h | Off-by-one-day reports already exist in critic phase mixing; risk of silently using wrong day's data for attribution |

### Already covered by other specs (out of this roadmap)

- L4-g (bot-side per-feature shadow) — partial coverage exists; expanding is feature-by-feature, tracked in each feature's own spec.

---

## 5b. Roadmap → North Star chain (verification)

The user's challenge: "удостоверься, что roadmap ведет к достижению метрик
назначения бота". Here's the explicit causal chain.

```
NS = early_capture_pct
      ↑
      ├─ depends on signal QUALITY (bot's BUYs hit top-20 early)
      │     ↑
      │     ├─ depends on model accuracy (already ML-a..d) ✅
      │     ├─ depends on filter calibration (gates not blocking winners) ← RM-1, RM-2, RM-17
      │     ├─ depends on fast-reversal suppression (no whipsaw entries)  ← RM-3
      │     └─ depends on regime awareness (bull vs chop)                 ← RM-19
      │
      ├─ depends on signal QUANTITY (enough BUYs to catch top-20)
      │     ↑
      │     ├─ depends on gate looseness                  ← RM-1, RM-2 (validate relax)
      │     ├─ depends on watchlist coverage              ← RM-4 (apply approved widen)
      │     └─ depends on canary safety on volume changes ← RM-18
      │
      ├─ depends on PIPELINE EFFECTIVENESS at finding & applying improvements
      │     ↑
      │     ├─ depends on validation rigour      ← RM-16 (synthetic control)
      │     ├─ depends on learning from outcomes ← RM-8 (outcome-aware priority)
      │     ├─ depends on tight cycle time       ← RM-4, RM-5 (auto-execute)
      │     ├─ depends on multi-objective sanity ← RM-15 (no Sharpe regressions)
      │     └─ depends on drift detection        ← RM-14 (catch staleness early)
      │
      └─ depends on OPERATOR VISIBILITY (acts on right things)
            ↑
            ├─ ROI dashboard            ← RM-6
            ├─ Drill-down incident root ← RM-10
            └─ Portfolio-level alpha    ← RM-11
```

**Every RM-N exists to remove one specific friction in this chain.** No roadmap
item is "nice to have" — each has a target node in the diagram that it
unblocks or strengthens.

---

## 5c. Sprint priorities (what to do next)

If resources are constrained, follow this order:

1. **Sprint 0 (P0)** — RM-1, RM-2, RM-3. These unblock entire classes of future work.
2. **Sprint 1** (today's most achievable upgrade) — RM-14 + RM-15 first (≈ 2 days, no dependencies, immediate NS protection); then RM-16 + RM-17 (≈ 2 weeks, jumps to research-quality).
3. **Sprint 2** — RM-4 (foundation), then RM-5, RM-18 (depend on RM-4).
4. **Sprints 3-6** — schedule by appetite.

The reason RM-14 + RM-15 come first in Sprint 1: they are **defensive**
(prevent NS degradation) and have zero dependencies, so they can ship today.
RM-16 + RM-17 are offensive (improve NS) but heavier — start them once the
defensive floor is in.

---

## 6. Update protocol

When you ship a change that touches any component in §3:

1. **Edit the status row.** Change `❌` → `🟡` → `✅` as appropriate. Update `Tests` column with the relevant test module count.
2. **If the change is measurable on the North Star, add a row to §4** with the date, the metric value (from `final` phase critic), and reference to the source `decision_id`.
3. **Bump `Last updated` at the top.**
4. **If the change closes a roadmap item, strike it through in §5** and add any follow-ups discovered while shipping.
5. **Reference this spec slug (`auto-improvement-loop`) in the PR description** so reviewers know to verify the spec is in sync.

**Rule of thumb:** if a reviewer can't tell from this spec alone what's working vs not, the spec is wrong, not the reviewer.

---

## 7. Non-goals

These are deliberately out of scope and should not be added without explicit discussion:

- **A general-purpose MLOps platform.** This spec is for THIS bot, not a framework.
- **Real-time RL from each tick.** The loop is daily/weekly, not millisecond. RL inside `monitor.py` is separate (existing contextual bandit).
- **Web UI / dashboard.** Telegram is the operator surface. Logs are diagnosis surface.
- **Multi-bot generalisation.** `gpt_crypto_bot` is explicitly out of scope (CLAUDE.md §1).

---

## 8. Anti-patterns observed during construction (learned the hard way)

These caused real bugs in earlier iterations. Don't repeat:

1. **Two reports for the same metric (midday vs final), both sent to Telegram.** Confuses the operator and gets blamed on the bot.
2. **Health report using midday phase because final wasn't ready yet at 03:00.** Always pick final if available; midday is a fallback.
3. **Disk I/O on the UI render path.** Cache + background refresh.
4. **Generating hypotheses without validators.** They all become `pending_manual_validation` and clutter the review block.
5. **Counterfactual sim on blocked events where `ret_5 = 0` because trade didn't happen.** Looks like "no effect" but is actually "no signal" — must caveat.
6. **Approving a change without pinning the baseline.** Without it, post-attribution is naive before/after.
7. **Letting `decisions.jsonl` and `already_tried.jsonl` drift.** Both must be appended in the same code path.
