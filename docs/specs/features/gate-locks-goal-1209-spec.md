# Gate locks re-verified by the goal (2026-12-09)

- **Slug:** `gate-locks-goal-1209`
- **Status:** evidence refreshed; **no trading behaviour changed**
- **Owner:** operator + Claude. Operator, chat 2026-12-09: «Refresh the gate evidence — yes».
- **Trigger:** the red flag `RF_gate_evidence_stale` was critical: the `do_not_touch` evidence was
  69 days old against a 30-day budget.
- **Method:** the same as `valid-proposals-1001-spec.md` §1.
  `files/_replay_locked_gates_goal.py` (code b7a82c8, unchanged since 10-01) runs
  `goal_validator.validate_gate_off` for each lock. The gate is removed entirely, and the run asks
  two questions on the bot's own decisions over the maximum period: are more winner-days entered
  before the first +2.5% crossing, and are the added trades non-inferior (lower bound ≥ −0.10 pp)?
- **Rollback:** `.runtime/pipeline/do_not_touch.pre_1209.json` holds the file as it was before the
  write.
- **Truth harness:** TH-06 (the bot's own decisions), TH-08, TH-10 (lock evidence refreshed),
  TH-11 (goal, not a proxy), TH-13.

## Result

| lock | window, winner-days | goal if removed | trades: combined − current | verdict |
|---|---|---|---|---|
| trend_1h_chop | 05-01.., 552 | 10.1% → 10.9% (+0.78 pp) | −0.868 pp [−2.393, +0.328] | **confirmed** (fails non-inferiority) |
| open_cluster_cap | 05-01.., 552 | +0.00 pp | +0.007 pp [+0.000, +0.013] | **confirmed** (no goal gain) |
| ml_proba_zone | 09-07.. (model era), 240 | 8.3% → 13.6% (+5.25 pp) | −0.006 pp [−0.093, +0.081], months 3 of 4 | **unsupported** → `contested` |
| mode_range_quality | 05-01.., 552 | +2.24 pp | +0.034 pp [+0.007, +0.064] | unsupported; already released 10-01, so no change |
| mtf, cooldown | — | — | — | not replayable: never logged as blocked events |

Against 10-01:
- `trend_1h_chop` and `open_cluster_cap` hold.
- `ml_proba_zone` flipped. On 10-01 it was confirmed: +2.62 pp, trades −0.122 [−0.274, +0.032].

## Why `ml_proba_zone` flipped — and why it changes nothing live

The ML hard block has been decided by the GOAL model since 2026-12-03. The flag
`ML_GOAL_GATE_ENABLED` was switched on by the operator (ff82fa4), and its readout ML-GOAL-GATE is
due 2027-01-01.

Blocks by reason code, counted on `bot_events.jsonl`:

| days | `ml_zone` per day | `ml_goal_gate` per day |
|---|---|---|
| 11-21..12-02 | 55–2 066 | 0 |
| 12-03 | 31 | 558 |
| 12-05..12-09 | **0** | 67–3 118 |

So this lock's population is the OLD live-label ML gate on 09-07..12-03. That gate no longer runs.
The result agrees with the evidence that replaced it: ML-GOAL-SHADOW was KEEP on 11-23.

- The script moves an unsupported lock to `contested` and never relaxes anything. The morning report
  then shows an operator step.
- What is left is bookkeeping: mark the lock as superseded by `ml_goal_gate`. Nothing in the bot
  changes either way.

## Caveats

- `validate_gate_off` still has its known defect (`corr-guard-goal-1016-spec.md`): blocks of the
  portfolio limit have no stage, so the downstream pass rate p can read 1.0. It does not move these
  verdicts:
  - `open_cluster_cap` has no newly reachable day;
  - `trend_1h_chop` fails on trades, not on reach.
- mtf and cooldown stay unverifiable from the bot's decisions, as on 10-01.

## Operator decision (2026-12-09)

Operator, chat: «Yes, mark it» — the `ml_proba_zone` lock is released as superseded by
`ml_goal_gate`.

- In `do_not_touch.json` it moved from `contested` to `released`, with `superseded_by`,
  `release_reason`, the successor readout ML-GOAL-GATE and this spec. `contested` is now empty.
- The morning report's P1 step `decide_contested_gate_ml_proba_zone` (`bot_health_report.py`, it
  reads `contested` only) no longer appears.
- No code reads `released`. Nothing in config or in the live bot changed.
- Backup before the edit: `.runtime/pipeline/do_not_touch.pre_mark_1209.json`.
