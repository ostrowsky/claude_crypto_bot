# Accepted proposals reach the operator; leader floor 8% -> 12% (2026-12-25)

- **Status:** operator-approved 2026-12-25 ("Да, и исправь отчёт")
- **Truth-harness invariants:** TH-07, TH-08, TH-10, TH-12, TH-13
- **Tests:** `files/test_accepted_proposals_1225.py`, `files/test_leader_exit.py`

## 1. What was wrong

Between 10-11 and 12-20 L3 accepted eight proposals on four exit settings. None was applied, none was refused:

1. `pipeline_validator` sets an accepted proposal to `validated`; `pipeline_notify` and
   `bot_health_report` look only at `pending_validation`. The better the verdict, the less visible it was.
2. The morning block showed instead a `needs_review` proposal with a zero effect as "Можно применить (осторожно)".
3. Only rejections were written to `already_tried.jsonl`, so L2 proposed the same key and direction again.
4. `PSI < 0.25` in the model-health block is not valid Telegram HTML. From 11-17 to 12-25, 18 of 28 sends
   lost the message part that contained it (HTTP 400).

## 2. Required behaviour

- R1. `pipeline_lib.awaiting_decision()`: status `validated`, verdict `accept`, no decision recorded for the id,
  key not locked, live value still equal to `diff.from`; the newest one per (key, direction). The check itself is at most 60 days old. A decision also covers older copies of the same (key, direction).
- R2. The next-step block shows these first, in plain Russian with the effect; the health report counts them.
- R3. `needs_review` from `exit_validator` / `goal_validator` means the criterion was not met: never "можно применить".
- R4. L3 accept is written to `already_tried.jsonl` (`stage = accepted`).
- R5. L2 drops a proposal whose (key, direction) awaits a decision or was decided in the last 30 days.
- R6. Every outgoing part has `<` escaped unless it starts an allowed tag. On a 400 "can't parse entities"
  the part is sent once more as plain text, so a report is never lost to markup.

None of R1-R6 changes a trading decision.

## 3. Leader floor 12%

Offline, exploratory split (same replay as `exit_validator`, 5 774 trades of 15m since 03-01), rocket-days / all trades, pp per trade:

| change | after its first proposal | rocket-days | all trades |
|---|---|---|---|
| **floor 8 -> 12%** | from 10-11 (n 56 / 1 324) | **+0.248 [+0.030, +0.527]** | -0.008 [-0.029, +0.013] |
| lost bars 4 -> 8 | from 10-18 (41 / 1 179) | +0.012 [-0.042, +0.076] | +0.001 [-0.016, +0.020] |
| alignment 8 -> 10% | from 12-13 (4 / 121) | 0.000 | -0.057 [-0.145, +0.028] |
| min ret 3 -> 1.5% | from 10-11, NOT unseen (56 / 1 324) | +0.162 [-0.094, +0.516] | -0.037 [-0.076, +0.004] |
| floor + lost + min ret | from 10-18, partly seen (41 / 1 179) | +0.616 [+0.123, +1.137] | -0.065 [-0.120, -0.009] |

Maximum-period backtest of the floor (every replayable 15m trade, 2026-03-01..12-25): rocket-days +0.204 [+0.081, +0.365], all +0.001 [-0.012, +0.016], 103 changed trades; without
the five best the sum is negative. The change keeps leaders longer; it is NOT shown to raise total profit.
Only the floor is applied. The other three are recorded as deferred.

- `LEADER_EXIT_FLOOR_PCT = 0.12` (was 0.08). **Rollback:** 0.08 + restart.
- Readout `LEADER-FLOOR12`, fixed before the window opens. Trades entered from 2026-12-27, replayed at 12% and at
  8%. Trades whose replay has not closed yet are left out. Due 2027-03-27, >= 60 days, >= 30 changed trades.
  - KEEP: rocket-day mean > 0 AND all-trade lower 95% >= -0.10 pp AND all-trade upper 95% >= 0.
  - ROLLBACK: all-trade upper 95% < 0, OR all-trade lower 95% < -0.10 pp, OR rocket-day upper 95% < 0.
  - Otherwise inconclusive. The KEEP bar on rocket-days is the mean, not the bound: at ~0.45 changed trades a day
    the bound is out of reach, and the claim being kept is "no harm", not "proven gain".
- Side effect: `WEAK-HOLD-SHADOW` replays its leader switch with the live parameters, so its past days are now
  replayed at 12% too. Its rule and criterion are unchanged.

The 60-day limit is `pipeline_lib.ACCEPT_VALID_DAYS`.

## Follow-up 2026-12-26: the remaining test failures (TH-12, TH-13)

- **A real defect, found through a flaky test.** `build_incidents_block` read a report age of exactly 0.0 h as "no
  timestamp" (`age or 1e9`), so the block vanished when the report was written within one clock tick. Now only `None`
  means undated. Reproduced first by `test_report_generated_this_instant_is_fresh`. The morning report itself reads
  reports about an hour old, so past reports were not affected.
- `test_none_when_no_log` read the live rollback log, and `test_unknown_ex1...` the live alert-budget result: both failed
  wherever those files existed. The tests are now isolated; the code under them did not change.
- `test_notify_blocks_never_raise` read the live nightly-model log; isolated the same way (test only).
