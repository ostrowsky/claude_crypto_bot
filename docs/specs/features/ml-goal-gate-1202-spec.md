# ML gate on the GOAL-label model, behind a flag (2026-12-02)

- **Slug:** `ml-goal-gate-1202`
- **Status:** code behind `ML_GOAL_GATE_ENABLED = False`. Switching it on is the operator's decision and needs a bot
  restart.
- **Rollback:** `ML_GOAL_GATE_ENABLED = False` plus a restart. The shadow (`ML_GOAL_SHADOW_ENABLED`) keeps running
  either way.
- **Truth harness:** TH-03, TH-05, TH-06, TH-07, TH-10, TH-11, TH-12.
- **Follows:** [`ml-goal-shadow-1012`](ml-goal-shadow-1012-spec.md). Its readout `ML-GOAL-SHADOW` returned **KEEP** on
  2026-11-23 (final): early winner-days **+5.25 pp [+1.77, +8.81]** on 67 days, 0 days lost; per trade **+0.201 pp
  [−0.02, +0.452]**. By that spec KEEP means "propose switching the gate to the GOAL label, as a separate flagged change
  with its own floor". This is that change.

## 1. What the shadow proved, and what it did not

The readout admitted, for each ISO week, the top `round(s·n)` rows of that same week by `goal_score`, where `s` was the
share the live gate admitted that week. That rule looks at the whole week, so a live gate cannot use it.

**Check before this spec (2026-12-02, exploratory: the same events the readout already used).** I reran the readout
on 2026-10-13..11-22 with a **causal** admission:
- for each day, the floor comes from the previous 7 full days only;
- `s` is the share of those rows the old rule passed, and the floor is the score at rank `round(s·n)` among them;
- with fewer than 300 rows in those days there is no floor and the old rule decides.

| admission | early winner-days | per trade | admitted vs old rule |
|---|---|---|---|
| weekly, after the fact (registered) | +5.18 pp [+1.82, +8.97] | +0.183 [+0.004, +0.381] | — |
| causal, previous 7 days | +5.18 pp [+1.82, +8.97] | +0.201 [−0.038, +0.440] | 0.97× overall |

- The registered row reproduces the readout within the event set: the final readout had 5.25 [1.77, 8.81].
- The goal number is the same to the digit. The gained days come from rows both rules admit; this was not checked row
  by row.
- **By day the causal rule is unstable:** it admitted 0.34×..3.26× of the old rule's volume (p10..p90). By ISO week it
  admitted 0.65×..1.78×, and 0.97..1.03× over the last three weeks. The cause is the score scale: the model is retrained
  nightly, and the median `goal_score` moved between 0.0019 and 0.0194 from day to day.

## 2. The change

1. **Nightly floor.** After its training, `ml_goal_shadow.main()` computes the floor from the `ml_goal_shadow` events of
   the previous `ML_GOAL_GATE_WINDOW_DAYS = 7` full UTC days. It writes `files/ml_goal_gate_floor.json` atomically:
   `floor`, `share`, `n_rows`, `from`, `to`, `computed_at`, `model_trained_at`.
   - With fewer than `ML_GOAL_GATE_MIN_ROWS = 300` rows no file is written.
   - The ranking uses only non-null scores; `n` counts every row.
2. **Live decision** (`ml_goal_gate.gate_decision`), at the existing ML hard-block point in `monitor.py`:
   - flag off → the old rule (`ml_proba` in `[ml_min, ml_max]`), source `ml`;
   - flag on, a goal score, and a floor file younger than `ML_GOAL_GATE_FLOOR_MAX_AGE_H = 36` h → pass iff
     `goal_score >= floor`, source `goal`;
   - flag on but no score or no fresh floor → the old rule, source `ml_fallback`. The gate fails to the old gate, never
     open.
   - Only the hard block changes. The `ml_proba` bonus to `candidate_score` (`ML_GENERAL_SCORE_WEIGHT`) is unchanged.
3. **Logging.** The `ml_goal_shadow` event keeps its fields; `live_pass` still means **the old rule passes**, so the share
   that anchors the floor does not change meaning once the gate is on. New fields: `goal_floor`, `gate_source`,
   `gate_pass`.
4. **Block reason.** A goal block is logged as `reason_code = "ml_goal_gate"` (stage `ml_proba_zone`, so every gate
   report keeps counting it at the same place), with the score and the floor in the text.

## 3. Readout after switching on — fixed now

`ML-GOAL-GATE`, window from the day the flag is on, due 28 comparable days later. The old rule's decision stays logged
(`live_pass`), so the old gate is now the counterfactual: the same goal arithmetic and per-trade statistic as
`ML-GOAL-SHADOW`, with the roles swapped.

| verdict | condition |
|---|---|
| KEEP | Δ ≥ +0.5 pp AND its lower bound > 0 AND the per-trade lower bound ≥ −0.10 pp |
| ROLLBACK_SUGGESTED | Δ ≤ 0 OR the per-trade upper bound < −0.10 pp |
| INCONCLUSIVE | otherwise; extend the window, criteria never loosened |

ANOMALY at once:
- `ml_fallback` on more than 20% of gate rows on 2 days running;
- over the trailing 7 days, the goal gate admits outside [0.5×, 1.5×] of what the old rule would;
- more than 5% null scores.

The readout code is written before the flag is switched on; switching on without it is not allowed.

**How it is computed (added 2026-12-02, before the code).**
- **Rows:** `ml_goal_shadow` events that carry `gate_source` (`goal` or `ml_fallback`), i.e. logged with the flag on.
  The actual decision is `gate_pass`; the counterfactual is the old rule's `live_pass`.
- **Shared code:** the goal arithmetic and the per-trade statistic of `ML-GOAL-SHADOW` move unchanged into
  `readouts._goal_vs_alt(r, ctx, rows, alt)`. There `rows[k]["live_pass"]` is the actual decision and `alt` is the
  counterfactual admitted set. `readout_ml_goal_shadow` calls it with the weekly GOAL admission, exactly as before.
  `readout_ml_goal_gate` calls it with `live_pass := gate_pass` and `alt :=` the rows the old rule passed.
- **Sign:** `_goal_vs_alt` measures "counterfactual minus actual", so for the gate readout that is old minus goal.
  The gate readout flips it: Δ = −Δ(old − goal), its interval is [−hi, −lo], and the same for the per-trade statistic.
  The estimator is asymmetric (lost days are counted exactly, gained ones through p), so the flipped number is "what
  reverting to the old rule would cost", not a mirror of the shadow readout. Disclosed here, before any data.
- **Equivalence check of the move:** `readout_ml_goal_shadow` on the events up to 2026-11-23 must give the numbers
  measured before the move: goal +5.18 [+1.82, +8.97], per trade +0.183 [+0.004, +0.381].
- **Registry entry:** added when the flag is switched on, with `window_from` = the first full UTC day with the flag on,
  `due` = 28 comparable days later, `min_days` 28, `min_trades` 20, `fn` `readout_ml_goal_gate`,
  `flag` `ML_GOAL_GATE_ENABLED`. There is no entry while the flag is off.
- **Anomaly**, computed by `goal_gate_anomaly(rows, comparable, model_age_days)`:
  - the share of `ml_fallback` rows is above 20% on 2 consecutive days;
  - over the last 7 days with rows, the ratio of admitted rows (gate vs old rule) is outside [0.5, 1.5];
  - more than 5% null scores;
  - the model is older than 3 days at the latest row.

Tests for this part (before the code):
- `gate_rows` keeps only events with `gate_source`, and maps `gate_pass` → `live_pass` and `live_pass` → `old_pass`;
- `goal_gate_anomaly` fires on each of the four conditions and not on a clean set;
- `readout_ml_goal_gate` passes the swapped rows and the old-rule set to `_goal_vs_alt`, flips the goal and per-trade
  numbers and their intervals, and applies the verdict table to the flipped numbers;
- the readout is registered in `FNS`.

## 4. Tests (before the code, `files/test_ml_goal_gate_1202.py`)

1. `compute_gate_floor(rows, day, window_days, min_rows)`:
   - the floor is the score at rank `round(s·n)`;
   - rows of the decision day and later are not used;
   - nulls are not ranked but are counted in `n`;
   - below `min_rows` there is no floor.
2. `write_floor` / `read_floor`: written atomically; a missing file, an older file than the age limit, or an unreadable
   file reads as `None`.
3. `gate_decision`: flag off, flag on with a fresh floor (and `score == floor` passes), no score, stale floor — each
   gives the expected pass and source.
4. `botlog.log_ml_goal_shadow` writes `goal_floor`, `gate_source`, `gate_pass` and keeps the old fields.
5. `ml_goal_shadow.main()` writes the floor after training (training and events mocked).
6. Config defaults: `ML_GOAL_GATE_ENABLED False`, `ML_GOAL_GATE_WINDOW_DAYS 7`, `ML_GOAL_GATE_MIN_ROWS 300`,
   `ML_GOAL_GATE_FLOOR_MAX_AGE_H 36`.
7. Wiring: the ML hard-block in `monitor.py` decides through `gate_decision` and blocks with `ml_goal_gate` on a goal
   block.

## 5. What this does not do

- It does not switch the gate on.
- It does not retrain or change the GOAL model.
- The maximum-period evidence remains the 03-24..10-12 walk-forward of `goal-aligned-ml-label-1012` (a ceiling without
  downstream gates) plus the 31-day shadow. There is no longer backtest of the live switch itself.
- It does not touch `ML-ADMISSION-MATCH` (in ANOMALY since its due date); that is separate work.

## 6. Journal

### 2026-12-02 — spec

Written after the causal check in §1. Code, tests and readout follow.

### 2026-12-02 — tests (before the code)

`files/test_ml_goal_gate_1202.py`: 12 tests. Before the code all 12 fail: no module `ml_goal_gate`, no config keys,
no new `botlog` fields, no wiring in `monitor.py`.

### 2026-12-02 — code, flag OFF

- `files/ml_goal_gate.py`: `compute_gate_floor`, `write_floor`, `read_floor`, `gate_decision`, `load_rows`,
  `nightly_floor`.
- `ml_goal_shadow.main()` writes the floor after training; a failure there never fails the shadow retrain.
- `monitor.py`: `_ml_goal_score` (in a worker thread) and `_ml_goal_shadow_log` (with the gate fields). The hard
  block decides through `gate_decision`; a goal block is `ml_goal_gate` in both the `blocked` event and the critic row.
- `botlog.log_ml_goal_shadow` has optional `goal_floor`, `gate_source`, `gate_pass`.
- Config: `ML_GOAL_GATE_ENABLED = False`, `_WINDOW_DAYS 7`, `_MIN_ROWS 300`, `_FLOOR_MAX_AGE_H 36`.
- CLAUDE.md and PROJECT_CONTEXT.md updated.

With the flag off the decision is the old rule exactly; the only live change after a restart is three more fields in
the `ml_goal_shadow` event.

Checks:
- 13 of 13 gate tests (one added with the code: the monitor log keeps `live_pass` as the old rule when the goal gate
  passes) and 16 of 16 shadow tests.
- The bot tests that touch `monitor` / `botlog`: 577 run. The same 34 fail with and without this change (pre-existing).
  One more, `test_T35_lru_eviction_no_full_clear`, failed once in the full run with the change and passes 3 of 3 alone
  in both checkouts: order-dependent state in `ml_dataset`, not this change.
- Not done: the code of readout `ML-GOAL-GATE`; a restart of the bot.

### 2026-12-03 — readout tests (before the code)

`TestGateReadout` in `files/test_ml_goal_gate_1202.py`: 3 tests (rows with roles swapped, the four anomaly
conditions, the readout passing swapped rows to `_goal_vs_alt` and flipping the numbers). Before the code all 3 fail:
no `gate_rows`, `goal_gate_anomaly`, `_goal_vs_alt`.

### 2026-12-03 — readout code

- `readouts._goal_vs_alt(r, ctx, rows, alt, out)`: the goal arithmetic and per-trade statistic of `ML-GOAL-SHADOW`,
  moved unchanged. `readout_ml_goal_shadow` builds its rows as before and calls it with `goal_shadow_admit(rows)`.
- `gate_rows`, `goal_gate_anomaly` (the four conditions of §3) and `readout_ml_goal_gate` (roles swapped, sign flipped,
  raw numbers kept as `old_minus_goal`); registered in `FNS`. No registry entry: it is added when the flag is switched on.
- Two tests added with the code: there is no registry entry while the flag is off, and the shadow readout passes its
  weekly admission to `_goal_vs_alt`.

Checks:
- 18 of 18 gate tests and 16 of 16 shadow tests. (A run through `pyembed` from the worktree first imported the main
  checkout's older test module; the counts above come from a run with the worktree first on `sys.path`.)
- Equivalence of the move, on the live events up to 2026-11-23: `readout_ml_goal_shadow` gives goal +5.18
  [+1.82, +8.97], per trade +0.183 [+0.004, +0.381], verdict KEEP — the numbers measured before the move.
- `readout_ml_goal_gate` on the same window: 0 rows, note "the flag has not been on", no anomaly.
- Bot tests that import `readouts`: 155 run, 0 fail with the change; the base has 1 unrelated failure
  (`test_notify_blocks_never_raise`).

The flag stays off. Switching it on (registry entry, restart) is the operator's decision.

### 2026-12-03 — switch-on tests (before the change)

Operator: "Yes, switch on". Tests changed first: `test_defaults` expects `ML_GOAL_GATE_ENABLED = True`, and
`test_registry_entry_exists_iff_the_flag_is_on` expects one `ML-GOAL-GATE` entry (`window_from` 2026-12-04, the first
full UTC day after today's restart; `due` 2027-01-01, 28 days; `min_days` 28, `min_trades` 20). Both fail before the
change.

### 2026-12-03 — switched on (operator)

`ML_GOAL_GATE_ENABLED = True`; registry entry `ML-GOAL-GATE` (window 2026-12-04..2027-01-01). Tests: 18 of 18 gate,
16 of 16 shadow, 155 of 155 readout-related bot tests. Live only after a bot restart.

Found at switch-on: no floor file exists yet. The nightly learning run of 2026-12-02 has hung since 05:06 that morning,
and the 12-03 run was refused because the first one was still running. Its process is starved, not deadlocked: the host
CPU is at 100% at 1.5 GHz, ThrottleStop is not running, and the job runs at BelowNormal priority (0 s of CPU over a 20 s
sample). So `ml_goal_shadow` has not retrained since 2026-12-01 04:47 UTC, and no floor has been written. Until a floor
exists the gate takes the old rule (`ml_fallback`). If that lasts 2 days, the readout reports ANOMALY, and also if the
model passes 3 days of age. Both would be real states, not defects.

### 2026-12-03 — live

- The floor was written by hand at 09:46 UTC with the same function the nightly step runs
  (`ml_goal_gate.nightly_floor`), because the nightly run was starved. Floor 0.00729, share 0.400, 2 140 rows
  (11-26..12-02), model trained 12-01 04:47 UTC. This is a deviation from "written nightly", disclosed here.
- Bot restarted detached at 10:33 UTC (pid 28512, `bot_stderr.log` backed up by the operator to
  `.runtime/bot_stderr.pre_goalgate_1203.log`).
- First `ml_goal_shadow` event after the restart (10:38 UTC): `gate_source = goal`, `goal_floor = 0.00729`,
  `gate_pass = True`. The gate decides live.

### 2026-12-03 — evening block, kept by the operator

- The host rebooted at 15:26 local; the starved nightly run died with it (it had reached the bandit samples at 13:53).
  The bot came back at 15:40 with the gate on and the hand-written floor.
- 14:40..21:41 UTC: the gate blocked 193 of 194 candidates that the old rule passed. Cause, checked on the
  11-26..12-02 events at the same floor: the GOAL score depends on the time of the UTC day (the label is an early row
  of a winner-day). Share at or above the floor by UTC hours: 00-06 68-69%, 06-12 20-48%, 12-21 3-9%, 21-24 31%; the
  old rule passes 22-62% in every band. So the gate moves entries to the early UTC hours; a full day stays near the
  old volume (0.97x in the causal check). Admission must be judged per full day or over 7 days, as the anomaly rule does.
- Not explained: after the reboot the old rule passed 194 of 194 (usually 22-62%). Small sample; to be read on full days.
- Operator decision: keep the gate on.
