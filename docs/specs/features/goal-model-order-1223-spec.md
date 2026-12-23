# Nightly run: train the goal model before the long steps (2026-12-23)

## 1. Defect
`daily_learning.run_full_cycle` trained the goal model last: top_gainer -> ml_signal -> candidate ranker -> rl_memory -> goal model. On a loaded machine the run of
2026-12-22 took 24.7 h (01:30 -> 02:11 the next day, local). ml_signal was done at 08:43, rl_memory only at 02:07, the goal model at 02:11. The floor of the
live ML goal gate is valid for 36 h (`ML_GOAL_GATE_FLOOR_MAX_AGE_H`), so from 21:39 UTC on 12-22 until 01:11 UTC on 12-23 the gate used the old rule.

## 2. Change
Order: top_gainer -> ml_signal -> **goal model** -> candidate ranker -> rl_memory. Same functions, arguments, results and report keys. The goal model reads
`critic_dataset.jsonl`, the label store and helper functions of `ml_signal_model.py`; it reads nothing the ranker or rl_memory writes.
No flag: no gate, threshold or training rule changes, only when the same training happens. Rollback: revert the commit.

## 3. Tests (written before the change)
`files/test_goal_model_order_1223.py`: the order above; a failed goal model does not stop the ranker, rl_memory or the report; results keep their keys;
`retrain_model=False` trains nothing.

## 4. Expected and limits
With the timings of 12-22 the goal model would have been ready about 08:45 local instead of 02:11 the next day. Not fixed: the run itself is slow, and while it
lasts more than 24 h the next night's run is skipped (IgnoreNew), as on 12-23. TH-05 (stale input noticed and removed), TH-07 (rollback), TH-12, TH-13 (times read from the log).
