# P6 against a random bar in the same position (2026-12-21)

Step 1 of `docs/reports/2026-12-21-independent-review-p6-plan.md`, started by the operator on 2026-12-21. Code `trader/p6_null.py`. No order, no
key, no change of the signal bot.

## 1. Question
P6's early share is explained by buying near a recent low. Does the rule still earn anything beyond a random bar in the same position?

## 2. Controls
- **Same position:** control bars are every 11th bar of every coin, except the signal bar and the 6 bars after it. (The first check of 12-21
  also excluded the 6 bars BEFORE a signal, which uses the future; corrected here.) Each signal is compared with the mean of its 20 nearest
  control bars of the same month and other coins; distance over turnover rank in the month, distance from the causal swing low in sd,
  log age of the low, log sd. Same exit (B), same costs. Balance must be within 0.1 sd of the signals on each axis.
- **Shuffled bars:** 4h bars of each coin permuted inside 60-day blocks, 5 times (~50 000 signals, enough; the plan said 20). Reference only.

## 3. Look at 2024-25 (no new rule, signals already published)
Primary: money minus the held basket, signal minus control, 95% by months.
**KEEP** as a base of selection if the lower bound > 0. Otherwise **DROP_AS_BASE**: no further filter, exit or data source is tested on P6 signals; P6
stays only as the recorded journal. "Drop" means not shown, not refuted. Early share, full cycles, net and the rebalanced basket: reference.

Validation before 2024 (`P6_NULL_BEFORE.json`, run while the code was built): 8 610 signals, all matched, balance within 0.094 sd; money +0.24 pp
[-0.14, +0.63], early +1.26 [-0.82, +3.14], shuffled 16.0% against real 15.5%. The half-width 0.38 means that ~0.55 pp is detectable at 80% power.

## 4. Journal
Amended before any outcome was seen (0 resolved signals). The look now also compares recorded signals with the same-position control, early
share in pp, weeks in blocks of 4. CONFIRMED needs both lower bounds > 0; NOT_CONFIRMED if the month control's upper bound < 7.2 pp or this
one's < 3.6 pp; otherwise INCONCLUSIVE. Sample size and date are unchanged. Reason: the old criterion passes on shuffled bars.

## 5. Result
**DROP_AS_BASE** (2026-12-21, `P6_NULL_LOOK.json`). 10 090 signals, all matched, balance within 0.085 sd.

| 2024-25, exit B | P6 | same position | difference, 95% |
|---|---|---|---|
| minus held basket, % | +0.11 | -0.01 | **+0.12 [-0.31, +0.59]** |
| minus rebalanced basket, % | -0.24 | -0.35 | +0.11 [-0.31, +0.59] |
| net per trade, % | -0.71 | -0.46 | -0.25 [-1.12, +0.60] |
| early entries, % | 15.2 | 12.9 | +2.3 pp [-0.4, +5.0] |
| full cycles, % | 3.02 | 2.44 | +0.58 pp [+0.01, +1.20] |

By year +0.19 (2024), +0.06 (2025). Shuffled bars: 15.6% early. An advantage above ~0.6 pp a trade is excluded; a small one is not. The full-cycle row
is a reference, on the edge, one of five rows; it does not change the verdict. No further filter, exit or data source on P6 signals.
Next by the plan: low-turnover coins.

Recheck: the first `--recheck` printed DIFFERENT because it compared the saved file's `spec` name as a result field; fixed with a test
(`differences`), the study code is unchanged.
