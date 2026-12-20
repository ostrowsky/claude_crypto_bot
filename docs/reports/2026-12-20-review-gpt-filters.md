# Review: GPT's entry filters N H R Q V K on P6 / B / D (report of 2026-12-20)

Source: the text of the report only; `gpt_crypto_bot` was not read. Own replay: 24 282 P6 signals of our archive
(`trader/runtime/p6/signals_own.npz`), script `D:\Projects\claude_crypto_bot\trader\runtime\review_1220\filters.py`. A check of somebody
else's claim, not a new selection: the stop rule of `p6-new-data-1218-spec.md` stands, nothing is adopted. The filters were chosen by GPT on
2024-26, so 2024-26 is not a holdout here; 2018-23 is the only period not used in their choice.

## The report's own numbers
- 64 filter sets x 6 families = 384 cells, 22 pass the base rule, 0 pass the strict rule.
- D + QVK before 2024: 53 early of 238 = 22.3%, control 29.2% (from the totals 23.69 / 24.70% and 24.60 / 21.83%): worse than random.
- 2024-25: 31 early of 113, the control expects 29.4. From 2024: 92 against 81.6, naive z 1.3.
- Ten trades (best five of each period) bring 66% of the 2024-26 profit; the median trade is -2.89%.
- SE of the mean trade is ~1.24 pp. Proving +1.53% needs ~1 900 closed trades, 7 years at the 2026 pace.

## Replay on our P6 signals (mean trade after costs, %, months resampled)
| filter | 2018-23 | 2024-25 | 2026 | 2024-26 | early / month control 2024-26 |
|---|---|---|---|---|---|
| none | +1.36 | -0.49 | -1.19 | -0.71 [-2.39, +1.25], n 14 774 | 15.1 / 7.8 |
| Q | +1.65 | -0.73 | -1.39 | -0.94 | 16.0 / 7.7 |
| V | +1.70 | +0.92 | -0.54 | +0.21 [-1.59, +2.18], n 3 887 | 18.4 / 8.8 |
| K | +0.90 | -1.50 | +0.80 | -0.13 | 15.4 / 8.6 |
| HQV | +2.30 | +0.55 | -0.59 | +0.01 [-1.88, +2.15], n 2 830 | 19.4 / 8.6 |
| NVK | +1.83 | -0.03 | +1.03 | +0.77 [-1.60, +2.65], n 371 | 18.9 / 9.4 |
| QVK | +2.21 | -1.61 | +0.66 | +0.11 [-2.36, +2.16], n 265 | 17.6 / 9.0 |

- The unfiltered row matches the report (14 961 trades, 14.65%, -0.83%), so the two P6 streams are comparable.
- **0 of 32 combinations of N H Q V K pass the report's base rule.** Filter masks rolled in time (placebo, 400 runs) give at least one pass
  in 22% of runs: passing that rule is a weak fact.
- Q (few active trends) does not improve the trade after 2024. V (calm coins) raises the early share in every period; money is not shown.
- Not replayed: R (its priority is not defined in the text), B and D. So D + QVK is neither reproduced nor refuted by the replay itself.
