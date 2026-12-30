# The live check of START against random coins (2026-12-30)

- **Status: code; measurement only.** No signal, message, position or model changes. No signal of the trend rule was bought or sold since 2026-12-27 (0 events), so the criteria are completed before any outcome.
- **Operator, 2026-12-30:** «Да, добавить» to "add a comparison with 100 random coins to the live check of START".
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-10, TH-12, TH-13. Loop: improves the reading of the readouts TREND-SIGNALS and TREND-SIGNALS-ALL.
- **Why:** with exit B random coins alone earn about +0.4..+0.5 pp over an equal purchase of all coins (2020-23), so "better than all coins" can be luck of the exit. In 2022-23 START was above 100 of 100 random draws. The old check also counts finished trades only: losers end first, a rise still held is missing.

## Rule (`files/random_twins.py`)
- Every purchase of a trend signal since the start of the window, also those still held. Result = exit B on the closed 4h candles from the open of the purchase bar, cost 0.30%, minus an equal purchase of the core coins over the same hours; what is still held is valued at the last close. The signal's own coin is computed by the same function, so the price of the real message plays no part.
- 100 draws. In each, every signal is replaced by a random coin of the same bar and the same group: core coins for a core signal; for an outside signal coins outside the core with at least 1 M USDT a day over 20 days. Eligible = known deviation and swing at the bar before, as in the rule itself. No coin twice in one bar and draw.
- Reported in the readout as `random`: number of purchases, how many are held, START's mean, the mean of the draws, share of draws below START. Fixed seed.

## Criteria of the two readouts (rewritten the same day after an independent review, still 0 purchases)
**Main measure `edge`:** result of a purchase minus the mean of all eligible coins of the same bar and group with exit B, every purchase included; `p` = share of 4 000 draws of whole weeks in which its mean is above zero.
- **KEEP:** p >= 80% (the agreed trial level, `acceptance-levels-1225-spec.md`) and mean net of the finished trades > 0. **ROLLBACK_SUGGESTED:** upper bound of the 80% interval of `edge` below zero, or mean net below -1.5%. Otherwise inconclusive.
- Description only: the gap over an equal purchase of the core coins (`gap`, `gap80`) and the share of the 100 draws below START (`above`).
- `sees` = 1.68 standard errors of `edge` (0.84 for the 80% level + 0.84 for an 80% chance). `not_counted` = purchases without a result (bar not closed, long gap in the candles).
- If the comparison cannot be computed, the readout is an ERROR, is tried again the next day and uses up no look.
- **Looks:** 2027-06 and 2029-06, the second at least 365 days after the first. An undecided first look is kept with its numbers in the result file and named in the report; the check goes on.

**Chance to decide, rough.** Standard error of random purchases over the last 900 days, raised by 1.28 because START's signals come in waves (its interval of 2024-26 is that much wider):

| readout | advantage in 2024-26 | after 6 months | after 30 months |
|---|---|---|---|
| core coins | +0.80 pp | 52% | 88% |
| other coins | +0.26 pp | 30% | 43% |

So an undecided answer in June 2027 is likely, above all for the other coins, and no failure. A rule without any skill passes one look in 20% of cases, two looks in about 32%, and at least one of the two readouts more often. KEEP only ends the check and changes nothing in the bot.

**What the review found and own calculation confirmed.** (1) A file error on the day of a look used up the look. (2) The other coins lag the core basket (random ones by 0.2-0.3 pp), so their readout could hardly pass however good the choice. (3) The lower bound of a two-sided 80% interval is a 90% test: stricter than the agreed level, and `sees` and the 46 / 58 / 79% written here before did not belong to it (true: 30 / 41 / 65%). (4) An undecided look left no numbers. (5) Two looks could fall a week apart.
Two of the changes make a KEEP easier (level 80% instead of 90%, no comparison with the core basket). They follow the agreed level and the question asked and were made before the first purchase.

No behaviour change, so no shadow period and no maximum-period backtest is needed; the control itself was used on 2020-23 in `start-partner-1230-spec.md`. **Rollback:** remove the call in `readout_trend_signals`.

## Tests before the code (`files/test_random_twins.py`)
A coin that rises beats the draws and a coin that falls loses to them; a random pick lies inside them; core and outside signals draw from their own group; thin and young coins are never drawn; a held trade is counted at the last close; later candles do not enter eligibility; the same seed gives the same answer; the readout decides by `edge` and not by the core basket; a comparison that fails is an ERROR and uses up no look; an undecided first look keeps its numbers, is named in the report and does not close the check, the last one closes it; the second look is at least a year after the first; `edge` equals a calculation by hand; `sees` has the promised 80%; lost purchases are counted; the replay sells at the same bar as the live `sale`; the morning report shows the date of the next look.

## State after the code
All tests pass; the test for a rising coin first expected it to be still held, but exit B had sold it after 10 bars: the test was corrected, the rule was not. Run on the live candles with random purchases of the last 90 days (6 sets of 60): above 13..69% of the draws, 6-9 s a run. The pool of a bar holds 93 core and about 81 outside coins. The pipeline starts `readouts.py` as its own process, so no bot restart is needed.

**After the review:** 17 tests (8 failed before the code, as intended). Random purchases on the live candles: 200 core in 180 days 6 s, 1 530 other coins in 900 days 47 s; `sees` there 0.76 and 0.51 pp. One of three random sets reached p = 0.99: chance alone does that, which is what a 20% level means.
