# The live check of START against random coins (2026-12-30)

- **Status: code; measurement only.** No signal, message, position or model changes. No signal of the trend rule was bought or sold since 2026-12-27 (0 events), so the criteria are completed before any outcome.
- **Operator, 2026-12-30:** «Да, добавить» to "add a comparison with 100 random coins to the live check of START".
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-10, TH-12, TH-13. Loop: improves the reading of the readouts TREND-SIGNALS and TREND-SIGNALS-ALL.
- **Why:** with exit B random coins alone earn about +0.4..+0.5 pp over an equal purchase of all coins (2020-23), so "better than all coins" can be luck of the exit. In 2022-23 START was above 100 of 100 random draws. The old check also counts finished trades only: losers end first, a rise still held is missing.

## Rule (`files/random_twins.py`)
- Every purchase of a trend signal since the start of the window, also those still held. Result = exit B on the closed 4h candles from the open of the purchase bar, cost 0.30%, minus an equal purchase of the core coins over the same hours; what is still held is valued at the last close. The signal's own coin is computed by the same function, so the price of the real message plays no part.
- 100 draws. In each, every signal is replaced by a random coin of the same bar and the same group: core coins for a core signal; for an outside signal coins outside the core with at least 1 M USDT a day over 20 days. Eligible = known deviation and swing at the bar before, as in the rule itself. No coin twice in one bar and draw.
- Reported in the readout as `random`: number of purchases, how many are held, START's mean, the mean of the draws, share of draws below START. Fixed seed.
- **Beside it `sees`:** the smallest true advantage the check would show with 80% chance at the 80% level (1.68 standard errors of the gap over all coins).

## Criteria of the two readouts
KEEP now also needs START above at least 80 of the 100 draws; without this comparison there is no KEEP. ROLLBACK is unchanged. **An undecided result on 2027-06-27 is likely and no failure:** at the +0.46 pp of 2024-26 half a year shows the advantage in 46% of cases, a year in 58%, 30 months in 79%. Until now an undecided readout closed itself. Both now have a second and last look two years later (`looks` in the registry: 2027-06 and 2029-06), at the same criteria. Two looks at 80% raise the chance of a false KEEP from one in five to about one in three; a KEEP only ends the check and changes nothing in the bot.

No behaviour change, so no shadow period and no maximum-period backtest is needed; the control itself was used on 2020-23 in `start-partner-1230-spec.md`. **Rollback:** remove the call in `readout_trend_signals`.

## Tests before the code (`files/test_random_twins.py`)
A coin that rises beats the draws and a coin that falls loses to them; a random pick lies inside them; core and outside signals draw from their own group; thin and young coins are never drawn; a held trade is counted at the last close; later candles do not enter eligibility; the same seed gives the same answer; the readout gives no KEEP below 80 of 100 or without the comparison, and still suggests a rollback; an undecided first look moves the date and does not close the check, the last one closes it.

## State after the code
All tests pass; the test for a rising coin first expected it to be still held, but exit B had sold it after 10 bars: the test was corrected, the rule was not. Run on the live candles with random purchases of the last 90 days (6 sets of 60): above 13..69% of the draws, 6-9 s a run. The pool of a bar holds 93 core and about 81 outside coins. The pipeline starts `readouts.py` as its own process, so no bot restart is needed.
