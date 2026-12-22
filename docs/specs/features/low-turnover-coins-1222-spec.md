# Multi-day trades in low-turnover coins (2026-12-22)

Step 2 of `docs/reports/2026-12-21-independent-review-p6-plan.md`, started by the operator on 2026-12-22. Code `trader/low_turnover.py`. Research only:
no order, no key, no change of the signal bot or its watchlist.

## 1. Question
Do long multi-day trades in the 40% of Binance spot pairs with the lowest turnover earn more than in the rest, after real costs? This is a rule for
WHERE to look for trends, not a signal of a start. Possible mechanism: a premium for illiquidity and low attention.

## 2. Rules (frozen before the look)
- **Entries:** every 11th 4h bar of every pair, no entry rule. **Exit:** B, unchanged. Fill at the next open.
- **Group:** turnover = USDT a day over the 30 days BEFORE the entry; "low" = less than 40% of the pairs live at that same bar are below it. (The
  review of 12-21 ranked inside the whole month, which used later bars of that month; corrected here.)
- **Cost a side:** fee 0.10% + 1.4 x exp(8.567) x turnover^-0.457 bp, at most 200 bp, by the coin's own turnover at the fill. Fitted on the live order
  book, 18 days 2026-10-11..12-18, 299 pairs, 1 000 USDT order; 1.4 lifts the log fit to about the mean cost of each group. About 0.27% a side at 0.7 M
  USDT a day. Applied to past years as if books were as deep as now: unverified.
- **Delisting:** a position open at the last bar of a pair that stopped trading loses half of its value. A gap in the data does not count.
- **Measure:** net minus the basket of all pairs bought at the same bar and held as long; 95% by months.

## 3. Look at 2024-25: one, primary low minus rest
**PASSED** needs all four: (1) lower bound of low minus rest > 0; (2) low minus rest > 0 in 2024 and in 2025; (3) low minus the basket > 0;
(4) low minus the basket > 0 without its best 1% of trades. Otherwise NOT_PASSED. Everything else is reference.
After PASSED: a portfolio test (step 3 of the plan) and a forward shadow, not a live rule. 2026 stays closed.

## 4. Before 2024 (exploration, `LOW_TURNOVER_BEFORE.json`)
The effect was found on these data, so this is not a confirmation. 134 991 trades, 407 pairs.

| | low 40% | rest |
|---|---|---|
| minus the basket, pp | +1.19 [+0.50, +1.87] | -0.65 [-0.93, -0.38] |
| net, % | +1.99 [+0.10, +4.06] | -0.03 |
| median minus the basket | -1.61 | -2.58 |
| without the best 1% | +0.21 | -1.36 |
| round trip cost, pp | 0.49 | 0.31 |
| full cycles, % | 2.57 | 1.57 |

Low minus rest **+1.84 [+1.04, +2.62]**; by year -0.60 (2018), -1.26 (2019), +0.85, +2.81, +2.60, +0.81 (2023).
Power on 24 months: ~1.5 pp detectable at 80%; for the full effect 93%, for a halved one about 40%. So NOT_PASSED with a positive mean would be "not shown".

## 5. Result
**NOT_PASSED** (2026-12-22, `LOW_TURNOVER_LOOK.json`). 147 178 trades, 697 pairs. Conditions 1-3 hold, condition 4 fails.

| 2024-25 | low 40% | rest |
|---|---|---|
| minus the basket, pp | +0.15 [-0.16, +0.48] | -0.70 [-0.93, -0.48] |
| net, % | -0.87 [-2.97, +1.58] | -1.55 [-3.81, +1.00] |
| without the best 1%, minus the basket | **-0.53** | -1.41 |
| median minus the basket | -1.35 | -2.35 |
| full cycles, % | 1.61 | 1.29 |
| a rise of 30% ahead, % | 5.7 | 6.3 |

Low minus rest **+0.85 [+0.44, +1.29]**, +0.93 (2024) and +0.77 (2025): the difference repeated on data that did not suggest it, at less than half of its
earlier size. But it comes from the liquid coins being worse than the basket, not from the quiet ones being good: these neither beat the basket nor earn.
Quiet coins do not have more large rises ahead. Reading: a preference between coins, not a source of money for a long-only book and not a trend detector.
Do not re-test turnover thresholds on 2024-25. Step 3 of the plan (portfolio) is not started: it was meant for a rule that passed.

An unfinished test was committed with the rules (f3de196, one failing fixture) and fixed before the look (8d8d03e); the study code did not change.
