# Which multi-day rises START missed, and what was known before them (2026-12-29)

- **Status: NO RULE FORMED (2026-12-29), 2022-23 not opened.** Rules written before any difference between successes and failures was computed. Offline research in `trader/`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-29:** «Да, разобрать» (third round of ideas, from the cases and not from general reasoning).
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** causes are looked for in **2020-21 only**; one rule at most is then checked on **2022-23**. 2024-26 stays closed. 2022-23 has been used by earlier tests, so a pass is a reason for a look at 2024-26, not a proof.

**Seen before this text was written** (`P6.rises`, bench coins): 2 858 rises started in 2020-21, 2 371 on an eligible coin; START had a signal in the first third of 11%, later in 2%, never in 86%. Half of the rises began in 10 of 105 weeks.

## 1. Why not simply compare rises with other days
A rise is known only from its end. Any price feature at its low looks telling, because the low was picked in hindsight. So the question is asked at a moment that exists for every coin without hindsight.

**Alarm** = the first close of a swing (running low of `p6_core.swing`) that stands above the low by a third of the smallest multi-day rise, `max(ln 1.08, 4 sd) / 3`, sd taken at the low. Purchase at the next open, exit B. At an alarm the coin has the same position above its low whether a rise follows or not, and if it follows the purchase is in its first third unless the open jumps.
**Success** = the swing becomes a multi-day rise (at least 24 bars and `max(ln 1.08, 4 sd)`). Swings not closed by the end of the window are left out. The base share of successes is printed next to every share.

## 2. The three parts
1. **Anatomy.** Missed large rises: gain of 50% or more, no START signal from the low to the first third. How many began with the market (at least 20% of eligible coins had an alarm in the same 24 hours), how far START's score was from its floor, on what kind of coin.
2. **Reading.** The 40 missed rises with the largest gain above the market, at most one per coin and three per week, against 40 failed alarms drawn at random from the same months. For all 80: every dated notice and headline that names the coin from 14 days before the alarm to the end of the first third, with its time. A cause counts only if it was published before the alarm.
3. **Table.** Each source below on all alarms of 2020-21, success and money (exit B minus all eligible coins bought at the same bar with the same exit).

| Source, known at the close of the alarm bar | Form |
|---|---|
| Binance notices naming the coin, last 14 days: new pair or product, network upgrade, earning product, contest or reward, warning or removal | yes / no, five lines |
| Headlines of three outlets, last 3 days | any / none; event word / none |
| Funding of the perp, last three payments | lowest and highest fifth of the eligible coins at the same bar |
| Perp against spot turnover, 3 closed days against the 30 before | highest fifth at the same bar |
| Net aggressive buying of the last 3 days | highest fifth at the same bar |
| Share of eligible coins with an alarm in the last 24 hours | lowest and highest fifth of the 365 days before |
| Coin among the first 10% to give an alarm in a wave (share above reaches 20% within the next 3 days; **descriptive only**, needs the future) | not a candidate |
| Age of the listing | under 90 days, over 2 years |
| BTC over 3 days | above / below zero |

Price and turnover features of the coin alone are not in the table: START already uses them and their mixes are closed.

## 3. When a rule may be formed
From the table: the flagged alarms must have an excess above the unflagged ones of the same calendar month, P(> 0) >= 80%, positive in both 2020 and 2021, at least 25 flagged signals a year, excess over all coins at the same bar > 0, and the largest z of the table must exceed the largest z of 80% of 200 tables in which the flags of coin lines are shuffled among the alarms of the same month and the series of market lines (share of alarms, BTC) are moved in a circle by at least 30 days (one luck pool for the whole table).
- If several pass, the one with the largest z becomes the rule. If none passes, **no rule is formed and 2022-23 is not opened for this question**.
- The reading of part 2 may explain a result but may not add a line to the table after the numbers are known. A cause found only by reading is written down as a proposal for new data.

## 4. The check on 2022-23
Question B of `idea-review-1229-spec.md` section 8, both years positive in place of three of four: excess over all coins of the same bars and over ordinary coins with the same exit, P >= 80%; net > 0; excess without the best 1% > 0; at least 25 signals a year, less than half within 3 days of a START signal of the coin; the flag's data moved in time as one block five times, the real dates above at least four; z above the best z of round 1 in at least 4 of 5 fair histories. Rounds 1 to 3 share one luck pool.

## 5. Limits stated in advance
- Notices are public lists of today: a removed notice is missing. Headlines come from three outlets, 124 coins.
- Funding and perp turnover exist only for coins with a perp; the rest are neither flagged nor compared in that line.
- Exit B already gives ordinary coins about +0.40 over a plain hold; both sides of every difference use it.

## 6. Details settled before the run
- Difference of a line: inside each calendar month, mean of flagged minus mean of unflagged alarms, alarms of one bar averaged first; months weighted by flagged bars; 80% interval and z from draws of whole months.
- A bar-wide fifth needs at least 10 coins with data at that bar. Headlines use closed UTC days only, notices their minute of release (known if released before the bar closed).
- A notice names a coin by its ticker in brackets or as the base of a pair. Its kind is the first that fits: warning or removal, network upgrade, contest or reward, earning product, new pair or product.
- BTC and market lines say WHEN and not which coin; their excess over the coins of the same bar is reported, and a rule from them must also hold for the net result.

Tests, `trader/test_missed_rises.py`: the alarm is the first crossing, one per swing, and reads no later bar; success, failure and open swings; kinds and tickers of notices, nothing released after the close; fifths of a bar; a planted difference is found, pure noise is not; the verdict needs every condition.

## 7. Result
Single run on code 36bb6f4, `docs/audit/results/MISSED_RISES.json`; the 80 cases in `trader/runtime/missed_rises/reading.txt`. Lines marked * come from an extra descriptive script after the run and decide nothing.

**Alarms.** 7 724 in 2020-21, 30.1% became a multi-day rise. Net +2.56% in a rising market, but **-2.06 pp against all coins of the same bar** (averaged by bars; -0.75 by alarms). Random coins at the same bars give +0.03 (sd 0.57)*, so this is not an error of the bench: coins just off their low do worse than the rest.
- A success earns +8.76 pp over the market, a failure loses 4.84: zero excess needs 35.6% of successes, there are 30.1%*. This is the size of the task for any filter at the earliest moment.

**Anatomy.** 2 344 rises, 270 caught early. Missed large ones (50% or more): 1 461; 58% began in a wave (at least 20% of the coins gave an alarm within 24 h), median gain 98%, of it 35% above the market. The large ones that START caught look the same (49% in a wave, own part 41%). START did see the missed ones: its best score there stands at the 87th percentile (median), under the floor.

**Table.** Best z 1.62; needed 2.44. No line fits.

| Line | Flagged | Gain, pp [80%] | P | 2020 / 2021 | Success, flagged / rest |
|---|---|---|---|---|---|
| Many alarms in the last 24 h | 5 577 | +1.54 [+0.21, +2.70] | 93% | +1.91 / +1.31 | 31 / 28% |
| Strong net buying, 3 days | 1 514 | +1.44 [-0.34, +3.19] | 83% | +0.29 / +1.82 | 28 / 31% |
| BTC falling, 3 days | 4 608 | +0.71 [-0.62, +2.28] | 77% | +1.55 / +0.36 | 25 / 38% |
| Perp turnover outgrows spot | 753 | +0.35 [-0.55, +1.34] | 69% | +0.75 / +0.23 | 32 / 32% |
| Funding low / high | 630 / 589 | +0.08 / -1.53 | 54 / 17% | | 31 / 32, 31 / 32% |
| Listed under 90 days / over 2 years | 426 / 1 544 | -0.18 / -0.33 | 50 / 39% | | 32 / 30, 30 / 30% |
| Notice: earning, new pair, upgrade, contest | 34, 208, 119, 77 | -0.19, -1.60, -2.49, -3.86 | 47, 20, 15, 6% | | 24, 30, 20, 30 / 30% |
| Any headline / event headline, 3 days | 464 / 174 | -2.82 / -3.22 | 0% | -1.50 / -3.63 | 34 / 32, 36 / 32% |

- The first two lines also fail by excess over all coins (-1.35 and -0.62 pp): they only choose the less bad alarms.
- First 10% of a wave against the later ones*: +0.72 pp [-1.04, +2.51], success 25 against 31%. Leaders of a wave are not better, and they are known only afterwards.
- Headlines before a purchase are again a bad sign, as in `outside-sources-1225-spec.md`; not a rule for buying.

**Reading of 40 rises and 40 failures (by the author of this text, not blind).** An event published before the alarm: about 5 of 40 rises (CHZ expansion, IOTX upgrade 6 minutes before, SOL, SHIB on Coinbase, SAND funding round) and about 8 of 40 failures (DOT twice, EOS staking, OMG on Coinbase, CHZ, SUSHI, SNX, ALGO pairs). No difference. But the news archive follows only 14 and 17 of these coins at all, and the largest rises (WRX, CHR, AXS, NU, WIN, DENT, STMX, BTT) have not one dated line. Many share a date: 17 March 2020, 23 February - 1 March 2021, 21-22 July 2021.

## 8. What follows
- No rule, no look at 2022-23 for this question, the bot does not change. Do not re-test these lines or their mixes at the alarm on 2020-21.
- Proposal, not started: our sources are blind to small coins. Own posts of the projects (blogs, releases) are public and dated. First only a count, without prices: for these 80 cases, how many rises and how many failures had an own event published in the 14 days before the alarm. If the shares do not differ, the line "a published cause" is closed.
