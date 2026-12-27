# Training the trend models on every coin of the archive (2026-12-27)

- **Status:** registered before the calculation. Offline, `trader/trend_wide.py`; the bot is not changed by this check. **Operator, 2026-12-27:** «Да, проверить».
- **Truth harness:** TH-01, TH-03, TH-04, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Question 1:** do START and MONEY choose better among the bot's 93 coins when they learn from all ~690 pairs of the archive, delisted ones included?
- **Question 2:** does the advantage of the present MONEY model hold on coins outside the list? The 93 coins are those alive today, so it could be a trace of survival.
- **Disclosed:** 2020-2026 was used for these two models before (`trend-signals-1227-spec.md`), so no window is clean. New is only the difference between two ways of training, and the outside coins, on which these models were never scored. One configuration, nothing is tuned.

## 1. Data
- Dense table of the 93 coins: `trend_picker/look2026.npz`, 2017-11..2026-12. Outside pairs: `experiment_p6_newdata.own_pairs()` minus the list, same features, exit B, costs 0.30%, up to the end of their archive (2026-11). Stock tokens (first bar in 2026 and a name ending in B) are left out.
- The market features of every row are those of the 93 coins: the live bot computes them so.

## 2. Models
CatBoost as live (300 trees, depth 4, rate .05), a new model every year 2020..2026, trained on rows older than 120 days before the year, every third bar.
- **narrow:** rows of the 93 coins (present way). **wide:** the same plus all outside rows. Target of MONEY: net clipped to +-30% minus the mean of all training coins of the same bar.
- Signals: score above the floor of 1.5 coin-days a day over the previous 90 days, no cap on number. narrow must reproduce `TREND_NO_LIMIT.txt` (START 2 237, MONEY 1 391 signals).

## 3. Decision, for each arm separately
Money = trade minus the mean of the 93 coins at the same bar. **WIDE** if all hold: wide minus narrow above zero in at least 80% of draws of months; wide itself above zero in 80%; better in at least 4 of 7 years; mean net not lower; early share not lower by more than 2 pp.
Then the same difference is computed on five fair histories (worlds 1001-1005) and the real one must exceed at least 4. Otherwise **NARROW** stays.
Two arms are judged, so one of them passing by chance is more likely than 20%; this is stated with the result.

## 4. Question 2
narrow models score outside coins with a 20-day turnover of at least 1 M USDT a day, the floor is that of the 93 coins. Money = trade minus the mean of those outside coins at the same bar. **HOLDS** if above zero in 80% of draws and in at least 4 of 7 years. Printed separately: delisted and still traded pairs.

## 5. Tests (`trader/test_trend_wide.py`)
The market columns added to a row equal those of the dense table; the target is the trade minus the mean of all coins of the bar; training rows are older than the purge and on every third bar; two equal sets of signals give a difference of zero; every condition of section 3 is needed.

## 6. Log
### 2026-12-27, code 23ea1b0, `TREND_WIDE.json`
493 outside coins with data, training rows for 2026: 1.17 M against 0.28 M. Money in pp a trade, 80% intervals.

| the 93 coins | START narrow | START wide | MONEY narrow | MONEY wide |
|---|---|---|---|---|
| signals | 2 191 | 2 462 | 1 391 | 1 254 |
| net, % | +1.30 | +0.56 | +4.30 | +4.28 |
| money | +0.65 [+0.31, +1.00] | +0.46 [+0.20, +0.72] | +1.26 [+0.74, +1.79] | +1.13 [+0.51, +1.76] |
| money 2024-26 | +0.81 | +0.38 | +1.18 | +0.22 |
| early, % | 21.5 | 20.3 | 8.5 | 9.2 |

- **Question 1: NARROW for both.** Wide minus narrow: START -0.19 [-0.53, +0.14], better in 2 of 7 years; MONEY -0.13 [-0.84, +0.60], 3 of 7. Fair histories were not needed.
- **Question 2, the narrow models on the outside coins:**

| | START | MONEY |
|---|---|---|
| signals | 4 286 | 3 777 |
| money | **+0.87 [+0.51, +1.24]** | **-0.34 [-1.08, +0.37]** |
| years above zero | 5 of 7 | 3 of 7 |
| money 2024-26 | +0.30 (p 0.83) | -2.05 (p 0.01) |
| delisted / still traded | +0.79 / +0.93 | -1.97 / +1.05 |
| verdict | **HOLDS** | **does not hold** |

MONEY gains only on pairs that are still traded and loses on those delisted later: its advantage on the 93 coins is, at least in large part, the trace of a list made of survivors. The earlier "best lead" is withdrawn. START has no such split.
- **Weak side of START:** without the best 1% of trades -0.03 outside and +0.13 on the list; median trade -5.0% / -3.9%, 35% won. 2020 is negative on both. The outside result was not repeated on fair histories.
- **Deviation:** START narrow gave 2 191 signals, not 2 237. Same rows; CatBoost gives another classifier with 6 threads than with 4 (single probabilities differ by up to 0.28). Money is the same within noise (+0.65 / +0.66). MONEY reproduced exactly (1 391).
- **Exploratory, after the result (`TREND_WIDE_FOLLOWUP.txt`):** against 10 coins of the same volatility START outside +0.75 [+0.43, +1.08], MONEY outside -0.51 [-1.08, +0.05]. Early share of START above all coins of the bar: +6.6 pp outside, +7.9 on the list; part of it is geometry.
- **Consequence:** do not train on all pairs; do not re-test it with these features. The bot must not hand the signals to MONEY by the result of the last year: that result is measured on the same surviving coins. START sends now; closing the switch is the operator's decision.
