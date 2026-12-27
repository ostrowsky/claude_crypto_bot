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
