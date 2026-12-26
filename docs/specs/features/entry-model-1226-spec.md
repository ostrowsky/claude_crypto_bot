# Ensemble step 2: an entry model scored as real minus shuffled (2026-12-26)

- **Status:** pre-registered. Offline research in `trader/entry_model.py`; nothing in the bot changes. **Operator, 2026-12-26:** «Да, начать».
- **Why:** every earlier entry model learned what any price path gives by construction (geometry, volatility) and lost to shuffled histories. `wide-hold-1226-spec.md` showed that the real order of bars does hold something. So the forecast of a model trained on
  shuffled histories is subtracted: what is left is what only the real order gives. **Exit:** exit B, frozen.
- **Disclosed:** 2019-23 was used by many earlier tests, and `trend-picker-1225-spec.md` used a similar model with most of these features on 2020-25. New here: the subtraction, the same-day target, the features of the order of bars. A pass is a reason for one look at 2024-25
  (the operator's decision), not proof. The author has seen no result of this construction.
- **Level:** trial, 80% (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. One variant; nothing is searched.

## 1. Rule
All pairs of the 15m archive incl. delisted, 4h bars, **nothing after 2023**. One decision a day, at 00:00 UTC, bought at that open. Candidates: mean daily turnover of 30 days >= 1M USDT, 60 days of history.
- **Target:** net % of exit B (cost 0.30%), clipped to [-30, 100], minus the mean of the same day's candidates.
- **Features, known at the previous close:** the 18 own features of `trend_picker`; the order of bars: signed path efficiency over 5, 20 and 60 days, first autocorrelation and variance ratio (1 day / 4 h) over 30 days, share of turnover on rising bars over 7 and 30 days, turnover of 30 days
  against 90 days; age of the pair; ranks among the day's candidates of the 7-day and 30-day return, the turnover surge and volatility; the market: share of candidates above MA25, median 1- and 7-day return, BTC 1, 7 and 30 days.
- **Model:** CatBoost regression (300 trees, depth 4, rate 0.05), mean of 3 fits. REAL is trained on the history itself (3 seeds), NULL on three shuffled histories (one fit each). **Score = REAL - NULL.** Yearly walk-forward 2019..2023 on entries more than 120 days before the year.
- **Book:** the best two scores of the day above zero, coin not held, at most 20 positions, each 1/20 of the current capital.

## 2. Judgement
Edge of a trade = its net minus the mean net of the same day's candidates. Months resampled in circular blocks of 3, 20 000 draws.
**Passes only if all hold:** (1) mean edge above zero in 80% of the draws; (2) mean net trade above zero in 80%; (3) edge above at least 80% of 10 other shuffled histories, each put through the same procedure (own model minus the same NULL);
(4) edge above zero without the best year; (5) the book with the profit reinvested grows more than 80% of 200 books that buy random candidates on the same days in the same number.
Condition 5 exists because trades of different length must be compared as portfolios.
Passed -> one look at 2024-25, the operator's decision. Failed -> this construction is closed on 2019-23.
Reported beside it: REAL without the subtraction, money against the equal-weight basket over the same bars, early share and full cycles against the day's candidates, each year, result without the best 1%, deepest fall, the basket at the same mean exposure.

## 3. Tests before the code (`trader/test_entry_model.py`)
Features do not change when later bars change; the order features tell a trend from its shuffle; the target sums to zero inside a day; the training rows end 120 days before the year; at most 2 a day, 20 positions, one a coin, none at a score <= 0;
the random book buys on the same days in the same number; one position that doubles gives the right capital; the verdict needs every condition.

## 4. Log
