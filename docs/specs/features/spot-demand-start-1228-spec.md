# Aggressive spot buying as an input of START (2026-12-28)

- **Status: NOT_PASSED (2026-12-28)**, one condition of five fails: P(gain > 0) = 75% against 80%. Registered before the first run. Offline research in `trader/spot_demand.py`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-28:** «Да, проверить».
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. **Only data before 2024 is read.**
- **Why:** price and turnover filters do not tell false starts, exits after the purchase do not either. Who starts the deals (buyers or sellers) is the one free number about demand known for every bar of every coin.
- **Disclosed:** the same share failed as a filter of P6 signals on 2024-25 (`p6-new-data-1218-spec.md`, S3) and gave nothing after the purchase (`exit-choice-1228-spec.md`). As an input for ranking all coins it was never tested. 2020-23 have been used many times.

## Data
Binance monthly spot 4h candles (public archive): turnover, turnover of aggressive buys, number of trades, 2017-11..2023-12, for every pair of the bench. Already there: 92-99% of the rows of 2020-23; missing months are downloaded into `trader/runtime/spot_demand/`.

## Two models, one difference
START of `task_ensemble.py`: trained on the 93 core coins, one a year (2020-23), 120 days of gap, floor of 1.5 core coin-days a day, all pairs at >= 1 M USDT a day, exit B, cost 0.30%, no limit. **Now** = 26 features. **Demand** = the same and eight more, closed bars only: share of aggressive buying
over 12 h, 1 day, 3 days minus 0.5; 1 day against 14 days; the same on a falling day; trades of a day against 14 days; market means of the 1-day share and of the 1-day deviation. Both are the mean of five seeds (42, 1, 2, 3, 4), so that chance of one fit does not decide; settings are not tuned.

## Judgement
Money = net minus the mean of all eligible coins at the same bar, same exit. Gain = money a trade, Demand minus Now, draws of whole months. **Passes when all hold:** P(gain > 0) >= 80%; positive in at least 3 of 4 years; above at least 4 of 5 fair histories (1001-1005: prices without predictability, real demand);
above at least 4 of 5 **shifted demands** (real prices, every coin's demand moved in time by at least 180 days: the same extra features without their meaning); money of Demand > 0 with P >= 80%; net > 0.
Beside it: rank correlation of the scores with money inside a bar (much more data than trades), early share, false signals, result without the best 1%, core and other pairs, strongest features. A pass = a proposal of one look at 2024-26 (the operator's decision). A failure closes these features for START on 2020-23.

## Tests before the code (`trader/test_spot_demand.py`)
Features read closed bars only; shifting keeps the values of a coin and moves them by at least 180 days; market means use the coins of the same bar; every condition is needed.

## Log

**2026-12-28, single run (code a065413, clean; demand known for 99.9% of the rows).** Result in `docs/audit/results/SPOT_DEMAND.json`.

| | Now, 26 features | Demand, 34 features |
|---|---|---|
| signals | 3 650 | 3 714 |
| money over ordinary coins of the bar, pp a trade | +0.83 [+0.36, +1.24] | +0.96 [+0.55, +1.30] |
| net a trade | +1.55% | +1.23% |
| without the best 1% (money) | -0.08 | +0.02 |
| early purchases | 18.8% | 17.6% |
| rank correlation with money inside a bar | 0.0514 | 0.0524 |

- Gain +0.13 pp a trade [-0.10, +0.36] (80%), P 75.2%: **fails**. Years +0.43 / +0.16 / +0.29 / -0.37: 3 of 4, holds. Above 5 of 5 fair histories, but by 0.001 pp over the best of them (+0.126); above 5 of 5 shifted demands (best +0.109). Money and net of Demand hold.
- Ranking of all coins, with far more data: +0.001 of 0.051, P 74%. Above all shifted demands but one (+0.002) and below two of five fair histories: no sign of a useful input there either.
- It does not recognise false signals: there are 3.4% more of them with 1.8% more signals. The eight features take 7-11% of the importance, mostly the two market means, not the state of the coin.
- The threshold is not relaxed. Not refuted: a gain up to about +0.36 pp a trade is possible, but not shown. No look at 2024-26 is proposed; the live START is unchanged.
