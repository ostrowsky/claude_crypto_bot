# Futures positioning as an input of START (2026-12-30)

- **Status: REGISTERED before the first run.** Offline research in `trader/futures_start.py`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-30:** «Да, проверить».
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. **Only data before 2024 is read.**
- **Why:** START reads price and turnover only. Open interest, funding and the long / short ratios tell whether a rise is carried by new futures positions or by closed ones. They exist for most coins of the bench.
- **Disclosed:** the same six numbers failed as a filter of P6 signals on 2024-25 (`p6-new-data-1218-spec.md`, S2: -0.91 pp), did not help a 4h / 1d direction model on 2023-25 (`dir-positioning-dpos-1029-spec.md`) and gave nothing after the purchase
  (`exit-choice-1228-spec.md`). As an input for ranking all coins they were never tested. The prior chance is small. Prices of 2022-23 have been used many times.

## Data and the window
Public Binance archive: 5-minute open interest, top-trader position ratio, account ratio, taker ratio, and funding. It starts in 2021-12 for all coins but BTC, so the four judged years of the earlier tests are not available. Missing days (about 100 000 small files) are downloaded for every pair of the bench that had a perp, only for its own days
until 2023-12-31, into `trader/runtime/futures_start/`. Coins without a perp and all bars before 2021-12 stay unknown (NaN).

Judged: the five quarters 2022-10..2023-12. The maximum period before 2024: a model of a quarter learns on rows that end 120 days earlier, so the first one has six months with futures data. Little data: only a gain of about 0.4 pp a trade or more can be seen. A miss is "not shown" unless the interval excludes a useful gain.

## Two models, one difference
START as in `spot-demand-start-1228-spec.md`: trained on the 93 core coins, mean of five seeds, floor of 1.5 core coin-days a day over the last 90 days, all pairs at >= 1 M USDT a day, exit B, cost 0.30%, no limit; here retrained every quarter in both arms. **Now** = 26 features. **Futures** = the same and eight more, known at the close of the bar
(a row of the archive stamped T is used from T + 5 min): change of open interest over 1 and 3 days; mean funding of 3 days; 1-day change of the top-trader position ratio; account ratio minus its 7-day mean; mean taker ratio of 1 day; market means of the 1-day open interest change and of funding. Nothing is tuned.

## Judgement
Money = net minus the mean of all eligible coins at the same bar, same exit. Gain = money a trade, Futures minus Now, draws of whole months. **Passes when all hold:** P(gain > 0) >= 80%; positive in at least 3 of 5 quarters; above at least 4 of 5 fair histories (1001-1005: prices without predictability, real futures data);
above at least 4 of 5 shifted histories (real prices, each coin's known futures data moved in time by at least 180 days, what is unknown stays unknown); money of Futures > 0 with P >= 80%; net > 0.
Beside it: rank correlation of scores and money inside a bar, early share, false signals removed next to all removed, result without the best 1%, features used. A pass = a proposal of one look at 2024-26 (the operator's decision). A failure closes these features for START on these quarters.

## Tests before the code (`trader/test_futures_start.py`)
Features read nothing after the close of the bar and use the 5-minute delay; shifting keeps the values and the unknown places and moves known ones by at least 180 days; quarters do not overlap and their training ends 120 days before; no day after 2023 can be fetched; every condition is needed.
