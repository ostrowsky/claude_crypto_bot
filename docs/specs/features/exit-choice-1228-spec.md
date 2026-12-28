# Short, usual or long exit, chosen after the purchase (2026-12-28)

- **Status:** NOT_PASSED on 2021-23; 2024-26 not opened. Offline research in `trader/exit_choice.py`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-28:** «Да, проверить». GPT's sixth and seventh reports point the same way: a wide trail helps good trades and hurts mistaken ones.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. **Only 2020-23 is read; 2024-26 stays closed.**
- **Disclosed:** a hold-or-sell model on ordinary entries failed on the same years (`hold-model-1226-spec.md`), and no fixed exit beat exit B on START's signals (`task-ensemble-1228-spec.md`). New: START's own signals, a choice of three ways, what happened after the purchase, aggressive spot buying.

## Rule
Trades: START signals of the live rule, all liquid coins, as in `task_ensemble.py`. 4, 8, 12 and 24 hours after the purchase, while exit B still holds the coin, two models forecast in pp of (net minus the market of the same holding time):
SELL now minus B, and LONG (bare 8-ATR trail, up to 90 days) minus B. The larger forecast above zero is followed: SELL ends the trade at the next open, LONG is final; otherwise B goes on to the next check. Threshold zero, nothing is tuned.
- **Models:** CatBoost with the usual settings (300, depth 4, 0.05, seed 42), one pair a year for 2021, 2022, 2023, targets clipped to [-30, 30]; trained on START signals above the loose floor (6 a day) of earlier out-of-sample years, bought at least 120 days before the year.
- **Features at the close of the check:** the 26 of the picker; hours since the purchase, profit, fall from the peak and lowest point since the purchase in daily volatilities, START score of the purchase, number of loose signals in its last 24 h;
  **spot demand** (`p6_features.taker`): share of aggressive buying over 12 h, 1 and 3 days, against 14 days, the same on a falling day, number of trades.
- **Second arm, description only:** the same with six futures features (open interest 1 and 3 days, funding, top positions, accounts, taker ratio). They start in 2021-12, so it is trained on 2022 and seen on 2023 next to the main arm trained on the same rows.

## Step 1. The limit, before any model
Gain over B with knowledge of the future: the better of B and LONG; the best of all choices. Then forecasts of a stated quality at the 8 h check: correlation 0.05, 0.10, 0.20 with the true differences. **Stop when correlation 0.10 gives less than 0.30 pp.**

## Step 2. Judgement, 2021-23
Gain = paired difference in money to exit B. Passes when all hold: P(gain > 0) >= 80% over draws of months; positive in at least 2 of 3 years; above at least 4 of 5 fair histories (worlds 1001-1005, prices without predictability, real demand data, trained and judged there); mean net > 0;
growth of the 20-slot book over the same exposure in the market, summed over the years, not below that of B. Beside it: correlation of each forecast with the truth, share of SELL and LONG, median, result without the best 1%, deepest fall. A pass = a proposal of one look at 2024-26 (the operator's decision).

## Tests before the code (`trader/test_exit_choice.py`)
The check uses closed bars only; a closed trade is not checked; the choice in order of time; sale never before the check; perfect knowledge is not below any choice; a forecast of zero quality gains nothing; training ends 120 days before the year; every condition is needed.

## Log

### 2026-12-28 - step 1, the limit (`EXIT_CHOICE_LIMIT.json`): go on
3 351 trades of 2021-23, B +1.20 pp over the market. Perfect choice +10.0 pp a trade (B or LONG only: +5.2); at the 8 h check a forecast of correlation 0.05 / 0.10 / 0.20 would give +0.55 / +0.92 / +1.68 (normal errors assumed). 92% of the checks have spot demand.

### 2026-12-28 - step 2, the models (code af3e255, `EXIT_CHOICE.json`): NOT_PASSED
- **Gain over B -0.40 pp a trade [-0.89, +0.17] (80%), P 0.18; 2021 -1.01, 2022 -0.84, 2023 +1.12; above 0 of 5 fair histories** (-0.07..+0.27).
- It sells 57% of the trades within a day (-0.75 pp each) and makes 29% long (+0.11 each). Correlation with the truth: SELL +0.045, LONG -0.001. A weak correlation does not pay here: early sales cut the rare large winners, so the normal-error table above is too kind.
- The models lean on volatility, the 30-day state of the coin and of BTC. Neither profit, fall from the peak nor spot demand after the purchase is among the six strongest features of any year: the first 24 hours do not tell a trend from a false start.
- Net +2.61% against +1.59%, median -0.4% against -5.0%: longer holding took more of the market's own rise. As a 20-slot book over the market +0.28 against +0.71 of B.
- Futures features, 2023 only, trained on 2022: +0.27 pp with them, +0.63 without: no help. Description.
- Do not re-test this choice, its checks or features on 2020-23. Exit B stays.
