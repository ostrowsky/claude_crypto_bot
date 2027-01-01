# Coins with new supply left out of START, one look at 2024-26 (2027-01-01)

- **Status: NOT_PASSED, both thresholds; the look is spent, published supply is closed as a filter of START.** Registered before the look. Research in `trader/supply_look.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2027-01-01:** «Да, открыть» to one look at 2024-26 for the filter by issue of new coins.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Disclosed:** the threshold of 2% passed on 2020-23 as registered (+0.11 pp); 0.05% was chosen after that outcome (+0.78 pp, but +0.02 in 2023). The signals of START on 2024-26 were seen before in total (`strict-floor-1228-spec.md`), never together with supply.

## Data
Supply: same source and numbers as `supply-0101-spec.md`, fetched 2027-01-01 for 2023-06-04..2026-12-26, 473 assets; Coin Metrics community, CC BY-NC 4.0. An asset belongs to a coin if its ticker fits and its price agrees with the Binance open within 15% on most common days; the other days are empty. Coverage, counted without outcomes: 82-83% of the traded coin-weeks; 42-46% of the known ones have issue >= 0.05%, 11-12% have >= 2%; 33% show no step in 16 weeks (no issue or a dead feed, TH-05).
Signals: START as in the live bot, scores and floor of `strict_floor.py` (core of 93 coins, other pairs at a turnover >= 1 M USDT a day, model of each year trained on earlier years, exit B, cost 0.30%). Core data to 2026-12-25, other pairs to 2026-10-25.

## Rule
Skip a START signal if the supply grew over the last 4 weeks by at least the threshold and no weekly step above 30% fell in the last 16 weeks. Unknown coins stay. **Main: 0.05%. Second: 2%.** No other value is tried.

## Judgement, once, each threshold on its own
Excess = net of a trade minus the mean of all eligible coins held over the same bars. **PASSED when all hold:** P(gain of the kept over all START trades > 0) >= 80%, draws of months; net of the kept > 0; gain > 0 in at least 2 of 3 years; gain > 0 with the three worst skipped trades put aside; above at least 80 of 100 swaps of supply between coins of similar age on the exchange.
Printed beside it: false signals and real starts removed, result without the best 1%, groups skipped, known and kept, unknown.
- **Main passes:** proposal to switch the filter on in the trial signals, after the licence is settled and a daily supply of our own exists. The operator decides.
- **Only the second passes:** the effect is real but too small to be worth a new daily source; no proposal.
- **Neither:** published supply is closed as a filter of START.

## Tests before the code (`trader/test_supply_look.py`)
Table begins on a Sunday, is used a whole day later and reaches the last bar; the asset with the same price is taken, occasional agreement is not enough; trades follow the stop and the opens, a held coin is not bought again; other coins are refused; two years of three, 80 of 100; the look cannot be taken twice; the registered numbers.

The first start stopped with an error before any outcome was printed: the table of outcomes carries six empty days after the last candle. They are now cut, with a test; no rule changed.

## Result (2027-01-01, `docs/audit/results/SUPPLY_LOOK.json`): NOT_PASSED
3 041 START trades: excess +0.20 pp, net +1.07%, median -4.7%, early 19.5%.

| Skip if 4-week issue is at least | Skipped | Gain, pp a trade, 80% | P | 2024 / 2025 / 2026 | Above of 100 swaps | Excess of the skipped |
|---|---|---|---|---|---|---|
| 0.05% (main) | 1 211 | **-0.28 [-0.50, -0.05]** | 6% | -0.37 / -0.10 / -0.39 | 7 | +0.67 |
| 2% (second) | 316 | -0.03 [-0.12, +0.07] | 34% | +0.09 / -0.19 / 0.00 | 39 | +0.48 |

- The strict form has the **opposite sign in all three years**: the coins it skips were the better ones. 2023 (+0.02) had been the warning. The gain of +0.78 on 2020-23 belonged to those years and to a threshold chosen after them; a gain above zero of useful size is ruled out here.
- No recognition of false signals: 39.5% of the false ones and 42.0% of the real starts are removed.
- Net recomputed from the candles differs from the older table in 5 trades of 3 041 (sold at the open after the purchase; mean difference 0.002 pp).
- Checked afterwards with the other measure used before (each ordinary coin with its own exit B): -0.32 [-0.52, -0.11] and -0.06 [-0.16, +0.03]. Same conclusion. START itself has +0.47 by that measure and +0.20 by this one: the size of its advantage depends on the benchmark, which must always be named.
- Do not re-test other thresholds, lags or the reversed rule on these years.
