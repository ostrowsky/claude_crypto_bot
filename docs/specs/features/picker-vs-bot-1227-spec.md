# The trend picker against the present bot on the same days (2026-12-27)

- **Status:** registered before the calculation. Offline, `trader/picker_vs_bot.py`. **Operator, 2026-12-27:** «Да, сравнить. нужно заместить текущую [конфигурацию] лучшей, даже если она не идеальная».
- **Truth harness:** TH-01, TH-03, TH-04, TH-06, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Disclosed:** both sides are already known on 2026 one by one: the picker +0.99% a trade, -0.17 pp against ordinary coins (its look, NOT_PASSED); the bot -0.4% and 6.7% of the multi-day rises. This comparison answers "which of the two is better", not "does the picker have an edge". It cannot revive the claim of an edge.

## 1. Sides, 2026-03-01..2026-12-18, the bot's 93 coins, costs 0.30%
- **bot:** the real signals with the bot's own exits.
- **picker:** `trend-picker-2026-1226-spec.md` unchanged: model trained before 2025-09, at most 2 signals a day above the floor of the last 90 days, exit B.
- Beside them, no decision: the bot without `impulse` 15m; two random coins at the bars of the picker with exit B (the market of those moments).

## 2. Measures
1. mean net trade; 2. share of early purchases of a multi-day rise (first third); 3. share of the log growth of all multi-day rises earned while in position, one position a coin.
Also: 3 divided by the coin-days in position (growth caught for a day in the market), median, share won, a book of 20 places, deepest fall, day leaders bought.

## 3. Decision
- **REPLACE** if the picker is better on 1 and 2, each in at least 80% of draws of months, and on growth caught for a day in the market. Total growth caught (3) is printed and stated: with 0-2 signals a day it can be lower.
- Otherwise the bot's signals stay the main ones and only the parts that are better are changed.

## 4. Tests (`trader/test_picker_vs_bot.py`)
Overlapping holds of a coin are counted once; growth for a day in the market equals the hand value; the decision needs every condition.


## 5. Log
### 2026-12-27, code d739779, `PICKER_VS_BOT.json`: KEEP by section 3
| | bot | picker | bot without impulse 15m | two random coins at the picker's bars |
|---|---|---|---|---|
| signals (a day) | 7 072 (24.1) | 103 (0.35) | 6 542 (22.3) | |
| net a trade, % | -0.44 | **+1.42** | -0.42 | +1.45 |
| early purchase, % | 9.8 | **26.5** | 10.2 | 14.4 |
| growth caught, % | 5.84 | 2.86 | 5.95 | |
| growth for 100 coin-days in position | 0.57 | 0.38 | 0.62 | |
| day leaders bought, % | 10.6 | 1.0 | 10.9 | |
| book of 20: result, deepest fall | x0.217, -78.6% | **x1.07, -4.6%** | x0.263, -74% | all coins x0.72 |

Net is better in 91% of draws (+0.13..+3.25 pp), early share in 99.97% (+10.5..+21.8 pp). The third condition failed (0.67 of the bot's growth for a day in the market), so the rule says KEEP.
The picker's net equals random coins at the same moments: no proven selection; the gain over the bot comes from the moments and the patient exit.
**Operator, the same day:** replace the configuration by a better one even if it is not ideal. Done in `trend-signals-1227-spec.md`: the picker is added as trial signals, impulse 15m is off, the ordinary signals stay and are named observation.
