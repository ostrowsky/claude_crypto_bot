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
