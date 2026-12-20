# P6: own-coin order book, exit B, two market measures (2026-12-20)

Goal (operator, 2026-12-16): enter a multi-day rise at its start, leave at its end. The operator asked on 2026-12-20 to carry out the task of
`docs/reports/2026-12-20-review-gpt-adaptive-exits.md` section 5. That request is the decision the P6 stop rule requires for a fourth source.
Written before any depth data around P6 signals was downloaded or looked at. No order, no key, no change of the signal bot.

## 1. Exit B (fixed, no search)
The frozen P6 exit with one change: once, at a close at least 2 bars after the entry bar, the last three closes rise and the close is at least
2 ATR (of the bar before the entry) above the entry price, the trail becomes 6 ATR for the rest of the trade. The floor never falls.

## 2. Two market measures
Trade after costs minus the market over the same bars, open to open:
- **rebalanced**: equal weight of all ordinary pairs, rebalanced every 4 h (one-bar returns clipped to -90% / +300%);
- **held**: equal weight of all pairs that trade at the entry, bought once; a pair that stops trading keeps its last price.
The market pays no costs. Both are always shown.

## 3. Measures table
P6 and the filters reproducible from the GPT report's text (H, Q, V, N, K; combinations HQV, NVK, QVK), exits base and B, periods before 2024,
2024-25 and 2026 (asked for in the task; these filters were already read on 2026). Descriptive, no selection. D, B, and R are NOT reproducible
here: their rules are not published in the reports, and the GPT project is not read.

## 4. Own-coin depth
Source: `data.binance.vision` USD-M `bookDepth`, hourly summaries by `bookdepth.py` (last snapshot before each hour), store
`runtime/p6_depth/`. Only the days the features need: the signal day, 1-4, 7, 14, 21 and 28 days before. Only hours closed at or before the fill.
`now` = mean of the 24 hours before the signal; `norm` = mean of the days 7, 14, 21, 28. A window with < 12 hours (norm < 48) is missing.

| feature | definition |
|---|---|
| bid_norm, ask_norm | ln(now / norm), depth within 1% |
| net_1d, net_3d | ln(bid now / bid 1 (3) days ago) - the same for ask, 1% |
| skew | mean (bid - ask) / (bid + ask) within 5%, now minus norm |
| recovery | ln(last hour / lowest hour of the last 96 h), bid + ask within 1% |

**Model:** one ridge on the label "early" (0/1). The label, not money, because the lever is the early share and it is measurable: an early trade
earns +17%, the others -3.7%. Signals without any feature are left out (not counted as bad).
- Train 2023-02..2023-12, lambda from {10, 100, 1000, 10000} chosen on 2024 by early share of the selected minus the rest; refit on 2023-2024.
- The cut is the top third of the training scores. Signals of the last 30 days before a split are not used in training.
- **One look: signals of 2025.** 2026 stays closed and needs the operator's separate decision.

**PASSED** needs all of:
1. early share of the selected >= 20%;
2. selected minus rest, early share: lower bound > 0 (95%, months);
3. selected minus expected of the same month and volatility tercile, early share: lower bound > 0 (depth must add to volatility);
4. exit B, mean of the selected minus market > 0 in both measures;
5. the selected are 15-60% of the signals.
**PARTIAL:** 2, 3 and 5 hold, 1 or 4 does not. Otherwise **NOT_PASSED**.

Windows: 2025 was read before by other P6 tests (other features); disclosed. Power: section 6.

## 5. Journal
The P6 journal also logs `exit_b` (time and reason, no return) for each signal. The look and its criteria are unchanged. B and D signals are not
journalled here: their rules are unknown. Rollback: `P6_JOURNAL_ENABLED = False`.

## 6. Power (before the download, random third, signals of 2023-2024 only)
`p6_depth.py power`: ~4 000 signals a year on all pairs (4 941 on perps in 2025). At 80% power a third-vs-rest difference of 3.7 pp of early
share and 1.0 pp minus the market is detectable. Criterion 1 needs about 9 pp (20% against a 2025 base of 13.7%), so criteria 1-3 are
answerable in one year; the money criterion 4 is a sign check, not a proof.

## 7. Results
_(empty until the look)_
