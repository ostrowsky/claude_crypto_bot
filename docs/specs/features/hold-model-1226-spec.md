# Ensemble step 1: a model that decides every 4 hours whether to keep holding (2026-12-26)

- **Status:** pre-registered. Offline research in `trader/hold_model.py`; nothing in the bot changes.
- **Operator, 2026-12-26:** «предложи свой ансамбль моделей: первая ищет максимально ранний вход в тренд, вторая отсекает ложные входы, третья ищет выход»; then «Да, начать» with the exit model on data before 2024.
- **Why the exit first:** ordinary entries with the patient exit earned +1.95% on real bars of 2020-23 and +0.75..+1.02% on shuffled ones; no entry or filter did better than shuffled histories (`alert-cascade-1226-spec.md`).
- **Level:** trial, 80% (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Relatives, disclosed:** F2, a learned exit on the bot's 15m entries, at most one day, could only sell EARLIER than its rule: rejected. Fixed exits: 13 + 12 variants, none proven; a wider exit "always earned more: it collects the
  market rise" (`recovery-exits-1217-spec.md`), so money is judged minus the market. New here: multi-day trades, a learned decision, longer holding allowed.

## 1. Trades
All pairs of the 15m archive incl. delisted, 4h bars, 2017-11 .. 2023-12; **2024-26 not used**. Ordinary entries: every 33rd bar of a pair, first one fixed by a hash. Fill at the open, cost 0.30%.
Three exits on the SAME entries: **B** = `p6_depth.exit_b` (today's best); **WIDE** = first close 8 ATR below the highest close since the entry, at most 90 days; **MODEL** = WIDE plus the right to sell earlier.

## 2. Model
- **Decision:** at every 4h close, sell at the next open when the forecast of what is left is zero or less.
- **Target:** return from the next open to the sale by WIDE, cut to [-30%, +100%].
- **Features, closed bars only:** 18 own and 8 market ones of `trend_picker.py`; profit of the trade and the fall from its peak in daily volatilities; bars since the peak; age of the trade.
- CatBoost regressor with the bot's settings (300 trees, depth 4, step 0.05, seed 42), one model a year for 2019..2023, trained on trades entered 120 days or more before the year; at most 600 000 rows, chosen by a fixed seed.

## 3. Judgement, entries of 2019-2023
Money of a trade = net minus the equal-weight basket bought and sold at the same bars. Paired differences on the same entries, months resampled, 20 000 draws.
**Passes only if all hold:** (1) MODEL minus B: money above zero in 80% of the draws, and net too; (2) MODEL minus WIDE: money above zero in 80% of the draws, otherwise the model adds nothing to a wide stop; (3) MODEL minus B stays above zero
without its best year (the year-mean condition of the proposal: the market is already taken out, the difference is paired); (4) MODEL minus B in money is above at least 4 of 5 shuffled histories.
Failed -> exit B stays in the ensemble and step 2 (the entry) starts with it. Passed -> step 2 uses the model. 2024-25 is opened once, for the finished ensemble, by the operator's decision.
Reported beside it: days held, share sold within a day, full cycles (sold within a day of the peak), trades won, years.

## 4. Tests before the code (`trader/test_hold_model.py`)
WIDE equals a plain loop; rows and features do not change when later bars change; the target of a row is what remains after its own sale price; the policy sells at the first forecast at or below zero; training trades end before the year; the verdict needs all four.

## 5. Log
