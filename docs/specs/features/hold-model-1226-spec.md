# Ensemble step 1: a model that decides every 4 hours whether to keep holding (2026-12-26)

- **Status:** done on 2019-23: NOT_PASSED, exit B stays; 2024-26 not opened. Offline research in `trader/hold_model.py`; nothing in the bot changes.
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

### 2026-12-26 — result on 65 551 entries of 2019-2023 (code 4699649, `HOLD_MODEL.json`): NOT_PASSED
| exit, same entries | net | money (minus the basket) | median | days held |
|---|---|---|---|---|
| B | +2.01% | +0.15 pp | -4.8% | 8.1 |
| MODEL | +1.58% | -0.05 pp | -0.4% | 4.9 |
| WIDE, 8 ATR | +14.25% | +2.73 pp | -6.5% | 25.2 |

MODEL minus B: money -0.20 pp [-0.38, -0.02], p 0.08; net p 0.27; minus WIDE -2.79 pp, p 0.01; without its best year -0.36; below all five shuffled histories (+0.68..+1.66). It sells 55% of the trades within a day and looks mostly at BTC's month
and the breadth: again a choice of days, not of the end of a trend. Closed: this target and these features on 2019-23.

**Post hoc, not a result: the bare WIDE stop.** WIDE minus B in money is +2.59 pp on real bars and -0.93..+0.10 on the five shuffled histories; by year real / shuffled: 2019 +0.62 / -0.99..+1.31, 2020 +10.88 / -1.47..+3.99, 2021 +8.11 / -1.31..+4.04,
2022 -1.32 / -1.91..-1.28, 2023 +0.23 / -1.35..+0.08. So rises last longer than chance allows, and patience collects it. But it was a benchmark here, not a hypothesis; net was -0.1% in 2019 and -5.6% in 2022; it wins 38% of the trades and almost never
sells near the peak; entries overlap and nothing limits the capital. It needs its own registered test with a limited book.
