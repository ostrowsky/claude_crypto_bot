# Leaders of the day are ranked among coins only; the morning report is caught up after a missed start (2027-01-02)

Operator, 2027-01-02: «Да, исправить», in answer to «Исправить обе ошибки: токены акций в списке лидеров и пропуск отчёта?».
Truth-harness rules: TH-01, TH-03, TH-04, TH-05, TH-07, TH-10, TH-12, TH-13.

## 1. What was wrong

The label store holds every pair to USDT that the exchange quotes. Since June 2026 Binance lists tokenized shares
(`AAPLBUSDT`, `TSLABUSDT`, ...). On 2027-01-01 145 of the 539 ranked pairs were not coins: 131 tokenized shares and funds,
14 stablecoins and fiat currencies. They took places in the top 20 and pushed coins out of it. Nobody can catch a leader that
way: the metric, the goal model, the validators and the readouts all asked for "the top 20 pairs", not "the top 20 coins".

Independent count from the daily candles of the 396 coins that Binance itself does not tag as a share or a stablecoin:

| days | leaders on our list, as reported | among coins only |
|---|---|---|
| 2026-12-18..12-31 | 29 | 36 |
| 2026-12-04..12-17 | 32 | 41 (40 when coins delisted since keep their places) |

Before June 2026 the two counts agree.

Second defect: the computer was off at 08:00 on 2027-01-02 and the task of the morning report was not started later. Its
setting `StartWhenAvailable` was off, so the day had no report and no pipeline run.

## 2. The list of pairs that are not coins

`files/not_coins.py`. A pair is not a coin when Binance tags it `bStocks` or `stablecoin`, or its base asset is a fiat
currency (the rule of `universe.py`, all-spot-coins-1228-spec.md).

- `files/not_coins.json` is the list on 2027-01-02, in the repository, plus stablecoins that left the exchange earlier.
- `.runtime/universe/not_coins.json` is refreshed once a day together with the list of coins. It only grows, because past days
  are ranked again every night; a pair that the exchange now calls a coin is taken out.
- A pair of the 93 core coins is never in it, whatever the tags say.
- A pair that left the exchange and has no record stays a coin (GLMR, MOVR): "absent from today's list" is not a reason (TH-05).
- A new share without tags yet counts as a coin until the tag appears; the next count corrects the past day.

## 3. Where it applies

The store itself is not changed: its records are immutable. `immutable_labels` leaves the pairs out before ranking
(`winners_by_day`, `tier_labels`, `label_for`), so every reader gets the same list: North Star, report, goal model, top-gainer
model, goal and exit validators, incident analyst, readouts, early ranking. The same list is removed from the intraday critic
(`top_gainer_critic`) and from the pairs collected for learning (`daily_learning`). `label_top20` of the old rolling-24h
snapshots is left as it was: it is the legacy series.

Flag `LABELS_COINS_ONLY_ENABLED = True`. Rollback: False, no restart (the readers are new processes); the live bot reads none of this.

## 4. Versions (TH-04)

| value | before | now |
|---|---|---|
| North Star | `NS_EarlyCapture_top20_v2` | `NS_EarlyCapture_top20_v5` |
| the same, clock from the start of the move | `NS_EarlyCapture_top20_v3` | `NS_EarlyCapture_top20_v6` |
| main block of the morning report | `NS_EarlyCapture_top20_v4` | `NS_EarlyCapture_top20_v7` |
| goal model label | `goal_early_top20_v1` | `goal_early_top20_v2` |

- The daily row carries the value by the old definition beside the new one: `all_pairs_metric`, `all_pairs_n`,
  `all_pairs_early_capture`, `all_pairs_coverage`.
- The history is counted again: the row carries `history`, the earlier disjoint windows of the same length by the new
  definition (four of them, same days-up rule). `analyze_learning_progress` uses them as points, so the trend does not
  start from nothing and never mixes two definitions.
- The report counts both of its windows itself from the labels, so its comparison is corrected at once. It says among what the
  leaders are ranked.

## 5. The running check of the entry filter (ML-GOAL-GATE)

The definition of a leader changes inside its window (from 2026-12-04). The criteria do not change. The verdict is taken on the
corrected labels; the goal gain by the old labels is printed beside it (`goal_all_pairs`), and a note names the change. Seen before
the correction, on 25 of 28 days: +6.18 pp [-0.17, +13.49], a trade -0.209 pp [-0.465, +0.07]. The price part does not depend on
the labels, and its lower bound already rules KEEP out, so the correction cannot turn the check into a success.
The old final verdict ML-GOAL-SHADOW is not judged again.

The goal model learns on the corrected labels from the next night. More leaders means a higher base rate and somewhat higher scores,
while the floor comes from the scores of the previous 7 days, so for a few days the filter may let more through. This was NOT measured: the check needs the bot's log of decisions, and the
automatic control of the session refused it. The readout raises an anomaly when the filter admits outside 0.5-1.5 of the old rule.

## 6. Missed start

`CryptoBot_Pipeline_Daily`: `StartWhenAvailable = true`. Nothing else in the task changes. The pipeline is started once, as soon as the
computer is on. On such a day the nightly learning, which writes the leaders of yesterday, starts at the same moment. So the pipeline first waits until
yesterday has at least 95% of the pairs of the day before, looking once a minute, at most `PIPELINE_WAIT_LABELS_MIN = 90` minutes
(0 = no wait). On an ordinary morning it does not wait. After the limit the report goes out and says that the main value is not
counted. The old definition is kept in `.runtime/pipeline/task_pipeline_daily_0102.xml`.

## 7. Tests and check

`files/test_leader_labels_0102.py`: shares and stablecoins never take a place; coins whose name ends in B, core coins and delisted
coins stay; the list grows, heals and survives a broken file; old definition by the flag and by `all_pairs()`; versions; history
windows are disjoint and use only their own days; the analyzer does not mix definitions; the readout prints both.
Check on live data: 36 leaders for 12-18..12-31 and 40 for 12-04..12-17; no change before June.

## 8. Results (2027-01-02, labels only, live label store)

Leaders on our list before / after: 12-18..12-31 29 / 36; 12-04..12-17 32 / 40. By month: 2026-01 110 / 111, 02..05 no change,
06 82 / 86, 07 68 / 82, 08 75 / 87, 09 135 / 149, 10 96 / 120, 11 39 / 75, 12 65 / 83. In all 123 leaders come back and none is lost.
Coins that left the exchange later (GNS, HEI, MOVR, GLMR) keep their places. The value of the North Star itself appears with
the next nightly run; it was not computed by hand.

Period: the labels were checked over the maximum period, every day of the store (2025-12..2027-01). There is NO backtest of the
live entry filter with a goal model trained on the corrected labels: this part of TH-07 is not met, on purpose. The operator asked for
the correction knowing that the model learns from it, the old labels are known to be wrong, and the running check ML-GOAL-GATE
watches the filter. Rollback is the flag, then one night of training.
