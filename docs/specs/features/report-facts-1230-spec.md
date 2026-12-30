# Morning report: one source of facts, no conclusion without evidence, self-check before sending

- **Operator, 2026-12-30:** «исправь эти ошибки не в конкретном экземпляре отчета, а в логике формирования всех последующих отчетов. отчет должен быть достоверным неточности ошибки и противоречия недопустимы».
- **Truth harness:** TH-01, TH-02, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.
- No trading rule, gate, threshold or live setting changes. `exit_validator` becomes stricter (row 5), it never becomes looser.

`files/report_facts.py` computes once, from the journal, the immutable label store and the 15m candles, everything the main block says. Window: the last 14 **completed** UTC days; the 14 days before it are the comparison.

| # | Printed on 12-30 | True | Rule from now on |
|---|---|---|---|
| 1 | "DEVELOPING", 11 -> 14 | two overlapping points; disjoint windows give +2.7 [-8, +13] | verdict only from two disjoint windows with a 95% interval, days drawn at random; inside zero = "change not proven"; under 20 leaders or 10 full days on a side = "too early" |
| 2 | "captures ~26% of the move" | losses were zero, potential was the close, and the time of the first purchase was joined with the result of the last trade | share of the move to the day's peak, losses included, first trade of the day with its own result; number of trades printed |
| 3 | main score 14.1 | same pairing defect; the window began in the middle of a day | `NS_EarlyCapture_top20_v4`: own result, whole days. v2 stays in `metrics_daily` unchanged (TH-04). The variant with earliness from the start of the move is printed beside it |
| 4 | "13 full days of 14" | the bot worked all 14; the window cut a day | completed days only |
| 5 | "can be applied: 5 -> 8" | 4 months of 10 positive, 2 zero | a zero month does not agree with a gain (`exit_validator`, and for reports already accepted); an unproven idea is never shown with a command to approve it |
| 6 | impulse_speed +0.30% a trade | 140 trades in the journal, -0.04% gross, -0.24% net; the pause rule sees 66 | all trades of the journal, gross and net, beside what the pause rule sees |
| 7 | "too early, ~12 days more" | the registered checks end in 2027 | the date of the registered check; without one: "no separate check" |
| 8 | "2 alarms, see the full report" | which ones | every alarm in words with its number |
| 9 | "successful 135: 31, 9, 2" | the rest was not named | all purposes, the sum equals the total |
| 10 | 4 leaders, 3 listed, no results | | every leader with the result of the trade; "journal only" while ordinary messages are off |
| 11 | precision 5.3% | chance gives 2.2% | base rate and lift beside it, counts printed |
| 12 | time to signal 0.52 h | 16 cases | count and share before +2.5% |
| 13 | "realised potential: unknown" | 20 of 53 trades match a rise | the reason is printed |
| 14 | models listed twice | | once |
| 15 | overdue checks without what is missing | | "deadline passed, N of M cases" |
| 16 | portfolio with today's trades against a basket until yesterday | | both on completed days |
| 17 | goal model: AUC on 12 days, counts on 26 | | both windows named |
| 18 | time to signal from the label store | its deadline is the OPEN of the hour whose high touched +2.5%, up to an hour too early | the first 15m close at +2.5%, at its closing time; 11 of 17 purchases came before it (6 of 16 by the old one) |
| 19 | mode alarms from the last file of each mode | a mode without trades keeps its old file (`impulse`: 3 days) | files older than 36 h are ignored |
| 20 | the old metrics row hides behind new facts | | its alarm and its next step stay (`RF_metrics_daily_stale`); facts that cannot be computed raise `RF_facts_unavailable` |
| 21 | a registered check marked ANOMALY stood only in the block "checks" (ML-GOAL-GATE, 1.75 times the old admission) | the alarms are counted before the checks run | `pipeline_notify` adds every check marked as an anomaly or a failed calculation to the alarms, with its reason, and to their count (added 2026-12-30, operator) |
| 22 | "in N times better than chance" printed for any ratio | | "worse" below 1 |

## The pause rule of impulse_speed is left as it is
It reads `critic_dataset`, where the mode is the one of the first selection, and sees half of the trades. The obvious repair was tested on the maximum period (3 141 trades, 2026-03-11..12-30, pause decided from the 14 days before): days paused by the full journal -0.10% a trade against -0.13% on active days (no separation); by the present source -0.22% against -0.01%. The decision differs on 57 of 295 days. The repair would make the rule worse, so only the report changes. Post hoc, not evidence for the present source either.

## Self-check
`files/report_check.py` reads the finished message before it is sent: the verdict against the interval, sums against totals, listed cases against their number, the pause state against the state file, the count of decisions against the next-step block, duplicate names, the number of alarms against the alarms listed, every anomaly of the checks against the alarms, "unknown" without a reason, empty values. A contradiction puts a warning naming it at the top of the message; the report is still sent. If the facts cannot be computed, the report says so and prints no verdict.

## Tests
`files/test_report_facts_1230.py`, written before the code.
**Rollback:** revert the commit; the report changes no file the bot reads.

## Result on 2026-12-30
Rebuilt on the live data without sending: 12.4 of 100 (n 28) against 11.3 (n 31), +1.2 [-7.6, +10.3]; 17% of the move; the self-check found nothing. No shadow or canary is needed: nothing the bot reads changes. The maximum-period backtest above concerns the pause rule, which stays.
