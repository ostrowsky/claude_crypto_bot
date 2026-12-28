# Morning report: statements that were false or empty on 2026-12-28

- **Operator, 2026-12-28:** «проверь актуальность и достоверность отчета», then «исправь».
- **Truth harness:** TH-01, TH-02, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.
- No trading rule, gate or threshold changes. Only what is computed for, and printed in, the report.

| # | Printed | True | Fix |
|---|---|---|---|
| 1 | nothing about trend signals | they are the only purchase signals the reader gets | block "Trend signals": decisions of the last 24 h, purchases, sales, open, result of the last year |
| 2 | portfolio -10.8% | -23.9% with 0.1% a side | value is net of 0.2% a round trip for both sides of the comparison; the gross number stays beside it |
| 3 | "messages: 23.5 a day" | entries in the log; ordinary messages are off | "entries of the ordinary rules (log only)" |
| 4 | "ANOMALY:" with no reason | admitted share 1.72 of the old rule | both ML readouts name the reason |
| 5 | ML-ADMISSION-MATCH open since 10-30 | it judges the filter replaced on 12-03 | closed in the registry with a date and a reason, status CLOSED |
| 6 | ZIL stopped by `ml_proba_zone` | stopped by `ml_goal_gate` | the event's own reason code wins |
| 7 | quality of the old model only | the goal model decides since 12-03 | AUC of the goal score inside a day against its own target, 30 days, pair-weighted, 95% interval by days |
| 8 | "test the alert budget" | refuted on 2026-10-01 | a run test is never offered again (the 30-day limit removed) |
| 9 | "relax ML_GENERAL_HARD_BLOCK_..." | the key is read only when the goal model has no score | such proposals are not listed while `ML_GOAL_GATE_ENABLED` |
| 10 | "+4 more in the queue" | proposals without a passed criterion | only accepted proposals are counted |
| 11 | past decisions end on 12-25 | five decisions of 12-27 | decisions without a hypothesis id are shown too, newest last, six lines |
| 12 | critical alarm "1 of 15 leaders" | the 15 include BNB at +0.06% | the alarm judges only coins with +2.5% or more, and is silent below five of them |
| 13 | "a reason to retrain" | models are retrained every night | wording |

## Tests
`files/test_report_truth_1228.py`, one per row; written before the code.
**Rollback:** revert the commit; the report reads files and changes none that the bot reads.
