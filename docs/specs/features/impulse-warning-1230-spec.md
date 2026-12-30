# An hourly impulse as a warning for START (2026-12-30)

- **Status: registered before the run.** Offline research in `trader/impulse_warning.py`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-30:** «проверь импульс как предупреждение на наших сигналах START».
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. **Only data before 2024 is read.**
- **Why:** GPT reports that coins with an hourly impulse lose 0.66 pp to other coins of the same hour in the next 72 h (`docs/reports/2026-12-30-review-gpt-hour-impulse.md`). A stable negative property could remove bad purchases or put them off.
- **Disclosed:** prices of 2020-23 have been used many times. Filters by a high 24h return were tried on START (`NOTHOT` in `task-ensemble-1228-spec.md`) and gave nothing, so the prior chance is small. The rule is my reading of GPT's description; its code was not opened.

## Impulse (hourly bars made of the 15m archive, coin against USDT)
At the close of an hour all hold: close above the highest close of the 24 hours before; 3-hour return >= 2%; 3-hour return minus BTC's >= 2 percentage points; turnover of the hour >= twice the mean of the 168 hours before; lows of the last three hours rise. An hour without data gives no impulse, nor do the windows that touch it.
**Warning at a 4h bar** = an impulse in one of the 24 hours that end with the close of this bar.

## Two uses, no parameter is tuned
START + exit B on the bench of `championship-1228-spec.md` (2020-23, delisted pairs included, cost 0.30%, next open, at >= 1 M USDT a day).
- **WAIT:** no purchase while the warning stands; the coin is bought later if START is still above its floor when the warning is gone.
- **DELAY:** a purchase with a warning is made 72 hours later (18 bars), whatever START says then, if the coin is still eligible; without a warning at once.

## Judgement
Against START + B: money = net minus all eligible coins at the same moments. **A use passes when all hold:** P(gain > 0) >= 90% (two uses, 80% for the pair); larger in at least 3 of 4 years and still positive without its best year; net > 0; excess without the best 1% not smaller; the 20-slot book better on average and in at least 3 of 4 years; at least 25 signals a year;
its z above the best z of the two uses in at least 4 of 5 fair histories (1001-1005; the hours of a fair history are the real ones turned together with their 4h bar); and the choice of trades is better than chance: dropping START's trades that carry a warning lifts the mean more than dropping as many random trades of the same months in at least 80% of 2 000 draws.

Beside it, not judged: all START trades with and without a warning; the same number of trades a year removed by the highest 24h return (is an impulse more than a large rise?); false signals removed next to all removed; and GPT's claim on our coins: fresh impulses (none in the 24 hours before) against the other eligible coins of the same bar, 72 h and exit B.
A pass = a proposal of one look at 2024-26 (the operator's decision). A failure closes the impulse as a warning for START on 2020-23.

## Tests before the code (`trader/test_impulse_warning.py`)
Each of the five conditions is needed; a missing hour gives no impulse; later hours change nothing; the warning covers exactly the 24 hours that end with the bar; turned hours add up to the fair 4h bar and keep their size when nothing is turned; WAIT buys later when the warning has gone, DELAY exactly 18 bars later and never twice; every condition of the judgement is needed.
