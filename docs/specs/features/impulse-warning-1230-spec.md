# An hourly impulse as a warning for START (2026-12-30)

- **Status: NOT_PASSED, both uses (2026-12-30).** Registered in 60a64cf before the run. Offline research in `trader/impulse_warning.py`; nothing in the bot changes. Rollback: not needed.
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

## Result (`docs/audit/results/IMPULSE_WARNING.json`, single run): NOT_PASSED
START + B equal to the championship card. 105 000 impulses, 50-52 thousand in the fair histories.

| | START + B | WAIT | DELAY |
|---|---|---|---|
| purchases | 3 747 | 3 412 | 3 671 |
| money over all coins of the same moments | +1.30 pp | +1.41 | +1.33 |
| gain (80%), P | - | +0.11 [-0.06, +0.28], 81% | +0.03 [-0.13, +0.20], 59% |
| gain 2020 / 21 / 22 / 23 | - | -0.02 / -0.11 / +0.25 / +0.14 | -0.01 / +0.23 / -0.14 / +0.11 |
| without its best year | - | 0.00 | -0.04 |
| z above the best of a fair history | - | 3 of 5 | 2 of 5 |
| net a trade | +1.84% | +1.93% | +1.80% |

- **The warned purchases are not worse.** 556 with an impulse in the last day: +1.73 pp; 3 191 without: +1.22. Dropping them beats random dropping in 18% of draws (80% needed). By years -2.1 / +4.1 / +1.7 / -0.7 against -0.6 / +0.6 / +2.3 / +0.7: no stable sign. Without the best 1% +0.11 against +0.41: a few large winners.
- False signals removed 15.2%, all removed 14.8%: no recognition.
- WAIT is better than plain dropping because START often buys the same coin a little later. Its gain is within noise.
- **GPT's claim holds for ordinary coins:** a fresh impulse is followed by -0.44 pp in 72 h against the other coins of the bar (95% [-0.64, -0.23], 35 315 cases; 2020 +0.16, 2021 -0.12, 2022 -0.98, 2023 -0.34) and by -0.28 with exit B [-0.57, +0.03]. START's choice does not carry this loss.
- Removing as many trades by the largest 24h return is no better either (38% of draws).

**Closed on 2020-23: an hourly impulse as a warning for START.** Do not re-test other windows or delays there. The advice to GPT to use it so is withdrawn (`docs/reports/2026-12-30-review-gpt-hd-cb.md`).
