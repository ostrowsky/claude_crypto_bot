# Notice: a coin rises for days against the market (2026-12-31)

- **Status: code and history; the bot shows it after its next restart.** Behaviour change in the messages only: no position, no gate, no signal, nothing learns from it.
- **Operator, 2026-12-30:** «Да, добавить» to "add an informational message about a multi-day rise of a coin, without advice to buy".
- **Truth harness:** TH-01, TH-02, TH-03, TH-05, TH-07, TH-08, TH-10, TH-12, TH-13.
- **Why:** START is silent when there is no market wave (31% of the time), so the operator does not see a coin like STRK (+100% in December) at all. A model for such moments was not better than random coins (`start-partner-1230-spec.md`), so this is information and not a purchase signal.

## Rule (closed 4h bars; all Binance spot coins: the 93, others from 1 M USDT a day over 20 days)
1. the close is at least 30% above the close of 7 days ago;
2. the median coin rose no more than 5% in the same 7 days (at least 30 coins with data);
3. it is not one jump: the best 24 hours give at most 60% of the rise (in logs);
4. it still stands: the close is no more than 10% below the highest close of the 7 days;
5. no notice about this coin in the last 14 days.

The thresholds were set by the number of messages and by the moment of the STRK case only, **before any outcome was computed**: about 0.8 a day in December 2026 (24 in 31 days), 915 in 2020-23; STRK on 12-20 at 0.0504 (the low was 0.036, later 0.073). Seen beside it: counts for 20, 25, 40% and for a market limit of 10%.

## What the message says
Coin, rise over 7 days, price, the median coin; what followed such cases in 2020-23; that it is not a signal. All coins of one bar in one message. A notice older than 12 hours is dropped, not sent.

## History, one maximum-period backtest on the bench of `championship-1228-spec.md` (2020-23, delisted pairs included)
Description, it decides nothing. From the next open, 14 days, price change without costs: share up, median, mean, mean of all eligible coins at the same moments, 80% interval of the difference (whole months), share that made +20% before -10%. The numbers go into the message as they come out, good or bad. 2024-26 is not read, except the count above.

## Code
`files/multiday_notice.py` (rule, state, text), called by the step of `files/trend_signals.py` after the signals are saved; an error here is printed and never stops a trend signal. Own state `.runtime/trend/notices.json`: the running bot of the old version does not read it, so its messages are not disturbed before the restart. Research copy of the rule: `trader/multiday_notice.py`.
No shadow period: the message is marked as information. **Flag** `MULTIDAY_NOTICE_ENABLED`. **Rollback:** False, no restart (the step reads the config anew; what is already queued is dropped after 12 hours).

## Tests before the code
`files/test_multiday_notice.py`, `trader/test_multiday_notice.py`: a steady rise against a flat market fires once and again after 14 days only; a jump of one day, a rise with the market, a rise already given back do not; later bars change nothing; an old notice is not sent, a failed one waits, nothing is sent twice; the switch works; an error does not break the step; the text says that it is not a signal and contains the history.

## Log
**2026-12-31, history** (single run, `docs/audit/results/MULTIDAY_NOTICE.json`).

| 14 days after | cases | higher | median | mean | other coins, mean | -10% before +20% | +20% first |
|---|---|---|---|---|---|---|---|
| 2020 | 116 | 50% | -0.6% | +4.5% | +5.8% | 63% | 33% |
| 2021 | 378 | 48% | -0.9% | +13.0% | +22.9% | 60% | 37% |
| 2022 | 167 | 26% | -13.1% | -11.7% | -4.9% | 71% | 22% |
| 2023 | 237 | 41% | -4.7% | +0.7% | +5.3% | 57% | 35% |
| **all** | **898** | **43%** | **-5.5%** | +4.1% | +10.9% | 62% | 33% |

- Worse than the other coins by 6.8 pp [-12.2, -1.9] (80%), in all four years: such a rise is on average late. It is the reason why this is a notice and not a signal, and the message says it.
- Price change without costs; 17 cases at the end of 2023 have no 14 days and are left out.
- One test of the research copy was wrong when the history ran (its path did meet the rule on the way up). The test was corrected, the rule was not changed.
- Replay on the live candles of the last 31 days: 24 notices, the same as the count above; STRK 12-20 08:00 UTC, 0.05043. The first live step only notes the coins that were due before, so STRK is not repeated.
