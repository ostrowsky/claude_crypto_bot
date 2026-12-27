# Trial message of the bot: the whole market crashed, a rebound of a day is likely (2026-12-27)

- **Status:** built, `CRASH_ALERT_ENABLED = True` (operator, 2026-12-27: «Да, добавить»). Rollback: False + restart. **Level:** trial, 80% (`acceptance-levels-1225-spec.md`).
- **Truth harness:** TH-01, TH-04, TH-05, TH-07, TH-08, TH-10, TH-11, TH-12.
- **Evidence:** `crash-hold-1227-spec.md`: passed one look at 2024-25. The learning loop gains one more judged signal; no other decision of the bot reads it.

## 1. The rule on the bot's own coins
At the close of a 15m bar at least half of the watchlist coins (at least 50 with data) have ln(close / close 4 hours ago) <= -0.10. The next event not before 24 h 15 min after the previous one. Same numbers as the tested rule; the coins are the bot's 93 instead of the 100 most traded.

**History of exactly this rule** (exploratory, after the look; purchase 15 min after the close, sale 24 h later, cost 0.30%, equal parts of all coins; today's list, so delisted coins are missing):

| | events | mean | 80% interval | median | won | without the best | worst |
|---|---|---|---|---|---|---|---|
| 2021-2025 | 45 | +4.23% | [+2.88, +5.94] | +3.5% | 69% | +3.46% | -21.7% |
| of them 2024-25 | 13 | +7.18% | [+4.02, +11.0] | +3.7% | 69% | +4.61% | -2.7% |

**Maximum-period backtest:** 2020-01-01..2025-12-31, all 15m history of the bot's coins the crash study uses; the first event with at least 50 coins is in 2021. The year 2026 is not included (the live record has one event of the top-100 rule there, +0.13%). With at least 30 coins: 53 events from 2020, +4.75% [+3.43, +6.26].

By year: 2021 +4.0 (21), 2022 +0.9 (9), 2023 +2.1 (2), 2024 +5.6 (10), 2025 +12.3 (3). 44 of the 45 lie within 6 h of an event of the top-100 rule. On the way coins fall 8-9% below the purchase on average.

## 2. Messages
1. **At the event:** marked "trial", what happened, what it means (rebound of a day, not a trend), the history above with the worst case, when the result will come. No buy signal, no position, no change of any other rule.
2. **After 24 h:** the reminder that the tested period is over and the result: mean of the coins after 0.30%, share of coins in plus. The price is the open of the 15m bar at the exit time, so a late start of the bot does not change it.

Both are logged in `bot_events.jsonl`: `crash_alert`, `crash_alert_result`. State in `.runtime/crash_alert.json`, written through a temporary file; a broken file means an empty state, not a crash.
A bar missed because the bot was busy or restarting is still judged within an hour (4 bars), later it is dropped: buying up to an hour later was tested, more was not good enough.
Failure of the module never stops the monitor loop; fewer than 50 coins with data give no message.

## 3. Readout `CRASH-ALERT`
Due 2027-12-27, at least 8 results. KEEP: lower 80% bound of the mean result > 0. ROLLBACK_SUGGESTED: upper 80% bound < 0. Otherwise inconclusive. The strict judgement stays with CAP-SHADOW.

## 4. Tests before the code (`files/test_crash_alert.py`)
The rule, its threshold and the minimum of coins; no second event inside 24 h 15 min; a missed bar is judged within an hour and not later; one message and one result, also across a restart; the result uses the price of the exit time and the cost; a broken state file; the flag; the message is marked trial and its markdown is balanced; wiring in the background; the verdict of the readout.
