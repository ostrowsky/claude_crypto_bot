# Trend picker: the single look at 2026 (2026-12-26)

- **Status:** done, **NOT_PASSED**; the picker does not go into the bot. Offline research in `trader/trend_picker_2026.py`; nothing in the bot changes. **Operator, 2026-12-26:** «Да, открыть 2026».
- **What is looked at:** the START arm of `trend-picker-1225-spec.md`, unchanged: 93 coins of the bot, decision at every closed 4h bar, at most 2 signals a day, exit B, cost 0.30%, trained on entries more than 120 days before 2026-01-01. It was OPEN after `shuffle-defect-1226-spec.md`.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. **Level:** trial, 80%. k = 1, one look, the program refuses a second.

## 1. Data
The archive ends at 2026-11-04 08:00 UTC for all 93 coins. The rest up to 2026-12-26 00:00 UTC is taken from the public Binance 15m klines (GET, no key) into `trader/runtime/look2026/`, from 2026-10-25 on; the closes of the overlap must be equal to the archive. Trades still open at the end are marked at the last close, as in every earlier window.
The coin list is today's list of the bot: coins delisted since are missing. The control uses the same coins at the same bar, so the difference is less touched by this than the net.

## 2. Verdict
**TRIAL only if all hold:** p(early) >= 0.80; p(money against all coins at the same bar) >= 0.80; mean net trade > 0; money above at least 4 of 5 fair histories (`fair_game`, worlds 1001-1005, trained and tested on the fair history).
Otherwise NOT_PASSED and it does not go into the bot. About 120 signals are expected; with the 2024-25 spread a true +0.86 pp passes the money condition in about half of the cases. So a failure with a positive mean is "not shown", not "refuted".
TRIAL -> a proposal to switch it on in the bot marked "trial", the operator's decision, behind a flag.
**Reported beside it, decides nothing:** each quarter; result without the best 2% of the trades, next to the same cut of the control; the five largest trades; money on 2024-26 pooled.

## 3. Tests before the code (`trader/test_trend_picker_2026.py`)
The new store continues the archive without a double bar; unequal overlap stops the run; the look is refused when a result exists; the cut takes the best share of both sides; training ends before 2025-09-03.

## 4. Log
### 2026-12-26 — the look, 2026-01-01 .. 12-26 (code 0e4ebe0, `TREND_PICKER_2026.json`): NOT_PASSED
| condition | result | needed |
|---|---|---|
| early minus the control | +11.2 pp [7.1, 15.6], p 1.00 | 0.80 |
| **money minus the control** | **-0.17 pp [-0.89, 0.63], p 0.39** | 0.80 |
| mean net trade | +0.99% | > 0 |
| **money above fair histories** (-1.05, -0.36, -0.25, -0.02, +1.12) | **3 of 5** | 4 of 5 |

120 signals, 0.33 a day, 7.2 days held, 35% won, median -2.90%; an early signal in 4.6% of 613 uptrends. Quarters, money: +0.11, -0.15, -1.21, +2.32 (12 signals).
- **The net is the market's:** all coins at the same bars give +1.16%. Without the best 2% on both sides +0.52% against +0.38%, so rare large trades do not explain the failure.
- The early advantage is geometry once more: fair histories give +7.2..+13.9 pp.
- 2024-26 pooled: about +0.53 pp [-0.2, 1.2]; computed from the two published intervals, not from the trades. An advantage above ~0.6 pp in 2026 is unlikely (upper 80% bound), a small one is not excluded.
- **Closed.** Do not re-test this picker, its features, targets, floors or caps. Forward recording is not proposed: at 0.33 signals a day a +0.5 pp advantage would need many years.
