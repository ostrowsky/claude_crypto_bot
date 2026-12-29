# The portfolio shows trend signals only (operator, 2026-12-28: «Да, убери обычные правила из портфеля и перезапусти бота»)
TH-04, TH-07, TH-10, TH-12, TH-13.

## Why
Ordinary purchase messages are off since 2026-12-27, but the positions of those rules stayed on the screen «Позиции». Twice the reader took them for signals of the new model (BTC 12-27, AEVO 12-28).

## What changes
While `ORDINARY_TRADE_MESSAGES_ENABLED = False`:
- The button «Позиции», the command /positions and every counter of open signals (menu, state, stop) speak of the trend signals only (`.runtime/trend/state.json`).
- For each coin: price and time of purchase, days held, result after fees at the last closed 4h bar, the exit level (sale when a 4h bar closes below it), the time of the data. A sale "in the upper part of the move" can come above the level: the screen says so.
- No open signal: the screen says so, with the time of the last calculation. An unreadable file, or a calculation older than 9 h (two bars and an hour), is named: never shown as "no signals" without a word.
- /test keeps one line with the number of inner positions of the ordinary rules, without coins.
- «Монет в списке» in the menu counts the full list, as its button does.
Each step of the trend rule stores `last`, `level`, `asof` for every held coin. Display only: exit B itself and its decisions are unchanged.

Not changed: the ordinary rules, their positions, limits, events, learning, readouts. No trading decision changes, so neither a maximum-period backtest nor a shadow stage applies.

## How close the next signal is (operator, 2026-12-29: «Да, показывать»)
An empty screen did not tell a quiet market from a fault (STRK, 12-29: score 0.009 at a floor of 0.359). The screen now also shows the floor of the last calculation and the five coins not held with the highest scores,
each with its share of the floor. The figures come from the last row of `.runtime/trend/journal.jsonl` and only if that row is of the same bar as the state; otherwise the block is left out. A coin at or above the floor that is not held is marked:
it was not bought because the calculation was late or the coin had no fresh price. The score is not a probability of a rise, and the screen says so. Display only, no decision reads it. Rollback: revert the commit + restart.

**Rollback:** `ORDINARY_TRADE_MESSAGES_ENABLED = True` + restart brings back the old screen together with the messages.

## Tests (`files/test_portfolio_1228.py`)
Ordinary positions absent from the screen and the counter; trend signals with price, result and level; empty, stale and unreadable state; 4096 characters; flag on: the old screen; the level equals the trail of exit B and a close below it sells; a step stores the three fields; the floor and the nearest coins without the held ones, only from the row of the same bar; no screen of `bot.py` counts `state.positions` itself.
