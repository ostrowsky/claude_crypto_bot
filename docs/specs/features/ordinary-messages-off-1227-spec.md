# Ordinary purchase and sale messages off (operator, 2026-12-27: «Да, отключить»)
TH-01, TH-03, TH-07, TH-08, TH-10, TH-11, TH-12.

## Why
The ordinary signals (alignment, impulse_speed, trend, impulse 1h) do not beat ordinary coins and lose after fees. The evidence is the maximum-period backtest of the bot's own signals, 2026-03..12, already committed:
- `picker-vs-bot-1227-spec.md`: net -0.44% a trade, early purchases 9.8% (START on the same days +1.42%, 26.5%).
- `bot-signals-patient-exit-1227-spec.md`: another exit does not repair them; -0.49 pp against ordinary coins of the same bar [-0.73, -0.28] (80%).
- `entry-kinds-1227-spec.md`, `extended-coin-filter-1227-spec.md`, `coin-rating-filter-1227-spec.md`: no kind and no filter makes them better than ordinary coins.
About 30 of them a day hide the trial trend signals.

**Cost, known in advance.** The reader no longer hears of day leaders from these signals: 551 in 2026-03..12, 154 of them early.

## What changes
`ORDINARY_TRADE_MESSAGES_ENABLED = False`. Everything `_poll_coin` would write to the chat about ordinary trades (purchase, repeated purchase, sale, sale by time, leader switch, "continues after our exit") is not sent.
- Nothing else changes: entries, exits, positions, events, labels, nightly learning, readouts. The learning loop keeps its data.
- **A sale is still sent for a position whose purchase was sent.** A position carries `announced`; old positions count as announced. No purchase is left without its sale.
- After switching back on, the sale of a position whose purchase was not sent stays silent.
- Still sent: trial trend signals, market crash, leader of the day, morning and daily reports. The menu still shows the portfolio on request.
- The North Star counts the bot's entries, sent or not: from this date it describes the rules, not the messages the reader sees.

**Shadow.** The muted signals are themselves the shadow: the rules keep trading and every entry and exit is logged, so the choice can be judged at any time on later data. No canary stage: the change touches messages only, not one trading decision.

**Rollback:** `ORDINARY_TRADE_MESSAGES_ENABLED = True` + restart.

## Tests (`files/test_trade_messages.py`)
Purchase silent and marked; its later sale silent, also after a restart; sale of an announced position sent, also when the position is already removed; the re-alert without a position silent; flag on: all sent except the sale of an unannounced purchase; storage of the mark; only `_poll_coin` is wired, the trend, crash and leader messages are not.
