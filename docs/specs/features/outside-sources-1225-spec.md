# New data sources for multi-day trend signals: network use, attention, news, margin longs (2026-12-25)

- **Status:** pre-registered before any outcome was computed. Offline research in `trader/outside_data.py` (download) and `trader/outside.py` (test); nothing in the bot changes.
- **Operator, 2026-12-25:** «ищи другой источник данных», after 21 841 price-rule combinations gave 0 of 3 on 2024-25. Case behind it: on 2026-12-22 Zcash moved 35 minutes before BTC, on news; price rules cannot see a cause.
- **Level:** trial signal (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-12, TH-13.

## 1. Sources, free, checked on 2026-12-25
| source | what | history | coins of the 93 | why the past is not rewritten |
|---|---|---|---|---|
| Coin Metrics community API | active addresses, transfers, addresses with a balance | from 2017 | 33 | counted from the chain itself |
| Wikipedia page views | readers of the coin's article | from 2017 | up to 34 | closed daily counts |
| GDELT | share of world news articles that name the coin next to a crypto word | from 2017 | up to 77 | articles by publication time; the index itself may be re-run (not checked) |
| Bitfinex | open margin longs, in coins | from 2021-02 | 19 | recorded each hour |

Not used: Santiment free (social volume only for the last 12 months), sentiment vendors (paid), Coin Metrics exchange flows (2 coins), stablecoin supply (one number for the whole market: too few independent events).

## 2. Features
- Flows (`ADDR` active addresses, `XFER` transfers, `WIKI`, `NEWS`): `x = log((mean of the last 3 days + e) / (mean of the 28 days before + e))`, e = 1% of the 28-day mean plus a tiny constant.
- Stocks (`HOLD` addresses with a balance, `LONG` margin longs): `x = log(value / value 7 days ago)`.
- `z = (x - mean) / sd` over the coin's own previous 90 days (the current day excluded, at least 60 values). Missing days stay missing.
- **RAW:** z. **AHEAD:** the part of z that price does not explain: the residual of a same-day regression over the coins on 1-day return, 7-day return, distance to the 25-day average and the volume flag.
- 6 sources x 2 forms = **12 candidates**, sign fixed: more is better.
- Decision once a day at 00:00 UTC, fill at the next 4h open. `NEWS` and `LONG` use the day that just closed; the others one day less, because they are published with a delay.

## 3. Signal and exit
In the top 10% of the covered coins that day (at least 12 covered), z or residual >= 1.5, and not in that state the day before. At most 2 a day, the strongest first, one position per coin. Exit B, cost 0.30%.
Control of a trade: the mean of all covered coins at the same bar.

## 4. Choice and look
- Choice on 2018-2023: at least 150 signals (100 for `LONG`), net > 0, p >= 0.80 for early entries and for money, positive in at least 60% of the years, and ahead of at least 4 of 5 false histories on both.
- False history: every coin's series is shifted by its own random number of days (100 or more, wrapped around), prices stay real. This breaks only the link between the source and the price.
- At most 3 finalists, one per source, by the money z-score. None: STOP, 2024-25 stays closed for these sources.
- Look on 2024-25, once: the trial rule with at least 40 signals. 2026 is not opened.
- Beside it, never a criterion: the daily rank correlation of each feature with the coming trade result (choice window only).
- 12 candidates at 80% x 80%: a lucky finalist is possible, so a pass means a forward record, not proof.

## 5. Tests before the code (`trader/test_outside.py`)
Features use no later day; the publication delay is applied; residual is unrelated to price inputs; signals respect the top share, the threshold and the first day; the false history keeps values and moves the days; a planted source
passes and noise does not; the look refuses a second run; page titles are added up; an unknown source is refused.

## 6. Results
