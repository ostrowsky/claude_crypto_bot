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
**Deviation, before the look:** GDELT answered 429 ("limit requests") to every request, also to single ones 25 seconds apart. The limit was not worked around; `NEWS` has no data and is left out. 10 candidates were judged.

**Choice, 2018-2023** (pp a trade against the covered coins of the same bar): `HOLD|RAW` and `ADDR|AHEAD` qualify; both go to the look.

| candidate | signals | net % | early pp (p) | money pp (p) | money of five false histories |
|---|---|---|---|---|---|
| HOLD RAW | 311 | +3.26 | +3.3 (0.98) | +2.22 (1.00) | -0.40, -0.69, 0.54, -0.12, -0.97 |
| ADDR AHEAD | 608 | +2.38 | +2.5 (0.98) | +0.96 (0.99) | 0.25, 0.46, -0.49, 0.34, -0.11 |
| WIKI RAW | 488 | +2.18 | -1.0 (0.21) | +0.85 (0.87) | up to 0.63 |
| ADDR RAW | 676 | +1.94 | -0.7 (0.30) | +0.38 (0.74) | up to 0.58 |
| HOLD AHEAD | 472 | +1.86 | +1.3 (0.82) | +0.34 (0.60) | up to 0.20 |
| LONG AHEAD / RAW | 214 / 176 | +0.68 / +0.18 | below zero | +0.53 / +0.48 | up to 0.25 |
| XFER RAW / AHEAD, WIKI AHEAD | 691 / 623 / 431 | +0.7..+1.4 | -2.9..0.0 | -0.25..-0.09 | |

The daily rank correlation over all coins is weak (`ADDR|AHEAD` +0.019, t 1.9; `HOLD|RAW` +0.002, t 0.1), so if there is anything, it is in the rare strong bursts only.

**Look, 2024-25, once: 0 of 2 pass.**

| finalist | signals | net % | early pp (p) | money pp [80%] | money of five false histories | verdict |
|---|---|---|---|---|---|---|
| HOLD RAW | 215 | +0.61 [-1.55, 2.89] | +1.1 (0.73) | **+1.16 [0.55, 1.79]** (p 0.99) | 0.69, 0.68, 0.80, 0.48, -0.10 | NOT_PASSED: the early part is 0.73, not 0.80 |
| ADDR AHEAD | 372 | -0.74 | +1.4 (0.89) | -0.63 [-1.31, 0.08] | -0.37..0.72 | NOT_PASSED |

`HOLD|RAW` is the first money advantage in this project that repeated on later years and was above all false histories. Against it: about half of the size also appears on false histories (mean +0.51); without the five best trades
the net is -0.52%; 2025 lost 1.66% a trade while the market fell; it wins 36% of the time. The bar is not lowered.

## 7. Independent check of HOLD on other coins (registered before any price outcome of these coins was joined with the source)
- **Rule frozen:** section 2-3, `HOLD|RAW`, nothing changed. Coins: the 35 assets with Coin Metrics `AdrBalCnt` and our own Binance archive that are **not** in the bot's list, delisted ones included; no stablecoins, wrapped coins, gold,
  or ERC-20 placeholders of coins that moved to their own chain (vet, icx, nas, aion, qtum, btm, trx, ae). List: `outside_data.FRESH`.
- **Years:** 2018-2025, all of them (a day counts when at least 12 of these coins are covered). One run. 2026 is not opened.
- **Claim is money**, because that is what repeated; the early share is reported beside it and decides only the word FULL.
  - `CONFIRMED` : at least 40 signals, net > 0, p(money) >= 0.80, money above at least 4 of 5 false histories. `CONFIRMED_FULL`: the same and p(early) >= 0.80. Otherwise `NOT_CONFIRMED`.
- NOT_CONFIRMED closes the source for entries. CONFIRMED leads to a forward record, marked trial, by the operator's decision.
- Known limits: these coins are smaller, so 0.30% costs are optimistic for some of them.

**Result: NOT_CONFIRMED.** 32 of the 35 coins have holder counts. 448 signals, 2020-25: money +0.15 pp [-0.89, 1.20] (p 0.58), net +1.35%, early **-3.7 pp**, positive in 2 of 6 years; false histories -0.64..+0.70. The source is closed for
entries: the repeat on the bot's own coins was luck or a property of those coins.

## 8. News, second provider (registered before any headline was joined with a price)
GDELT refuses, so `NEWS` gets its data from the public post lists of three outlets: CryptoSlate, CryptoPotato, crypto.news (about 122 000 posts since 2017; id, UTC time, address, title; no article text). It fills the open place of the
registered `NEWS`; sections 3 and 4 apply unchanged.
- A coin is named by whole words of the post **address** (fixed at publication; titles can be edited later). Names in `news_heads.WORDS`; ambiguous words are left out.
- Count per UTC day over the three outlets, 0 on days without a mention. Feature: `z = (sum of 3 days - 3m) / sqrt(3m + 1)`, m = mean of the 28 days before. Counts are too small for the 90-day scale of section 2. At least 90 days of archive before the first value.
- **Three forms:** `NEWS|RAW`, `NEWS|AHEAD` (residual of price, section 2), `CAUSE|AHEAD`: only posts with an event word (launch, upgrade, listing, ETF, partnership, court, funding, burn ...) and no price word (price, surge, rally, analysis ...).
- Threshold 1.5, top 10%, at most 2 a day, exit B. Choice 2018-2023 with 150 signals, look 2024-25 once, false histories by moved days. Together 13 candidates were judged on the choice window.
- A pass on 2024-25 also needs the independent check of section 7 on `FRESH` coins before any trial is offered.

**Result: 0 of 3 qualify, 2024-25 stays closed for news.** 121 464 posts; choice window 2019-2023 (a day needs 90 days of archive and 12 coins).

| candidate | signals | net % | early pp | money pp [80%] | money of false histories | daily rank correlation (t) |
|---|---|---|---|---|---|---|
| NEWS RAW | 738 | +1.33 | -2.6 | -0.52 [-1.18, 0.15] | -0.74..+0.44 | -0.023 (-3.4) |
| NEWS AHEAD | 655 | +0.84 | -1.7 | -1.14 [-1.75, -0.56] | -0.82..+0.36 | -0.012 (-2.3) |
| CAUSE AHEAD | 298 | +1.16 | 0.0 | -0.72 [-1.55, 0.11] | -0.91..+0.85 | -0.017 (-2.9) |

News comes late: a coin that is suddenly written about does worse than the others at that moment, also after its past rise is taken out, and also when only event headlines count. The reverse sign was **not** registered, so it is an
observation. Its clean test would be news as a warning (do not enter / leave), on 2024-25, which no news result has touched.

## 9. Where this leaves the search
Free and usable: Coin Metrics, Wikipedia, Bitfinex, open post lists. None of them starts a trade in time. Holder growth is closed, active addresses and transfers failed, Wikipedia and margin longs did not qualify.
Do not re-test these features with other windows, thresholds or exits on these years.
