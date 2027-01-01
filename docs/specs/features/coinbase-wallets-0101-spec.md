# A token leaves the Coinbase wallets before Coinbase trades it (2027-01-01)

- **Status: NOT_PASSED, 0 of 3 (section 5). Registered before any of these dates was joined with a price.** Research in `trader/coinbase_wallets.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2027-01-01:** «запусти субагента по поиску другого источника данных. проверяй предложенные им данные на бэктестах. координируй его поиски». A scout searches and counts without prices, this file tests. Round 1.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** bench of `championship-1228-spec.md`, 4h bars, events of 2021-23. **Nothing after 2023 is read.**

## 1. Sources
| Name | Event | Cause |
|---|---|---|
| COINBASE | first transfer of a token **out of** the public Coinbase wallets (Ethereum logs); only Coinbase can sign it | the exchange tries the token before it opens trading; its US customers can buy only afterwards. An informed actor acts before he tells |
| CAKE | creation of the sale contract of a PancakeSwap token sale; the sale itself takes CAKE or its pool shares | the coin has to be owned by a known time, as BNB before a Launchpad (`dated-events-0101`, `bnb-launches-look-0101`): a second coin for the same cause |

Checked by the coordinator: 6 of 6 transfers drawn at random are in the chain at the stated second and start from a Coinbase wallet, by another node than the scout used; first trades on Coinbase agree for 3 of 3; the two tokens without a market (ELF, MC) have none. Creation and start of 29 sales were read again from the chain.
**Known faults (TH-05):** the wallet labels are of a later public list; the map of coins to contracts is of today; transfers before 2021-04-28 went out from other addresses and are missing (about 21 openings); Solana, BNB chain and own chains are not covered. The scout saw two headlines on how AXS moved; the result is printed without AXS too.
**Left out:** jumps of the USDT supply (one number for the whole market, refused in `outside-sources-1225`).

## 2. Rules
- **Purchase:** first 4h open at least five minutes after the event. Not bought if Coinbase already trades the coin (a reader sees that). Tokens that never opened (ELF, MC) **are** bought: the scout had left them out, which needed knowledge of the future. 41 events.
- **Sale, two ways:** `DATE` = the first 4h open at least five minutes after the first trade on Coinbase, known at that moment, at most 14 days after the event (the scout's rule, the next 16:00 UTC, would have sold CHZ two days before its opening); `B` = the live exit, because the goal is a rise of days. CAKE: `DATE` only, the last open at or before the start of the sale.
- Three candidates. At least 12 h, cost, eligible coins and held coins as in `dated-events-0101`, whose code is used.

## 3. Judgement
- **Excess** = net minus the mean of all eligible coins bought and sold at the same moments; control = the calendar moved by -26..-2 and +2..+26 weeks, 50 times, the best z of the three candidates in each.
- **PASSED** needs all: P(excess > 0) >= 80% by draws of months; net > 0; excess above zero without its two best trades; positive in at least two parts (COINBASE: June-August 2021, when the transfer led the announcement; the rest of 2021; 2022-23. CAKE: three years); z above the best of at least 40 of the 50 moved calendars.
- Printed: what could have been seen; the coin's gain over all coins in the 24 h **before** the purchase, which shows whether others were earlier.
- About 40 trades in 24 weeks: a small gain cannot be seen, and a pass is not a working signal, since Coinbase stopped such transfers in September 2022. It would say that wallets of exchanges are worth a wider search (other exchanges, today's wallets).

## 4. Tests before the code (`trader/test_coinbase_wallets.py`)
Parts; a clear gain passes and the same on moved dates does not; two trades cannot carry it; two parts of three; a loss after costs; 40 of 50; the table: no double coin, false alarms inside, coins already trading outside, the sale never before it is known, no date after 2023.

## 5. Result (2027-01-01, `docs/audit/results/COINBASE_WALLETS.json`): 0 of 3
Excess in pp a trade, 80% interval; "above" = moved calendars whose best z of three is below (40 of 50 needed).

| Candidate | Trades | Net % | Excess | P | Median net % | Without 2 best | Above | Could see |
|---|---|---|---|---|---|---|---|---|
| COINBASE, to the opening | 36 | +3.17 | +4.60 [-1.08, +10.29] | 76% | -2.99 | -1.23 | 37 | 7.5 |
| COINBASE, exit B | 36 | -1.64 | -2.99 [-9.56, +3.72] | 26% | -10.71 | -11.75 | 2 | 8.7 |
| CAKE, to the sale | 19 | -1.09 | +0.02 [-1.92, +1.93] | 50% | +0.31 | -1.09 | 7 | 2.6 |

- One coin, IOTX (+190 pp), makes the first line: -0.71 without it. By parts: June-August 2021 +25.6 (+2.0 without IOTX), rest of 2021 -3.35, 2022-23 -0.61.
- **Why: in the 24 h before the purchase the coins had already gained +16.5 pp over all others.** The transfer is late too; others knew before it. Held on for days the coins fall back: 11% of the trades won with exit B.
- CAKE: the cause seen on BNB does not carry over to a second coin.
- Closed on these years: no other exchange's wallets, no earlier Coinbase openings. The result says what the next source must have: **breadth** (most coins every week), since 20-40 events are carried by one coin.
- **Process fault, disclosed:** the commit with the code went in while one test of the table failed. The test was wrong, not the table: BLZ leaves only 8 h between purchase and sale and is not bought by the 12 h rule, while the test asked that every row can be bought. Corrected afterwards, no number changes.
