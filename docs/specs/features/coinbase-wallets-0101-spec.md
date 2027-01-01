# A token leaves the Coinbase wallets before Coinbase trades it (2027-01-01)

- **Status: registered before any of these dates was joined with a price.** Research in `trader/coinbase_wallets.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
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
