# Large holders on-chain: a feasibility pilot (2026-12-22)

Step 5 of `docs/reports/2026-12-21-independent-review-p6-plan.md`, started by the operator on 2026-12-22. Code `trader/holders.py`. Read-only public
nodes, no key, no order, no change of the signal bot. **No price outcome is computed in this pilot.**

## 1. Question
Accumulation by large holders is information that the price does not contain, if it can be seen. Can it, from raw transfers alone? Two stops, fixed in
the plan of 12-21: coverage below 40% of entries, or more than half of the changes among the top holders made by exchanges, bridges and contracts.

## 2. Coverage (measured before the rules below)
Pairs mapped by the CoinGecko list (Binance markets, then ticker). Main issue on Ethereum: 37.5% of pair-bars of 2020-22, and **44.3%** with 31 delisted or
ambiguous tickers assigned by hand (the hand list is a judgement; `trader/runtime/review_1222/cover2.py`). By year 38 / 45 / 46 / 46 / 46 / 45% for 2020-25.
The stop does not fire, but only because of the hand list.

## 3. Rules (before the download)
- **Tokens:** 30 drawn with seed 29 from the 96 tokens with an estimated 0.05-1.0 M transfers up to the end of 2022 (`trader/holders_pilot.json`). The 29
  most active tokens (LINK, SHIB, UNI...) and the nearly inactive ones are left out: size of the download. The result is about middle tokens only.
- **Data:** all Transfer events, blocks 4.0-16.308 M (2017-07..2022-12), ~11 M rows. 20 random windows are asked again at a random node; any difference
  stops the pilot. An address that sends more than it was seen to receive gets the difference as its initial balance (mint without an event).
- **Weeks:** 2020-2022, pair trading on Binance, at least 26 weeks after the first transfer seen.
- **Holders:** the 100 largest balances at the start or at the end of the week, without burn addresses.
- **Hub:** at least 50 different counterparties in one of the 30 tokens in the last 4 weeks up to the snapshot (causal). **Contract:** code at the address
  (asked today; a destroyed contract is missed). **Other:** the rest.
- **Measure:** share of the sum of absolute weekly balance changes made by hubs + contracts; mean over weeks, then over tokens.
- **STOP if > 50%.** Otherwise GO_ON: a separate spec with power, control `p6_null` / same month and turnover, and years 2018-23 before 2024-25.

Known limit, whatever the result: a cold wallet of an exchange has few counterparties and looks like a large investor. The share of hubs is a lower bound.

## 4. Result
**STOP, by a hair.** 30 tokens, 2 664 token-weeks, 9 604 041 transfers (`docs/audit/results/HOLDERS_PILOT.json`).

| Who changed the balances of the top 100 | Mean over tokens |
|---|---|
| Hubs (exchange-like, >= 50 counterparties in 4 weeks) | 38.2% |
| Other contracts | 12.0% |
| **Hubs + contracts** | **50.3%** (limit 50%) |
| Other addresses | 49.7% |

- Bootstrap over tokens gives [46.7%, 54.1%] (added after the run, not a criterion), 14 of 30 tokens are above half, range 31-82%. The measurement does
  not separate 50.3% from 50%. The rule was fixed in advance and is not relaxed.
- What supports it beyond the point value: cold wallets of exchanges sit in "other", so the true exchange share is not lower than measured.
- "Other" is also concentrated: about 16 such addresses move in a week, and the largest one makes 19% of all changes on average.
- Data quality: 247 of 247 parts, 20 of 20 random windows (16 731 rows) equal between nodes, contract code known for all 10 746 addresses.
- **Not tested:** whether accumulation predicts anything. No price outcome was computed. The line is closed for feasibility, it is not refuted.


Download note: the slow node is used only as a spare; which node serves a range does not change the rules (section 3 compares nodes).
Each request covers 1 000 blocks and moves to the next node after 12 s without an answer; before that one hanging request restarted a whole part.
