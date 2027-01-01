# New coins put into circulation (2027-01-01)

- **Status: FILTER PASSED on 2020-23, small; SLOW NOT_PASSED (section 5). **The look at 2024-26 was taken on 2027-01-01 and FAILED for both thresholds (`supply-look-0101-spec.md`): closed.** Registered before any of these numbers was joined with a return.** Research in `trader/supply.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2027-01-01:** «запусти субагента по поиску другого источника данных. проверяй предложенные им данные на бэктестах. координируй его поиски». Round 2; round 1 is `coinbase-wallets-0101-spec.md`.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** bench of `championship-1228-spec.md`, 2020-23. **Nothing after 2023 is read.**

## 1. Source and cause
Circulating supply as published by the projects, daily, from the free community data of Coin Metrics (market value divided by price; **licence CC BY-NC 4.0, non-commercial use only**, to be settled before any live use). 335 bench coins, delisted ones included.
**Cause:** new coins go to miners, stakers, teams and funds, who sell steadily. A rise in a coin whose supply grows by several percent a month has to absorb them every day; where the flow has just slowed, the same buying is enough for a rise. It is a fact about who must sell, not about attention.

**Checked by the coordinator before any return:** the price of the source equals the open of the bench for every coin with a common history (median difference below 1.5%), so the tickers mean the same coins, except for parts of LUNA (after its collapse), QUICK and REP. Days that differ by more than 15% are emptied by rule. Every number is built again here from the daily file, not taken from the scout's tables.
**Known faults (TH-05):** whether the history was later corrected is not proven (old publishing errors are still in it, which speaks against a cleaned record); a third of the coin-weeks does not move in 16 weeks, and a dead feed looks like no issue; large steps may be a new definition and not new coins.

Left out: emission cuts written in the protocol (23 of at least 10% in four years: too few), forced purchases of index tokens (about 4 bp of the supply), falls of the supply (half are corrections).

## 2. Numbers
Every Sunday, UTC: supply = median of that day and the two before, a value lives seven days. It is used from Tuesday 00:00 UTC, a whole day after the Sunday is over. `issue4` = growth over 4 weeks, `issue12` = growth over the 12 weeks before those. Flag `jump`: a weekly step above 30% in the last 16 weeks; flag `fall`: a step below -2%.

| Question | Rule |
|---|---|
| **FILTER** | leave out a START signal if `issue4` >= 2% and no `jump`; unknown and flagged coins stay. Exit B |
| **SLOW** | buy on Tuesday 00:00 UTC if `issue12` >= 3% and the weekly issue of the last 4 weeks is below half of the former one; no flag, coins issued in at least 13 of 16 weeks, no week above a quarter of the sum, the source moved in at least 3 of the last 4 weeks; once a coin in 12 weeks. Exit B |
| LINK, described only | return over 28 days of coins with `issue4` >= 2% minus the other covered coins of the same week |

The thresholds are the scout's, set on counts. Two judged candidates, one look at 2020-23, no choice between years.

## 3. Judgement
Excess = net minus the mean of all eligible coins at the same moments; draws of months.
- **FILTER passes** if: P(gain over all START signals > 0) >= 80%; net of the kept > 0; gain positive in at least three of four years; still positive when the three worst skipped trades are put aside; above at least 80 of 100 **swaps**, in which each coin gets the supply of another coin that came to the bench at about the same time (four groups by age). That is the control for "young coins", and for the luck of dropping weak groups. Supply moved by 26-50 weeks: printed.
- **SLOW passes** if: P(excess > 0) >= 80%; net > 0; above zero without its three best trades; positive in at least two of 2020-21, 2022, 2023; above at least 80 of 100 draws of other coins with issue bought at the same moments.
- Printed: share of all and of false signals removed.
- Expected power: FILTER changes perhaps a sixth of 3 700 trades, so about 0.2-0.3 pp a trade can be seen; SLOW has about 100 trades, about 3 pp.
- A pass is a proposal of one look at 2024-26, by the operator. A failure closes published supply as a source on these years.

## 4. Tests before the code (`trader/test_supply.py`)
Median of past days only, seven days of patience, use two days later; issue; flags last 16 weeks; the filter leaves the unknown alone; a slowdown is one event, a steady, dead or single-step supply none; three trades cannot carry a pass; 80 of 100; swaps stay inside the age group and among covered coins.

The first run stopped with an error before it printed any result (trades came without their month); mended with a test of its own, no rule changed.

## 5. Result (2027-01-01, `docs/audit/results/SUPPLY.json`)
**FILTER: PASSED.** 3 747 START trades, supply known for 3 173; 538 are skipped.

| | All START | Kept | Skipped |
|---|---|---|---|
| Excess, pp a trade | +1.30 | +1.41 | +0.64 |
| Net, % a trade | +1.84 | +1.96 | +0.81 |

Gain **+0.11 pp a trade [+0.01, +0.21]** (80%), P 92%; years +0.03 / +0.21 / +0.14 / +0.08; +0.07 without the three worst skipped trades; above 88 of 100 swaps and 43 of 50 shifts. It does not recognise false signals: 14.9% of the false ones and 14.4% of all are removed. One of two candidates passed at the 80% level, so chance is not excluded.

**SLOW: NOT_PASSED.** 113 trades, +1.81 pp [-2.30, +6.37], P 65%, 29% won, -2.14 without the three best; above 90 of 100 draws. Not refuted: an effect below 6 pp could not be seen.
**LINK:** coins with heavy issue -1.02 pp in 28 days against the others [-2.38, +0.35], P 83% for the expected sign; two years of four.

**Seen afterwards, an observation and not a result.** Inside the skipped group the excess does not fall as the issue grows; the break is between coins with **no** new coins and coins with **any**. Same rule with other thresholds:

| Skip if 4-week issue is at least | Skipped | Gain, pp a trade, 80% | 2020 / 2021 / 2022 / 2023 | Above of 100 swaps | Kept without the best 1% (all: +0.38) |
|---|---|---|---|---|---|
| 0.05% | 1 474 | +0.78 [+0.55, +1.00] | +0.92 / +0.83 / +0.97 / **+0.02** | 100 | +0.95 |
| 0.5% | 992 | +0.44 [+0.27, +0.61] | +0.44 / +0.74 / +0.57 / -0.01 | 100 | +0.69 |
| 1% | 727 | +0.20 [+0.08, +0.31] | -0.06 / +0.41 / +0.29 / +0.03 | 95 | +0.49 |
| 2% (registered) | 538 | +0.11 [+0.01, +0.21] | +0.03 / +0.21 / +0.14 / +0.08 | 88 | +0.43 |
| 4% | 341 | +0.10 [+0.02, +0.18] | -0.02 / +0.33 / +0.05 / +0.04 | 93 | +0.44 |

- The strict form is the largest gain of any filter of START so far and fits the cause, but it was chosen after the outcome, and **it gave nothing in 2023**. Early entries are removed in the same share as false ones (39 and 40%): the gain comes from the size of the trades, not from fewer false starts.
- A supply that does not move may also be a dead feed; then the filter would be a mark of some other kind of coin.
- **Proposed look, by the operator:** START trades of 2024-26, two candidates fixed now: skip at 0.05% and at 2%, same conditions, with the supply of 2024-26 fetched from the same source before any return is joined. The strict form is the main one. No other threshold.
- Before any live use: the licence, and a daily supply of our own.
