# New coins put into circulation (2027-01-01)

- **Status: registered before any of these numbers was joined with a return.** Research in `trader/supply.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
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
