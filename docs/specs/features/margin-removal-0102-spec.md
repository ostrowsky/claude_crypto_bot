# A coin can no longer be borrowed on margin (2027-01-02)

- **Status: NOT_PASSED, closed on the notices of 2021-23.** Registered before any return was computed (commit 8ac38f9). Research in `trader/margin_removal.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2027-01-02:** «Да, искать» (sources that are visible only live), after «проверяй предложенные им данные на бэктестах. координируй его поиски». Round 4 of the scout; rounds 1-3: `coinbase-wallets-0101-spec.md`, `supply-0101-spec.md`, `lending-borrow-0101-spec.md`.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. Window 2021-07..2023-04, **nothing after 2023 is read**.

## Cause and source
Binance announces that a coin stops being borrowable. Whoever borrowed it and sold it must buy it back before the date, or Binance does it for him: a forced purchase with a date known in advance.
Source: titles of Binance notices with the time of release (`trader/runtime/notices/`), coins read from the titles into `trader/margin_notices.json`, 53 coins, the first notice of each.
- **CROSS, 28 coins in 9 notices (2022-12-15..2023-03-27):** "as Borrowable Assets From Cross Margin". The cleanest case.
- **WIDE:** CROSS and 25 coins that left margin as a whole. Here those who bought on credit must sell as well.
Left out before any price: LUNA, ANC, MIR, FTT, SRM, RAY (the notice followed the collapse of the coin itself); removals of single pairs.

**Known faults (TH-05).** The texts of the notices are not available (the site answers automated reading with an empty page, this is not worked around), so the exact date is unknown and "& more" coins are missing. Titles of September-November 2023 carry the date: 7-9 days after the release, once 14. The size of the debt is not published. Most of the coins are small: only 14 of 53 pass the turnover floor of our bench, so this is not a signal for large sums.

## Rule, fixed
Purchase at the first 4h open at least five minutes after the release, sale seven days later (before the usual date), cost 0.30% a round trip. Any pair with candles counts, without the turnover floor.
**Excess** = net minus the mean of the 20 pairs nearest in turnover (30 days before the bar) held over the same bars; coins of the table are never in that group.

## Judgement, once
Draws of whole notices (80%), because coins of one notice move together.
Passes: P(excess > 0) >= 80%; net > 0; above zero without the three best trades; both halves of the notices above zero; above at least 80 of 100 draws in which every coin is replaced by one of its 20 neighbours; above at least 40 of 50 moved calendars (the same coins 2-26 weeks earlier or later).
Two sets are judged, CROSS first. A pass of WIDE alone is an observation.
Described, not judged: the 24 h before the purchase (was it late), each of the seven days, exit B is not used because a forced purchase ends on the date.
**Power:** about 27 trades in 9 notices; only an advantage of about 4-6 pp can be seen. "Not passed" is therefore not a refutation.
A pass leads to a proposal of one look at the notices of 2026 (25 coins), not to a signal.

## Tests before the code (`trader/test_margin_removal.py`)
Purchase after the release; neighbours by turnover known before the bar and never an event coin; a pair that stops trading is sold at its last open; notices are drawn whole; every condition can fail.

## Result (2027-01-02, `docs/audit/results/MARGIN_REMOVAL.json`)
| | Coins / notices | Excess over pairs of the same turnover, 7 days, 80% | P | Net | Halves of the notices | Draws of neighbours | Moved calendars |
|---|---|---|---|---|---|---|---|
| CROSS | 26 / 9 | **-0.97 pp [-2.41, +0.76]** | 23% | +2.51% | -1.59 / +0.72 | above 23 of 100 | above 17 of 50 |
| WIDE | 49 / 17 | **-3.29 pp [-5.17, -1.71]** | 0% | -1.54% | -4.57 / -2.47 | above 0 of 100 | above 2 of 50 |

- No forced purchase is visible. CROSS could have shown about 2 pp (the estimate of 4-6 pp before the run was too careful); an advantage above 0.8 pp is unlikely. The positive net is January 2023, when everything rose.
- No late entry either: the coins moved with their neighbours on the day before (+0.33 pp).
- **Seen afterwards, not a finding:** coins that leave margin altogether lag their neighbours, -3.29 pp in a week. One coin (YFII, -45 pp) carries a part: without it about -2.4. The expected sign was the opposite one. About 25 coins a year, none of them bought by START often, so there is nothing to filter.
- The look at the notices of 2026 is not proposed.
- Four coins of the table have no trade: SNM and BCHA are not on the bench; the candles of LOOM and CREAM against USDT begin later in our archive (checked).

## The list of live-only sources
The scout requested about 25 (quotas and rates of borrowing, collateral, wallet and margin switches, trading parameters of seven exchanges, validator queues, staking pools, market-maker wallets, votes, vesting contracts, large timed orders on Hyperliquid). Its conclusion, accepted: **nothing deserves a recorder.** Either nobody is forced to buy, or the status does not change for weeks, or there are fewer than 80 coins. The best one, timed orders on Hyperliquid: of 28 purchases in 30 days worth at least 1% of a day's turnover, 23 were cancelled and 6 really bought that much; only orders of wallets visible on 1-2 January are counted.
