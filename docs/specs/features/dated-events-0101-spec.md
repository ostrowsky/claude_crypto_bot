# Events whose date is known in advance (2027-01-01)

- **Status: NOT_PASSED, 0 of 6 (section 5). Registered before any of these dates was joined with a price.** Offline research in `trader/dated_events.py`; nothing in the bot changes. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2027-01-01:** «ищи события с заранее известной датой», after attention sources (news, code, forums, Korean turnover) all proved to follow the price.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** bench of `championship-1228-spec.md`, 4h bars, 2019-2023, the maximum period on which the notices and the bench overlap. **Nothing after 2023 is read.**

## 1. Sources looked at (2026-12-31)
| Source | State |
|---|---|
| Binance notices | public; titles 2017-26 on disk, texts at one request in 12 s |
| FOMC calendar | public, federalreserve.gov, published a year ahead |
| CoinPaprika events | free, but 0-8 events a coin, most coins none: too few |
| CoinMarketCal | refuses automated reading (403), its interface needs an account: not used |
| Coindar | its robots file shuts out programs like this one: not used |
| Snapshot votes | verified pages match two bench coins with more than 150 votes (AAVE, GHST): too few |
| Unlock schedules | the open original is gone, copies wait for the operator (SUPPLY, `idea-review-1229-spec.md` section 12) |

Not tested again: network upgrades (UPGRADE, same spec, section 10), locked staking, listings, hours and weekdays. Trading contests are left out: they reward turnover, not holding.

## 2. Questions, each with one cause
| Name | Event | Cause | Coins | Deadline |
|---|---|---|---|---|
| HOLD | a sale or farming of a new coin on Binance (Launchpad, Launchpool); an airdrop to holders supported by Binance | one must own the coin by a known time to get something | BNB and the other coins asked for, without BTC, ETH, BETH and stablecoins; for an airdrop the coin of the holders | Launchpad: end of the period in which the balance counts; Launchpool: start of farming; airdrop: the snapshot |
| SWAP | token swap, redenomination, rebranding or move to an own mainnet, supported by Binance | a new name and a renewed interest up to the change | the old coin | the earliest stop of deposits or trading |
| FED | statement of a scheduled FOMC meeting, 14:00 New York | uncertainty ends at a known time | all eligible coins in equal parts | the statement |

The table of events (coin, release, deadline, notice) is read from the texts and committed as `trader/dated_events.json` **before** the first run. Left out: no clear time, less than 12 h between purchase and deadline, second notices of the same event, snapshots already taken, stablecoins, plain network upgrades (closed as UPGRADE), swaps whose deposits had stopped before the notice.
**Changed after reading the texts and before any price:** the draft left out every notice marked as updated later. All 24 such notes were read: none that is used changed the deadline (lists of countries, savings products, charts, a cancellation two years later), so they stay; a notice whose note moved the date is out (the second snapshot of XEM). Where a purchase needs only the first of many snapshots, the first one is the deadline. The table has 164 rows: 108 HOLD (83 launches, 25 airdrops) and 56 SWAP. Unscheduled and cancelled FOMC meetings are out.

**Purchase:** HOLD and SWAP at the first 4h open at least five minutes after the release; FED|DATE at the last open at least 24 h before the statement; FED|B at the first open after it.
**Two exits:** DATE = the last 4h open at or before the deadline; B = the live exit, for a rise that goes on for days. In all 6 candidates. Eligible coins only; a held coin is not bought again; cost as on the bench.

## 3. Judgement
- **Excess** for HOLD and SWAP: net minus the mean of all eligible coins bought and sold at the same moments. For FED: net of the basket minus the mean net of the same basket rule over the moved calendars of the same meeting, since there is no other market to compare with.
- **Moved calendars:** the whole calendar moved by -26..-2 and +2..+26 weeks, 50 times; weekday, hour, coin and length stay. This is the control for a coin that rose by itself in those years (BNB), and the luck pool: in every moved calendar the best z of the six candidates is taken. A purchase that the move carries out of 2019-2023 is left out (added after the first run stopped with an error there, before it printed any number).
- **PASSED** needs all: P(excess > 0) >= 80% by draws of months; at least three years with 8 or more trades, excess positive in all of them but one at most; net > 0; excess above zero without its three best trades; z above the best z of at least 40 of the 50 moved calendars.
- Printed beside each verdict: the effect the test could have seen.
- No choice is made between years, so there is no second window. A pass is a proposal of one look at 2024-26 by the operator, with many Launchpool events. A failure closes these questions on 2019-23.

## 4. Tests before the code (`trader/test_dated_events.py`)
Five minutes before an open is in time, four are not; DATE sells at the last open at or before the deadline; less than 12 h gives no trade; the FED purchase is 24 h before, B after the statement, summer and winter time of New York; an ineligible or held coin is not bought; the moved calendar keeps weekday, hour and length; a planted gain at the real dates passes and the same gain at every date does not; the three best trades cannot carry a pass; the table has no double, no stablecoin, no release after 2023 and every deadline after its release.

## 5. Result (2026-12-31, `docs/audit/results/DATED_EVENTS.json`): 0 of 6 pass
Excess in pp a trade, 80% interval; "beats" = moved calendars whose best z of six is below (40 of 50 needed); "own" = the same candidate on moved calendars.

| Candidate | Trades | Net % | Excess | P | Without 3 best | Beats | Own | Moved mean | Could see |
|---|---|---|---|---|---|---|---|---|---|
| HOLD, to the deadline | 94 | +2.01 | +0.56 [-0.64, +1.83] | 72% | -0.25 | 3 | 30 | +0.51 | 1.65 |
| HOLD, exit B | 87 | +4.12 | +2.54 [-1.02, +6.30] | 80% | -1.02 | 8 | 44 | +0.09 | 4.87 |
| SWAP, to the deadline | 29 | -0.81 | -0.31 [-3.18, +2.45] | 43% | -3.06 | 0 | 24 | +0.91 | 3.70 |
| SWAP, exit B | 29 | -5.71 | -3.64 [-6.55, -0.83] | 5% | -6.24 | 0 | 2 | +1.71 | 3.78 |
| FED, the day before | 39 | +0.37 | +0.44 [-0.19, +1.08] | 82% | -0.11 | 10 | 40 | 0.00 | 0.83 |
| FED, exit B after it | 39 | +4.17 | +2.21 [-0.29, +4.77] | 87% | -0.24 | 18 | 42 | +0.01 | 3.33 |

- Holding a coin up to a deadline gives as much as on moved dates (+0.56 against +0.51). A swap or a new name is followed by a loss to the market with exit B; only 29 of 56 were tradable, so years before 2021 are missing.
- After the FED statement: positive in four of five years, but three meetings carry it, and the best of six on moved calendars is higher in 32 of 50. Not shown, not refuted: a gain below 3.3 pp could not be seen on 39 meetings.
- **BNB alone (the split was announced, no verdict was).** To the deadline +1.63 pp [+0.21, +3.05], 61 trades, 62% won, four of five years, +0.48 without the three best; on moved dates +0.76, 43 of 50 are lower. With exit B +2.55 pp, above all 50, but -0.04 without the three best. The other coins: -1.43 [-3.06, +0.42]. BNB is the coin every sale and farming asked for, so the cause fits, but the split was seen after the main result had failed, and half of the gain is BNB's own rise. It is an observation. It can only be tested on new dates (2024-26), registered anew, by the operator's decision. **Done on 2027-01-01 (`bnb-launches-look-0101-spec.md`):** +1.61 pp on 25 trades, all of it before June 2024, -0.22 afterwards; no signal.
- These six are closed on 2019-23: no other lead times, coins or exits on these events.
