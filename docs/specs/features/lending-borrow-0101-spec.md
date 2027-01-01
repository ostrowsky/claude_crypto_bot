# Coins borrowed in lending protocols (2027-01-01)

- **Status: 0 of 2, NOT_PASSED; closed on 2020-23.** Registered before any return was joined. Research in `trader/lending.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2027-01-01:** «запусти субагента по поиску другого источника данных. проверяй предложенные им данные на бэктестах. координируй его поиски». Round 3; rounds 1-2: `coinbase-wallets-0101-spec.md`, `supply-0101-spec.md`. The scout itself does not recommend the source; it is tested because the operator asked for tests and the test is cheap.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. Bench 2020-23, **nothing after 2023 is read**.

## Source and cause
State of the contracts of Compound, Cream, Iron Bank, Aave v1/v2 (Ethereum), Venus and Cream (BNB Chain), one reading a day, 71 coins ever, 37-59 a year.
**Cause:** who borrowed a coin and sold it must buy it back. When few coins are left to lend, the rate jumps and holding the debt becomes dear. A strong rise of the debt is the other side: somebody has just sold.
**Known faults (TH-05):** much borrowing is farming and not short selling; the later return is small (median 2% of one day's turnover, counted by the scout); market lists come from late blocks; readings are 5.2 h early to 7.7 h late, so the time of the reading itself is used.
The scout's trigger columns look back only (checked in its script). The column `returned_7d_pct_of_day_quantity` looks ahead and is not read.

## Questions
| | Event (thresholds of the scout, from counts) | Eligible, with BNB | Expected |
|---|---|---|---|
| **RATE** | borrowing rate >= 20% a year and 3 times its median of 14 days, first time in 14 days, debt >= 1% of a day's turnover and not below a week ago | 87 | rise: buy |
| **RISE** | debt up >= 20% in 7 days, 3 times the usual move, >= 2% of a day's turnover | 298 | fall: a warning |

Left out: repayment begun (no further return follows). BNB is left out (borrowed for other uses). Once per coin in 28 days. Purchase at the first 4h open an hour or more after the reading, exit B, cost 0.30%.

## Judgement, once
Excess = net minus the mean of all eligible coins over the same bars; draws of months.
- **RATE passes:** P(excess > 0) >= 80%, net > 0, above zero without the three best trades, positive in two of 2020-21 / 2022 / 2023, above at least 80 of 100 draws of other lent coins at the same bars.
- **RISE passes:** the same conditions mirrored (excess below zero, below 80 of 100 draws), no condition on net. Only 122 of 3 747 START signals come within 28 days of such an event, so a pass is an observation that permits a filter test, not a filter.
- Printed: the same coins on 50 moved calendars (60-230 days).
- Power: RATE about 80 trades, only 4 pp and more can be seen; RISE about 2 pp.
- A pass of RATE is a proposal of one look at 2024-26. A failure closes borrowing in these protocols on these years.

## Tests before the code (`trader/test_lending.py`)
First open an hour after the reading; BNB, unknown coins and the future column are left out; moved dates keep the coin; a purchase must earn and a warning must fall; 80 of 100.

The first run stopped with an error while writing and printed no result; mended with a test, no rule changed.

## Result (2027-01-01, `docs/audit/results/LENDING.json`): 0 of 2
| | Trades | Excess, pp a trade, 80% | Net | Won | 2020 / 2021 / 2022 / 2023 | Other lent coins at the same bars (median) |
|---|---|---|---|---|---|---|
| RATE, buy | 76 | **-3.13 [-6.84, +0.50]** | +2.41% | 33% | +2.31 / -6.69 / -2.42 / +3.16 | -3.11; above 49 of 100 |
| RISE, warning | 279 | **-0.82 [-2.66, +1.07]** | +1.97% | 32% | +4.27 / -4.30 / +0.32 / +1.78 | -0.98; below 42 of 100 |

- RATE: a coin whose debt became dear does no better than any other lent coin at that moment. A gain above 0.5 pp a trade is ruled out. On moved calendars the same coins did better in 45 of 50 cases.
- RISE: P of a fall 70% (80% needed), three years of four against it, no difference from other lent coins.
- Lent coins as a group lag the market at these moments (older coins of the protocols); this is why the comparison with them is needed.
- Do not re-test other rates, windows or protocols on these years.
