# A surge of trading on the Korean exchanges as a reason to buy (2027-01-01)

- **Status: NO RULE on 2020-21 (section 7); 2022-23 stayed closed.** Registered before any Korean number was joined with a later price. Offline research in `trader/korea.py`; nothing in the bot changes. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2026-12-31:** «Да, проверить», after work on the code and talk of the users failed (`work-and-talk-1231-spec.md`).
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** bench of `championship-1228-spec.md`, 4h bars, 2020-23, the maximum period of the bench; hourly KRW candles of Upbit and Bithumb, public and free. **Nothing after 2023 is downloaded or read.**

## 1. Cause
COW on 2026-12-30: up 23% within five minutes, turnover on Upbit about 90 times the usual that day. Korean buyers trade in won on their own exchanges, almost only spot and mostly private people, so a crowd that comes there is a group of buyers of its own, not a copy of Binance. The question is whether it comes before the price or with it.
**Seen before this text:** the COW case, whose jump was largely given back within hours; and one earlier test, in which the Korean premium and the Korean share of turnover did not improve P6 signals in 2024-25 (`p6-new-data-1218-spec.md`). Not tested before: the surge itself as the reason to buy.

## 2. Numbers, all known at the close of a 4h bar
Korean turnover = Upbit + Bithumb in won, hours without a trade count as zero.
| | |
|---|---|
| k | ln(turnover of the last 24 h / mean day of the 30 days before them) |
| b | the same on Binance |
| premium | ln(Korean price / Binance price) minus the same of BTC, on Upbit, or on Bithumb where Upbit has no market |
| z1 | own return of the last 24 h, the market removed, in units of its spread (`lone_riser.own_returns`) |

**Covered:** eligible on the bench, first Korean candle at least 60 days old, some Korean turnover in the last 24 h, abs(premium) <= 25% (above it the ticker is another coin).
**Bias (TH-05):** both exchanges have deleted the candles of markets they closed (LUNA, SRM, OMG, BTG, REP answer 404). So the covered coins are survivors. For this reason every comparison, the main one included, is with the **covered** coins of the same bar, not with all coins; the net result stays flattered and is no evidence.

## 3. What comes first (description, 2020-21, decides nothing)
Hourly. Event: an hour whose Korean turnover is at least 10 times the mean hour of the 30 days before, the first in 72 h. Own return on Binance (minus the mean of the covered coins) over the 24 h before, the hour before, the hour itself, and the next 1, 4, 24 and 72 h; by month, with t. The same for surges of Binance turnover, for comparison.

## 4. Rules
| Rule | Signal |
|---|---|
| SURGE | k >= ln 5 |
| LED | k >= ln 5 and k - b >= ln 2: Korea grew at least twice as much as Binance |
| EARLY | k >= ln 3, k - b >= ln 1.5 and z1 <= 1: the crowd has come, the price has not moved |
| PAID | k >= ln 5 and premium >= 1%: Koreans pay more than the world |

A signal is the first bar in 18 at which the rule holds; a held coin is not bought again; no cap; purchase at the next open; exits B (live) and X8 (bare 8 ATR). 8 candidates.

## 5. Choice on 2020-21, one check on 2022-23
Excess = net minus the mean of the covered coins of the same bar bought and sold at the same moments. Draws, conditions and the measure of choice are those of `lone-riser-1231-spec.md` section 4: at least 25 trades a year, net > 0, excess > 0 in each year, P >= 80%, above 90 of 100 draws of random covered coins, better than the draws without the best 1%. **One** candidate goes to the check. With 8 candidates about one passes the draws by luck, so the choice is no evidence.
**PASSED** needs all: P >= 80%; excess > 0 in both years; net > 0; above 80 of 100 draws; without the best 1% better than the draws; above at least 16 of 20 runs with the Korean numbers of every coin moved in a circle by 180 days or more; the common book with START grows more than START alone.
The effect the check could have seen is printed. 2022-23 has been used by many tests, so a pass leads to a forward record and, by the operator's decision, one look at 2024-26. A failure closes these rules on 2020-23.

## 6. Tests before the code (`trader/test_korea.py`)
A candle counts only after it closed; later candles change nothing; missing hours are zero turnover, a market younger than 60 days is not covered; another coin under the same ticker is not covered; each rule needs each of its conditions; the first in 18 bars; moved numbers keep their values, stay with one coin and move together; an hourly event is the first in 72 h and a planted lead is found before and not after; the choice sends one candidate and the check does not run without it or twice; pages of candles are joined without gaps and doubles, whatever time zone the exchange reads.

## 7. Result (2026-12-31): NO RULE, 2022-23 not opened
**Data.** Candles exist for 80 bench coins on Upbit and 132 on Bithumb. BTC, ETH and XRP lack 0.2% of the hours; hourly returns of the two exchanges correlate 0.98 (BTC) at the same hour and about 0 one or nine hours away, so the clocks agree. Covered at a median bar: 25 coins in 2020, 57 in 2021.

**What comes first: the price.** Own return on Binance around a tenfold hour, %, mean of months, t in brackets:
| Surge on | 24 h before | hour before | the hour | next 1 h | next 4 h | next 24 h | next 72 h |
|---|---|---|---|---|---|---|---|
| Korea (~1 770 events) | +2.05 (7.3) | +1.11 (9.8) | +2.96 (9.6) | -0.36 (-4.8) | -0.55 (-5.5) | -0.49 (-2.3) | -0.85 (-2.6) |
| Binance (~1 120) | +3.48 (9.5) | +1.69 (12.4) | +4.82 (12.4) | -0.46 (-4.3) | -0.96 (-5.3) | -0.64 (-2.4) | -1.42 (-3.0) |

The coin is already up when the Korean turnover jumps, and lags the others afterwards. The order inside the hour itself is not visible in hourly candles. The Korean surge behaves like the Binance one, only weaker: it is no crowd of its own.

**Choice on 2020-21**, excess over covered coins in pp a trade (80%), trades, draws beaten (90 of 100 needed):
| Rule | exit B | exit X8 |
|---|---|---|
| SURGE | +0.25 [-1.22, +1.71], 581, 64 | +7.37 [+1.33, +14.16], 397, 21 |
| LED | -0.77 [-2.15, +0.66], 312, 26 | +10.79 [+3.27, +19.10], 241, 43 |
| EARLY | +0.04 [-1.07, +1.14], 573, 68 | +10.33 [+2.15, +19.86], 380, 53 |
| PAID | -2.73 [-4.84, -0.66], 167, 6 | +4.85 [-5.71, +16.29], 140, 16 |

None passes the draws. The large X8 numbers belong to the exit in 2020-21: random covered coins at the same bars give +9.5..+15.6. Early entries are 2-11%, the same as at random (9-10%).
**What it could have seen:** about 1.9 pp a trade for SURGE with B, so a smaller gain is not excluded. The surviving coins flatter the net result, not this comparison.
**Closed:** these rules on 2020-23. Not a source of early entries.
