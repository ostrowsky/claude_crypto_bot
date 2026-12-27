# Buying after a market-wide crash and holding to the end of the rise (2026-12-27)

- **Status:** done 2026-12-27: HOLD_WORTH by the written rule, but the gain of holding is all 2021; the 24 h rule with the most fallen third is the better candidate. The look at 2024-25 (section 8): SIGNAL passed, THIRD passed only by one event. Offline research in `trader/crash_hold.py`; no order, nothing in the bot or in CAP-SHADOW changes. **Operator, 2026-12-27:** «Да, проверить» (hold to the end of the trend after a crash, and which coins recover better).
- **Level:** trial, 80%; no limit on the number of signals, one crash = one event. **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Disclosed:** the crash rule was picked among 8 on 2018-22 and seen on 2023-25 and 2026, always with a fixed 24 h or 72 h hold: 24 h +3.57% an event, **72 h only +2.05%, and -5.41% in 2022**. So a longer hold starts with evidence against it. A pass here is a reason for the next check, not a proof.
- Before writing this only the number of crashes on aligned 4h closes was counted (8 in 2020-23), no outcome; that is why the frozen 15m rule is used.

## 1. Events and purchases
CAP_W4_X50_H24 unchanged: at a 15m close at least half of the top 100 pairs by turnover lost 10% in 4 h; the next event not before 24 h have passed. Windows 2018-03..2022-12 and 2023-03..2023-12, nothing after 2023.
Every pair of that day's universe is bought at the open of the bar after the next one (the same moment as in CAP). 4h bars for the exits are counted from the purchase, so there is no waiting for a round hour. Cost 0.30%.
A coin that stops trading is sold at its last price.

## 2. Exits
**B (primary)** - the trail of the previous checks. Beside it: 24 h (the known rule) and the wide 8-ATR trail up to 90 days (descriptive).

## 3. Control
For every event 5 random moments of the same month, the universe of that day, the same exits. Excess = event minus the mean of its moments. Draws take whole months.

## 4. Decision on holding (all)
1. mean net of an event with exit B > 0 in at least 80% of draws;
2. excess over ordinary moments > 0 in at least 80%;
3. B minus 24 h on the same events > 0 in at least 80%;
4. mean net > 0 without the two best events;
5. mean net > 0 in more than half of the years with at least 3 events.
All -> HOLD_WORTH (then a look at 2024-25 is the operator's decision). Otherwise the 24 h rule stays as it is.
Also printed: share of early purchases of a multi-day rise after a crash and at ordinary moments, days held, every event.

## 5. Which coins
Thirds of the universe at the event by: fall in the 4 h of the crash; 60-day return before the crash; 30-day turnover; daily volatility. 3 thirds x 4 features x 2 exits (24 h, B) = 24 cells, value = third minus the mean of the thirds, t over months.
A cell counts if its t is above the largest t of the 24 in at least 80% of 2 000 random flips of the sign of whole months. Descriptive: a place, not a signal.

## 6. Tests before the code (`trader/test_crash_hold.py`)
Bars counted from the purchase open exactly at it and lose nothing; the 24 h result is open to open with costs; nothing after the purchase changes the features; the family check finds a planted cell and not noise; the decision needs every condition.

## 7. Log
### 2026-12-27 - first start failed at reading the panel (the stores are in the main checkout); path fixed, nothing was computed
### 2026-12-27 - result (`CRASH_HOLD.json`): all five conditions hold
55 crashes (2020: 13, 2021: 29, 2022: 10, 2023: 3) in 25 months, 97 coins each. Net of costs, % of an event, 80% intervals.

| exit | net | won | excess over ordinary moments of the month | 2020 / 21 / 22 / 23 |
|---|---|---|---|---|
| 24 h | +3.73 [+2.19, +5.27] | 75% | +4.17 | +1.09 / +6.00 / +1.05 / +2.25 |
| **B, 9.3 days** | +6.40 [+1.80, +11.36] | 64% | +5.43 [+3.56, +7.42] | +4.08 / +11.15 / **-3.08** / +2.20 |
| wide 8 ATR | +37.7 [+7.4, +71.9] | 56% | +6.9 (ordinary +30.8) | +38 / +57 / -9 / +3 |

B minus 24 h +2.67 pp [-0.86, +6.56], p 0.83; without the two best events +4.93. Verdict of section 4: HOLD_WORTH.

**Checks made after the result (exploratory), because ordinary moments of the same month may lie just before the crash and look too bad:**
- against purchases of the same coins 2-14 days after the crash: 24 h +3.46 pp [+1.99, +4.82], p 0.999, positive in all four years; B +3.63 [+1.61, +5.69], but -0.96 in 2022 and +0.20 in 2023;
- against random moments within 90 days: 24 h +3.51 [+2.16, +4.89], all four years; **B +2.24 [-1.63, +6.54], p 0.77**, below the level;
- **without 2021:** 24 h +1.21 [+0.13, +2.42], p 0.93; B +1.11 [-2.32, +4.76], p 0.67; B minus 24 h -0.1, p 0.49. The gain of holding is the bull market of 2021, not the crash.
- Early purchases of a multi-day rise: 6.8% after a crash, 10.6% at ordinary moments. A crash marks a rebound, not the start of a trend.

**Which coins (24 cells, one family):** three pass. **The third that fell most: +1.36 pp at 24 h (t 2.9, above 99%)** and +1.03 with B (88%); the least traded third +2.01 with B (81%, borderline).
The most fallen third with the 24 h exit: net **+5.09% [+3.25, +6.93], 75% of the events won, positive every year (+2.73 / +7.62 / +1.51 / +2.87)** and better than the whole basket in every year. (Whole basket +3.73.)
- **Weak points:** the third was chosen on these events; three quarters of the money is 2021; the cost of 0.30% is optimistic in a panic, and the most fallen coins have the widest spread; 5 to 30 events a year, at uneven times; the worst events lose 20-27% in a day (2021-05-19, 2022-05-10).
- **Next (operator's decision):** one look at 2024-25 at the frozen pair: the most fallen third, 24 h; beside it the basket with exit B.

## 8. The one look at 2024-25 (operator, 2026-12-27: «Да, открыть»), written before the run
- **Frozen:** crash rule unchanged, events 2024-01-01..2025-12-31, the third of the coins with the largest fall in the 4 h before the purchase, sold after 24 h, cost 0.30%. One run; the result file blocks a second one.
- **Already known:** the whole basket for 24 h earned +5.65% an event in 2023-25 (17 events, 3 of them in 2023, 2025 about +14). So a positive basket is not news; the news are the third and the later purchases as a control.
- **SIGNAL passes** if all hold for the third: net > 0 in 80% of draws of months; excess over the same coins of the basket bought 2, 4, 7, 10 and 14 days later > 0 in 80%; net > 0 without the best event; net > 0 with a cost of 1.0% instead of 0.30%.
- **THIRD passes** if the third minus the whole basket is > 0 in 80% of draws. If only SIGNAL passes, the basket is taken, not the third.
- Fewer than 8 events -> TOO_FEW. Beside it, without any decision: exit B, every event.
- **Power:** about 14 events in fewer months, so a pass is a permission for trial messages, not a proof; live money is a different gate.

### 2026-12-27 - result of the look (`CRASH_HOLD_LOOK.json`, code c501550): SIGNAL passed, THIRD passed on paper only
14 events in 11 months (2024: 11, 2025: 3). % of an event after costs, 80% intervals.

| | mean | 80% interval | p | median | won |
|---|---|---|---|---|---|
| most fallen third, 24 h | +8.60 | [+2.89, +15.14] | 0.998 | +1.5 | 64% |
| whole basket, 24 h | +6.45 | [+3.02, +10.40] | 1.00 | +2.4 | 64% |
| the third minus later purchases of the same coins (+0.09) | +8.51 | [+2.71, +15.03] | 0.996 | | |
| the third minus the basket | +2.15 | [-0.28, +4.99] | 0.81 | | 7 of 14 |
| basket with exit B (no decision) | +7.61 | [+2.55, +13.39] | 0.98 | | |

- Without the best event (2025-10-10: the third +72%, the basket +42%): the third +3.69, the basket +3.70. Cost of 1.0% instead of 0.30%: +7.83. **All conditions of SIGNAL hold.**
- **The third beats the basket only because of 2025-10-10; without it the difference is -0.01 pp.** THIRD passes its written rule, but the choice of coins is not supported. The simpler whole basket is taken.
- **Practical checks (exploratory, after the look), whole basket of the bot's 93 coins, 24 h after the purchase:**

| purchase after the message | 2020-23, 55 events | 2024-25, 14 events | 2024-25 without the best |
|---|---|---|---|
| at once | +3.47 [+2.15, +4.78] | +5.84 [+2.71, +9.51] | +3.37 |
| 15 min | +2.82 | +3.52 [+2.17, +4.85] | +2.64 |
| 60 min | +2.39 [+1.37, +3.36] | +3.34 [+1.66, +5.12] | +2.39 |
| 120 min | +2.02 | +2.20 | +1.40 (p 0.76) |

- On the way the basket falls 8-9% below the purchase on average (mean of the coins' lowest prices); the worst events ended at -22% (2020-23) and -4..-11% (2024-25).
- **Limits:** the basket for 2023-25 was known before, so only the control, the 93 coins and the delay are new; 14 events; a rebound of a day, not a multi-day trend; at a price of panic real fills are worse. The strict money level is a different gate: CAP-SHADOW goes on.
- The live record had two defects, repaired the same day (`cap-shadow-1104-spec.md`): its first live event of 2026-12-04 is +0.13%, not -50%.
- **Next (operator's decision):** a message of the bot marked "trial" at a market-wide crash.
