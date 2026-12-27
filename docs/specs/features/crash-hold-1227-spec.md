# Buying after a market-wide crash and holding to the end of the rise (2026-12-27)

- **Status:** pre-registered, not run. Offline research in `trader/crash_hold.py`; no order, nothing in the bot or in CAP-SHADOW changes. **Operator, 2026-12-27:** «Да, проверить» (hold to the end of the trend after a crash, and which coins recover better).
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
