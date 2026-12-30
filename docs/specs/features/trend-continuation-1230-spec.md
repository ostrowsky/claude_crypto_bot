# Buying a trend that already runs, after a pullback (2026-12-30)

- **Status: NOT_PASSED (2026-12-30).** Registered before the first run. Offline research in `trader/trend_continuation.py`; nothing in the bot changes. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2026-12-30:** «Да, проверить», after the STRK chart: +100% from 12-13 to 12-30 while the median of the 93 coins lost 17% since 12-01; START never scored it above 0.083 (floor 0.359), because it is trained on the first third of a rise.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** the bench of `championship-1228-spec.md`: every pair of the archive incl. delisted, 4h bars, 93 core coins and others at >= 1 M USDT a day, purchase at the next open, cost 0.30%. **Choice on 2020-21, one check on 2022-23. 2024-26 is not read.** It is the maximum period of the bench, so the maximum-period backtest is this one.
- **Disclosed:** the idea comes from one rise of December 2026, outside these years. 2020-23 served many other tests. Near relatives failed: a breakout after a correction -0.81 pp against ordinary bars, repeated purchase after a false exit -0.68, momentum by past return worse than random. New here: strength over weeks against all coins together with a higher low, bought below the old peak.

## Rule (known at the close of bar j)
1. **Strong:** the return of the last L days is in the top share Q of all eligible coins of the bar.
2. **A leg and a pullback:** in the last 180 closes before j the peak H stands at least 20% above the lowest close before it (L0); after H the lowest close (L1) gave back at least a quarter of the leg (in logs) and stayed above L0; the close of j is still below H.
3. **The turn:** the close of j is above the n closes before it, and the bar before did not already meet the whole rule.

Grid: L 14 / 30 days, Q 10 / 20%, n 6 / 12 bars, exit B (live) / bare 8 ATR = 16 candidates. A coin is not bought again while the same candidate holds it.

## Measure
Excess = net of the trade minus the mean of all eligible coins of the same bar, bought and sold at the same moments at the same cost. Intervals: 20 000 draws of whole months. All signals of a bar stay together.

## Choice on 2020-21
Qualifies: at least 50 signals in each year, net > 0, excess > 0 in both years, P(excess > 0) >= 80%. Of these the one with the largest lower 80% bound. None: NO_RULE and 2022-23 stays closed.

## Check on 2022-23 (once, the chosen candidate only)
PASSED needs all: P(excess > 0) >= 80%; excess > 0 in both years; net > 0; excess above the same candidate in at least 4 of 5 fair histories (1001-1005).
Described beside it, no decision: the strong coins of the same bars without conditions 2-3 (what the pullback adds to strength), excess without the best 1%, share of purchases in the first third of a rise, median, won, signals a day, START + B on the same years, share of signals START also gave within 3 days.
A pass = a proposal of one look at 2024-26, the operator's decision. A failure closes these 16 candidates on 2020-23.

## Tests before the code (`trader/test_trend_continuation.py`)
A hand-made path fires at the turn and not before; a lower low, a shallow pullback, a new high and a small leg do not fire; the future does not change a signal; a gap or another series inside the window gives nothing; the top share counts eligible coins only; the choice needs every condition; the check cannot run without a choice.

## Log
**2026-12-30, single run (code f0da715, clean).** Result in `docs/audit/results/TREND_CONTINUATION.json`.

Choice on 2020-21: `L14_Q20_n6|X8` (14 days, top 20%, close above 6 bars, bare 8 ATR). 1 051 trades, +8.34 pp over the coins of the same bar [+3.12, +14.29] (80%), 2020 +20.3, 2021 +4.2, net +37%, median -9.8%, without the best 1% -1.09. All eight candidates with exit B were negative (-0.6..-1.9 pp).

| Check on 2022-23 | trades | excess, pp | 80% | net | 2022 / 2023 |
|---|---|---|---|---|---|
| **chosen** | 2 310 | -0.40 | [-1.43, +0.76] | -0.57% | -1.71 / +0.82 |
| strong coins of the same bars, no pullback | 4 485 | -1.65 | [-2.15, -1.14] | -2.60% | -2.74 / -0.34 |
| START + B, same years | 2 399 | +1.65 | [+1.10, +2.19] | +2.75% | +2.22 / +0.58 |

- **All four conditions fail:** P 30%; 2022 negative; net negative; above 3 of 5 fair histories (+0.72, -0.42, +0.57, -0.45, -1.14).
- Early share 9.1% against 8.8% for all coins of those bars; 27% won; without the best 1% -2.90 pp. 7% of the signals had a START signal within 3 days: it is another set of trades, but not a better one.
- The pullback with a higher low is better than strength alone by about 1.25 pp (no interval), still below ordinary coins.
- Trades bought late in 2021 (up to 90 days) end in 2022, so the choice saw a little of the check window; this could only help the candidate.
- STRK of December 2026 is one case that such a rule would often not repeat. These 16 candidates are closed on 2020-23; 2024-26 not opened.
