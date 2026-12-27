# The quiet riser: a signal from the predictability map. Own line, step 2 (2026-12-27)

- **Status:** done 2026-12-27, NOT_PASSED; closed, 2024-25 not opened. Offline research in `trader/quiet_riser.py`; nothing in the bot changes. **Operator, 2026-12-27:** «развивай собственную ветку исследований».
- **Why:** the map (`predictability-map-1227-spec.md`) found two places: moderate risers of yesterday and moderate laggards of 60 days. Together they describe a coin that lagged for two months and starts to rise without a jump, which is the operator's "start of a multi-day trend".
- **Level:** trial, 80%. **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-06, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Disclosed:** the places were chosen on these same years, so a pass here is NOT evidence; it only allows asking the operator for one look at 2024-25. A failure here is final for this signal.

## 1. Rule, nothing tuned
At 00 UTC, coins with 30-day turnover >= 1 M USDT a day: yesterday's return in the 4th fifth of the day AND 60-day return in the 2nd fifth. At most 2 coins a day, chosen at random among them (100 books), one position a coin, 20 positions, exit B, cost 0.30%.

## 2. Judgement, 2019-2023
Money = net of a trade minus the mean net of all coins of that day with the same exit. All must hold to ask for the look:
1. money > 0 in at least 80% of 20 000 draws of months; net > 0;
2. money above at least 16 of 20 fair histories (whole pipeline, worlds 1001-1020);
3. money > 0 in at least 4 of 5 years and > 0 without the best 2% of trades (the same cut on the coins of the day);
4. the median book grows more than at least 80% of 100 books of random coins bought on the same days.
Reported beside it: each place alone, signals a day, early share against the coins of the day, fall, days held.

## 3. The bot, descriptive
The strongest line of the map says that the highest risers of 24 h fall behind. The bot's real signals since 2026-03 split by the fifth of the coin's 24-hour return among the watchlist at the last 4h bar before the signal:
number, net with the bot's own exit, money with exit B against ordinary coins of the same bar. Decides nothing: 2026 was used many times.

## 4. Tests before the code (`trader/test_quiet_riser.py`)
The fifth of a coin is counted among all liquid coins of the day; the rule needs both; a day with few coins gives no signal; the cut without the best takes the same share of both sides; the answer needs every condition.

## 5. Log
### 2026-12-27 - result (code 380333a, `QUIET_RISER.json`, `QUIET_RISER_BOT.json`): NOT_PASSED, by one condition of six
The first start was cut by a 400-second limit at history 11 of 20, before anything real was printed; it was started again unchanged.

| condition | value | holds |
|---|---|---|
| money > 0 in 80% of draws, net > 0 | +0.29 pp [+0.04, +0.53] (80%), p 0.93; net +1.12% | yes |
| above 16 of 20 fair histories | 19 | yes |
| money > 0 in 4 of 5 years | **3: -0.44, -0.63, +1.30, +0.39, +0.10** | **no** |
| money without the best 2% | +0.21 pp (net -0.14%) | yes |
| growth above 80% of random books | 82%: x1.85 against x1.40 | yes, barely |

- 0.94 signals a day, 34% of the trades win, median trade -4.7%, 7.5 days held, early share 10.6% against 9.8% for the coins of the day: it does not find the start of a trend.
- **An equal basket of all coins with the same invested share (37%), before costs, grew x4.6 with a smaller fall (38% against 50%).** The signal is better than random coins, not better than owning the market.
- Alone: moderate laggard +0.41 pp, moderate riser +0.11, highest riser -0.49. The best of these was seen here, on the same years, so it is not a new candidate.
- The condition is not relaxed and the look at 2024-25 is not asked for.

**The bot's 7 072 signals by the coin's 24-hour return, descriptive.** Highest fifth: 39% of the signals, -0.83 pp [-1.24, -0.40] with exit B against ordinary coins of the same bar; 4th fifth +0.34 [-0.09, +0.72]; the others -0.29..-1.16.
The strongest line of the map (2018-23) repeats on the bot's 2026 signals. With the bot's own exit the fifths are alike (-0.38..-0.48% a trade), so removing the highest risers alone does not make the bot profitable.
