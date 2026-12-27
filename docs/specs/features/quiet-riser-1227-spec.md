# The quiet riser: a signal from the predictability map. Own line, step 2 (2026-12-27)

- **Status:** pre-registered, not run. Offline research in `trader/quiet_riser.py`; nothing in the bot changes. **Operator, 2026-12-27:** «развивай собственную ветку исследований».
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
