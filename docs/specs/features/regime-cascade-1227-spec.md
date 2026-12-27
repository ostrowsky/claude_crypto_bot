# A cascade "market regime -> its own model" (2026-12-27)

- **Status:** registered before the calculation. Offline research in `trader/regime_cascade.py`; nothing in the bot changes. **Operator, 2026-12-27:** «ты можешь найти эффективные модели для различных режимов рынка? тогда каскад выглядел бы как классификатор текущего режима рынка и выбор подходящей для него модели».
- **Level:** trial, 80%. **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12.
- **Known before, disclosed:** 2018-23 were used many times; the map of single features (`predictability-map-1227-spec.md`) found 5 weak places without regimes; WHEN to enter by breadth, volatility, spread and BTC (`market-open-1226-spec.md`) passed only thanks to 2021 and is not judged again. New here: whether the regime changes WHICH coins to take. 2024-26 are not opened.
- One regime specialist already works: the crash rebound (`crash-hold-1227-spec.md`), live as a trial message.

## 1. Regime, known at 00 UTC of the day
From the average daily log return of all coins with turnover >= 1 M USDT (at least 20): its sum over 30 days above or below zero; its volatility over 30 days above or below the median of all earlier days (at least 100). Four regimes: calm fall, stormy fall, calm rise, stormy rise. Two switches, both fixed in advance; nothing is tuned.

## 2. Models
Data and features of the map: a row a coin a day, 13 features turned into the coin's rank of the day, and the squares of the ranks (the middle groups mattered). Target: return over 7 days minus the mean of the day's coins, clipped at +-30 pp. Ridge regression. Purchase: the fifth of the coins with the highest forecast, equal parts, 7 days, cost 0.30%.
- **Cascade:** a separate model for each regime. A regime with fewer than 60 training days uses the single model.
- **Single model:** the same without regimes.
Tested on 2020, 2021, 2022, 2023, each year trained only on days that ended before it.

## 3. Decision
- **A. The cascade chooses coins:** mean advantage over the coins of the day > 0 in 80% of the draws by 3-month blocks, above at least 80% of 50 fair histories (worlds 1001-1050), positive in at least 3 of 4 years, larger than the cost of 0.30%.
- **B. Regimes help:** cascade minus single model > 0 in 80% of the draws, and the difference is above 80% of 100 cascades whose calendar of regimes is shifted by a random 60+ days.
- Both -> ask for one look at 2024-25. A without B -> the single model is the candidate and regimes are dropped. Otherwise closed for these features, regimes and years.

## 4. Printed, decides nothing
- **Does a strength of a regime repeat?** 13 x 5 cells at 7 days in each regime: rank correlation of 2018-20 with 2021-23, against the fair histories; the best cell of every regime in 2018-20 and what it gave in 2021-23.
- **What the classifier would have to know:** the return of all coins over the next 7 days by regime and year; the share of weeks with a rise after each regime; the same purchases if the sign of the next 7 days were known, and the share of right calls at which a yes/no classifier breaks even after costs.

## 5. Tests before the code (`trader/test_regime_cascade.py`)
The regime does not change when later prices change; the training days end before the year; a planted link that turns its sign with the regime is found by the cascade and not by the single model, and B sees it; noise gives nothing; a rare regime uses the single model; the break-even share equals the hand value.

## 6. Log
### 2026-12-27 - amended before the first real result
The first run, on a fair history, stopped: 2018 has no day with 20 coins above 1 M USDT, and stops of the whole exchange cut every coin at once, so a third of the days of 2020-21 had no 30-day turnover and the regime was unknown for most of the training days.
A break of at most 3 days no longer starts a new series (the jump over a break gets a random sign in a fair history), and the stretches between two close stops, which the map left out, are read from the archive. Test years 2020-23 instead of 2019-23, positive in at least 3 of 4. Nothing real was looked at.
