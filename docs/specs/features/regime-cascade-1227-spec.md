# A cascade "market regime -> its own model" (2026-12-27)

- **Status:** done 2026-12-27: regimes do not help (B failed); the single model chooses coins better than the average (A holds). Look at 2024-25: NOT_PASSED, the advantage repeated, the money did not (section 8). Offline research in `trader/regime_cascade.py`; nothing in the bot changes. **Operator, 2026-12-27:** «ты можешь найти эффективные модели для различных режимов рынка? тогда каскад выглядел бы как классификатор текущего режима рынка и выбор подходящей для него модели».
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
### 2026-12-27 - result (code e3a7078, `REGIME_CASCADE.json`): SINGLE_MODEL
1 454 test days 2020-23, up to 274 coins a day. % over 7 days, 80% intervals.

| | advantage over the coins of the day | 2020 / 21 / 22 / 23 | above fair histories |
|---|---|---|---|
| cascade, a model for each regime | +0.61 [+0.33, +0.89] | -0.02 +1.39 +0.86 +0.18 | 50 of 50 |
| single model without regimes | +0.54 [+0.32, +0.78] | +0.21 +1.13 +0.67 +0.15 | 50 of 50 |
| cascade minus single | +0.06 [-0.15, +0.28], p 0.66 | -0.23 +0.27 +0.19 +0.03 | 88% of the shifted calendars |

- **A holds, B fails (0.66 against 0.80).** The regime does not change which coins to take: the strengths of a regime hardly repeat, rank correlation of 2019-20 with 2021-23 is 0.09 (84% of the fair histories are below).
  The best cell of a regime then failed in three of four: calm fall +2.53 -> -0.03, stormy fall +1.67 -> -0.39, calm rise +1.97 -> -0.75, stormy rise +2.31 -> +1.65 (coins at their 90-day high).
- **The classifier would have to know the sign of the market, and these regimes do not:** the next 7 days of all coins after a stormy rise +11.5% in 2021 and -6.0% in 2022, after a calm fall +6.7% in 2020 and -8.7% in 2021. A yes/no classifier breaks even at 42% right calls only because the coins rose on average (57% of the weeks); in 2022 every regime lost.
- Net of the cascade +2.18 a week [+0.68, +3.80] is mostly the market (all coins +1.57), 2022 -1.65.

**The single model, exploratory, the same days, 20 fair histories:**

| purchase | advantage | years | above fair | without the 5 best coins |
|---|---|---|---|---|
| all coins, best fifth | +0.54 [+0.32, +0.78] | +0.21 +1.13 +0.67 +0.15 | 20 of 20 | +0.44 |
| all coins, best 5 | +0.67 [+0.18, +1.19] | +0.36 +2.29 +0.38 -0.37 | 20 of 20 | +0.12 |
| the bot's 93 coins, best 10 | +0.49 [+0.18, +0.81] | +0.29 +0.81 +0.73 +0.06 | 20 of 20 | +0.14 |
| the bot's 93 coins, best 3 | +0.38 [-0.23, +1.04] | -0.61 +1.83 +0.45 -0.52 | 18 of 20 | -0.40 |

- It works by avoiding the edges: largest weights against bursts of turnover, extreme one-day moves and the extremes of volatility. It helps a basket of ten and more coins, not a single signal.
- **Weakness:** small, fading (2023 +0.06..+0.18), and compared with coins that are also bought and sold every week; against a basket simply held, 0.30% of cost a week remains to be covered.
- **Next (operator's decision):** one look at 2024-25 for the single model, the best 10 of the bot's 93 coins, conditions fixed before the opening. Regimes are not re-tested on these features and years.

## 7. One look at 2024-25 for the single model (operator, 2026-12-27: «Да, открыть»), registered before the opening
- **Fixed:** the single model exactly as in section 2; the coins are the bot's 93 that pass the turnover limit that day, at least 20; every day the 10 with the highest forecast, equal parts, 7 days, cost 0.30%. 2024 is judged by the model trained before 2024, 2025 by the model trained before 2025. Purchases 2024-01-01..2025-12-24. Nothing of 2026 is read.
- **TRIAL passes when all hold:** advantage over the day's coins of the list > 0 in 80% of the draws by 3-month blocks; above at least 80% of 50 fair histories (worlds 1001-1050); positive in both years; net after costs > 0; still > 0 without the 5 coins that gave most.
- **PAYS when also:** advantage minus the cost of the coins that really change from week to week (0.30% x share replaced after 7 days) > 0 on average. The basket it is compared with is simply held and pays nothing.
- TRIAL and PAYS -> a rating of the coins may be offered to the operator as a trial message. TRIAL without PAYS -> only as a note next to other signals. Not TRIAL -> closed for these features and years.
- **Disclosed:** the choice "10 of the 93" was made on 2020-23, where it gave +0.49 and only +0.06 in 2023; at the size of 2023 the look will most likely fail. The list is today's, so its coins survived; the comparison is inside the same list. 2024-25 were used by other rules of this project (crash rebound, P6, trend picker), not by this model.
- **Tests:** the look trains only before the judged year; nothing after its end is read; replaced share equals the hand value; a second look is refused.

## 8. Result of the look (2026-12-27, code 5acb9eb, `COIN_MODEL_LOOK.json`): NOT_PASSED
724 days, 87 coins of the list a day, best 10, 7 days, 80% intervals.

| condition | value | |
|---|---|---|
| advantage over the day's coins | +0.34 pp [+0.07, +0.61], p 0.95 | holds |
| above fair histories | 98% (typical fair history +0.02) | holds |
| both years | 2024 +0.49, 2025 +0.19 | holds |
| without the 5 best coins | +0.04 | holds, barely |
| net after 0.30% | **-0.15% a week** [-1.61, +1.37]; 2024 +1.65, 2025 -1.98 | **fails** |

- **The only failed condition is money.** All coins of the list gave -0.19% a week; an advantage of 0.34 does not cover that and the cost. The rule is not relaxed after the fact.
- The ability to rank coins did repeat out of sample, about two thirds of its size on 2020-23, and is still shrinking. 59% of the coins are replaced every week; after the cost of the replaced ones +0.17 pp is left against a basket simply held.
- It is a relative rating. It says which coins are less bad, not when to buy; days ahead of the average 51%. No message is offered. Closed as a purchase rule for these features and years.
