# Where is anything predictable at all? Own research line, step 1 (2026-12-27)

- **Status:** pre-registered, not run. Offline research in `trader/predict_map.py`; nothing in the bot changes. **Operator, 2026-12-27:** «развивай собственную ветку исследований».
- **Why:** rules were tried one at a time, each with its own exit, and the operator called it a random walk. This step looks for the PLACE first: which feature, which horizon, coins or market. A signal is built only where something is found.
- **Level:** trial, 80%, but over the whole family of looks at once. **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Known before, disclosed:** past-return extremes lost to random coins in 2023-25 (XSMOM, S1); the entry model with 30 price features gave +0.25 pp, not shown; low-turnover coins +0.85 pp over the rest but not over the market; holding with a wide trail beat 20 of 20 fair histories.
  These years (2018-23) were used many times; 2024-26 are not opened.

## 1. Map
Pairs of the 15m archive incl. delisted, one row a coin a day at 00 UTC, 2018-2023, turnover of the last 30 days >= 1 M USDT a day, at least 20 coins a day.
- **Features (13), known at that moment:** return over 1, 3, 7, 14, 30, 60, 120 days; daily volatility of 30 days; turnover of 30 days; turnover of 7 days over 30; distance from the 90-day high; distance from the 90-day low; days since listing in the archive.
- **Horizons (5):** 1, 3, 7, 14, 30 days, buy at the open, sell at the open; a coin that stops trading is sold at its last price.
- **Cells:** five equal groups of the day by the feature, 13 x 5 x 5 = 325. Value = mean over days of (group return minus the return of all coins of that day). Its t uses months as clusters.
- **Control of all looks at once:** the largest t of the 325 cells on each of 100 fair histories (`fair_game`, worlds 1001-1100: real sizes, turnover, volatility and listing dates, random signs).

## 2. Decision
A cell is a **place** if its t is above the largest t of at least 80 of 100 fair histories (one-sided, long only), its excess has the same sign in at least 4 of the 5 years 2019-23, and the excess is above the cost of 0.30%.
- No place -> daily price and turnover data hold no usable coin choice at 1-30 days; this whole class is closed and the next step must bring other information or trade the market, not coins.
- A place -> one signal is built from it with at most 2 entries a day (its own spec), before any look at 2024-25.
Negative cells (what to avoid) are printed the same way, but cannot start a signal.

## 3. Market or coins
The wide hold (`wide_hold.world`) on two kinds of half-random histories, 10 each: 2001-2010 real market part and random own part of every coin; 3001-3010 random market part and real own part. Compared with its known values: real +2.26 pp minus the market, both parts random -1.16..+0.52.
The part whose histories stay above the largest fully random value in at least 8 of 10 cases carries the persistence. Descriptive, decides nothing by itself.

## 4. Tests before the code (`trader/test_predict_map.py`)
Features of a day do not change when later prices change; the horizon sells at the last price of a dead coin; group values of a day add up to zero; a planted link is found and noise is not; clustered t equals the hand value; the two half-random histories keep the part they promise.

## 5. Log
### 2026-12-27 — first start stopped before the real map was printed
The largest t of the fair histories was 1.45 on average, too small for 325 cells. Cause: a coin with a break in trading was one column, and its random history restarts at the real price, a "return" of millions of percent.
Reproduced by a test, fixed: every unbroken stretch is its own column (its age counts from its first day). Nothing real was looked at; no condition changed.
