# On which days is it worth entering at all? (2026-12-26)

- **Status:** done on 2019-23: PASSED by the registered rule, a look at 2024-25 is NOT recommended (all of it is 2021). Offline research in `trader/market_open.py`; nothing in the bot changes. **Operator, 2026-12-26:** «Да, проверить» (days, on data before 2024).
- **Why:** filters that choose the coin lose to shuffled histories (`alert-cascade-1226-spec.md`), while an ordinary entry with the patient exit earned +1.95% on real bars of 2020-23 and +0.75..+1.02% on shuffled ones.
  The operator accepts days with 0 signals. So the question is WHEN, not which coin.
- **Level:** trial, 80% (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Relatives, disclosed:** the share of coins above their 25-day average and BTC's trend were filters in `rules-revision-1225-spec.md`, but judged against other coins at the same bar, which cannot see WHEN. TM timed BTC/ETH
  holding (rejected). The pause of `impulse_speed` in the bot uses its own past results.

## 1. Data and measure
All pairs of the 15m archive incl. delisted, 4h bars, 2017-11 .. 2023-12; **2024-26 not used**. Ordinary entries: every 11th bar of a pair, first one fixed by a hash, fill at the open, exit `p6_depth.exit_b`, cost 0.30%.
A day's result = mean net of the entries of that UTC day (at least 5); all days weigh the same.

## 2. Decision
- **State, four features, known at the close of the previous day:** share of coins above their 25-day average; median daily volatility; spread of the 7-day returns between coins (quarter range); BTC's 30-day return.
- **Model:** ridge regression on standardised features (penalty 0.1 per day), target = the day's result with every trade cut to +-30%. One model a year for 2019..2023, on days that end 120 days before the year.
- **Open** = forecast above the median forecast of its own training days. One threshold, nothing tuned.

## 3. Judgement, 2019-2023
Difference D = mean result of open days minus closed days, uncut. **Passes only if all hold:**
1. D > 0 in at least 80% of 20 000 draws of months (blocks of 3 months, circular), and the mean result of open days > 0;
2. D above at least 80% of 20 shuffled histories (the whole pipeline; same order for all coins inside 60-day blocks);
3. D above at least 80% of all circular shifts of the open/closed calendar by 30 days or more: real results, same runs of days, wrong time.
Passed -> one look at 2024-25, the operator's call. Failed -> this state and model are closed on 2019-23.
Reported beside it: years, share of open days, each feature alone by its correlation with the result, P6 signals on open and closed days, the smallest D that this test could show (80% power).

## 4. Tests before the code (`trader/test_market_open.py`)
State of a day uses only earlier bars; training days end 120 days before the year; the model finds a planted link and none in noise; shifts keep the runs; the verdict needs all three conditions.

## 5. Log
### 2026-12-26 — first start crashed before any result
The hash of a pair name did not fit into int64. Reproduced by a test, fixed; no rule changed.

### 2026-12-26 — result on 2019-2023 (code a2b24a6, `MARKET_OPEN.json`): PASSED by the registered rule
1 826 days, open on 45%, 94 switches. Open days +3.64% a trade, closed +1.45%, **D +2.20 pp, 80% interval [-0.52, 4.91], 95% [-1.74, 6.52], p 0.84**; above 18 of 20 shuffled histories; above 87% of the shifted calendars.
P6 signals: +3.39% on open days (4 879), +1.04% on closed ones (7 560). The smallest D this test shows reliably is 3.6 pp.

| | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|
| open days | 28% | 48% | 89% | 16% | 43% |
| D, pp | -3.73 | +0.49 | +0.27 | -1.34 | +1.76 |
| net on open days | -2.56% | +4.54% | +6.47% | -1.67% | +2.85% |

**Exploratory, after the verdict: the whole advantage is the year 2021.** Without 2021 D is +0.52 [-1.63, 2.46]; without January-March 2021 -0.12 [-2.14, 1.78]; with every year's own mean taken out -0.29 [-2.82, 2.32], above
43% of the shifted calendars. The model was open on 89% of the days of the best year and closed on most days of the worst; inside a year it does not tell good days from bad ones. In 2019 and 2022 its open days lost money.
- **Look at 2024-25: possible by the rule, not recommended.** Two years hold about two market regimes: if D is really +2.2 pp the look passes condition 1 in 43% of cases, if it is zero in 20%. The answer would say little either way.
- **Lesson:** a rule about WHEN must also show the advantage inside years. Shuffled histories and shifted calendars do not catch one lucky regime.
- Do not re-test other features, thresholds or penalties of this state on 2019-23.
