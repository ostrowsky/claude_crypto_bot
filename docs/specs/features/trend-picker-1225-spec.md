# Trend picker: 0-2 signals a day at the start of multi-day uptrends (2026-12-25)

- **Status:** pre-registered. Offline research in `trader/trend_picker.py`; nothing in the bot changes.
- **Operator, 2026-12-25:** «мне нужно, чтобы бот давал в день 1-2 сигнала (или 0 если их нет) но ловил тренд в самом начале и выходил перед разворотом вниз»; «многодневные тренды даже интереснее
  роста внутри дня». The second stage of the 5m scan is put off: minutes do not matter for trends of days.
- **Level:** trial signal, 80% (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.

## 1. What is new
Single price rules were closed one by one. Here one model ranks all coins at the same moment, and only the best 0-2 a day become signals. Known relatives, disclosed: DIR (direction model, 17 features, 1-day
horizon, top 10% of all periods: rejected on train), the trend-start detector (1h, 419 days: tells which coin, not when), GPT's D score (closed). None used the trend's first third or the
patient exit as the target, or a cap of 2 a day.

## 2. Data
The bot's 93 coins, 4h bars from the 15m archive, 2017-11 .. 2025-12. Gaps up to 12 bars are filled flat, longer ones cut the series. Coins of today's list survived: absolute results of early years are
too good; the control uses the same coins at the same moment. **2026 is not opened** and stays for a confirmation.

## 3. Signal
- **Moment:** the close of every 4h bar; fill at the next open. **Exit:** `p6_depth.exit_b`. Cost 0.30%. One position per coin.
- **Features (prices and volume, closed bars only):** place above the causal swing low and its age, fall from the 20- and 60-day high, returns of 1/3/7/14/30 days, all in units of the coin's daily
  volatility; volatility; ATR against volatility; volume of 1 and 3 days against 20 days; distance to the averages of 7/25/99 days; range of 5 against 20 days; share of rising bars; share of coins above their
  25-day average; the market's median return of 1 and 7 days and the coin minus it; BTC's returns of 1/7/30 days.
- **Model:** CatBoost, 300 trees, depth 4, step 0.05, seed 42 (the bot's settings). One model a year, trained on all earlier rows that end 120 days before the year; training uses every third bar.
- **Two targets, two arms:** `START` = the entry lies in the first third of a multi-day uptrend (`p6_core.grade`); `MONEY` = net result of the trade, cut to [-30%, +30%], minus the mean of all coins
  entered at the same bar.
- **Choice of signals, causal:** the floor is the score that on the previous 90 days 1.5 coin-days a day reached (best score of a coin in a day). At each bar, coins at or above the floor, best first, not in
  position, at most 2 signals a UTC day.

## 4. Judgement
For every signal the control is the mean of all coins that could be entered at the same bar, with the same exit. Difference in (a) **early** — share of entries in the first third of an uptrend, (b) **money** — net
result. Bootstrap by month, 20 000 draws; p = share of draws above zero.
- **Choice window 2020-2023:** an arm qualifies with p(early) >= 0.80, p(money) >= 0.80 and mean net > 0. The arm with the larger money difference wins. None -> STOP, 2024-25 is not opened.
- **Look 2024-2025, once, k = 1:** the same three conditions -> **TRIAL** (next: one look at 2026, then a trial in the bot by the operator's decision); otherwise **NOT_PASSED**.
- Reported beside it: signals a day, days without a signal, share of full cycles (sold within a day of the peak), share won, days held, years, how many uptrends had a signal in their first third. The same
  pipeline on two shuffled histories of the choice window shows how much of "early" is geometry.

## 5. Tests before the code (`trader/test_trend_picker.py`)
Gap rule; features and scores do not change when later bars change; the target of a bar belongs to the next open; training rows end 120 days before the year; the floor uses only earlier days; cap, order, no second entry
while in position; the control and the difference; the verdict; the look needs a winner, a clean tree, and opens once.

## 6. Log
### 2026-12-25 — code, before any result
`trader/trend_picker.py`, 13 tests. Details the text left open: trades still open at the end of a window are marked at its last close; age is the logarithm of bars since the low; scores of the 90 days before a year
come from that year's model, whose training ended 120 days before the year, so the floor is out of sample too.

### 2026-12-25 — choice on 2020-2023: START wins
`TREND_PICKER_CHOOSE.json`, code 563ca12. Differences are against the mean of all coins at the same bar.

| arm | signals (a day) | early | minus control [80%] | net | minus control [80%] | p early / money |
|---|---|---|---|---|---|---|
| **START** | 663 (0.45) | 22.0% | **+8.5 pp [6.8, 10.3]** | +2.72% | **+1.21 pp [0.52, 1.88]** | 1.00 / 0.985 |
| MONEY | 733 (0.50) | 8.3% | -3.6 pp | +5.28% | +1.76 pp [1.03, 2.53] | 0.00 / 0.999 |

START is ahead of the control in both measures in each of the four years. MONEY earns more but buys rises that are already under way, so it does not do what it is asked for.

### 2026-12-25 — shuffled histories, written before the look
`TREND_PICKER_NULL.json`, the whole pipeline on two shuffled histories of the choice window.

| START, minus control | real | shuffled 1 | shuffled 2 |
|---|---|---|---|
| early | +8.5 pp | +12.9 | +12.4 |
| money | +1.21 pp | +0.43 | +0.25 |

**The early advantage is geometry:** the model picks coins low above their last low, and there an entry is "early" more often on any path. It is no evidence of prediction, so condition (a) of section 4 is weaker than
intended. Money is ahead of both shuffled histories. MONEY earns +2.3 and +3.3 pp on shuffled histories against +1.76 on the real one: its advantage is coin volatility and drift, not timing.
**Added before the look, stricter only:** the registered verdict stays as it is, but a trial in the bot is recommended only if the money difference on 2024-25 is also above **all five** shuffled
histories of the same window (`null3` .. `null7`, models trained on the shuffled past).

### 2026-12-25 — the single look, 2024-2025: TRIAL by the registered rule, **not recommended** by the stricter one
Code 7c2a755, `TREND_PICKER_LOOK.json`, `TREND_PICKER_NULL3..7.json`.

| START | n | early minus control | money minus control [80%] | net |
|---|---|---|---|---|
| **2024-25, real** | 254 (0.35 a day, none on 79% of days) | +10.5 pp | **+0.86 pp [-0.08, 1.84]**, p 0.88 | +0.84% |
| shuffled 3 | 310 | +16.4 | +1.03 | +3.66% |
| shuffled 4 | 234 | +11.1 | +0.93 | -0.24% |
| shuffled 5 | 256 | +9.3 | +0.93 | -0.54% |
| shuffled 6 | 246 | +7.6 | +0.43 | +0.75% |
| shuffled 7 | 220 | +10.0 | +0.56 | +2.05% |

- The real advantage is below three of the five shuffled histories. There the order of the bars holds no trend, so it does not come from finding starts. Likely source, not tested: which coins are picked
  (volatility, the drift of a 60-day block, which the shuffle keeps).
- 32% of the trades win, median -3.35%, 7.6 days held. Without the 5 best of 254 trades the net is -0.02% and the difference +0.05 pp (BONK 2024-02 +82%). A signal came early in 3.6% of 1 505 uptrends.
- **Lesson for the 80% level:** the control "all coins at the same bar" is too weak for a model. A rule that ranks coins must also beat shuffled histories; added to `acceptance-levels-1225-spec.md`.
- 2026 stays closed. Do not re-test these features, targets, floors or caps on 2020-25.

### 2026-12-26 — the shuffled histories were defective; the objection is withdrawn
`shuffle-defect-1226-spec.md`. Against five fair histories (-2.73, -0.89, -0.29, -0.04, -0.08 pp) the real +0.86 pp of 2024-25 is above 5 of 5, so the added condition is met too. Status OPEN: the remaining objection is the weight of the 5 best trades. Next registered step: one look at 2026, the operator's decision.

### 2026-12-26 — look at 2026: NOT_PASSED, closed (`trend-picker-2026-1226-spec.md`)
Money -0.17 pp [-0.89, 0.63], p 0.39; above 3 of 5 fair histories.
