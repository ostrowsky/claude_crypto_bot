# Two-stage alerts: a wide detector and a second model that removes false signals (2026-12-26)

- **Status:** done, Q1-Q5 all failed on 2020-23; 2024-26 not opened. Offline research in `trader/alert_cascade.py`; nothing in the bot changes.
- **Operator, 2026-12-26:** «ложные сигналы будет фильтровать вторая модель. можно сделать такой ансамбль?» GPT reported such an ensemble (A..E + CatBoost, 659 coins). This checks the idea on our data with the
  control GPT did not run: shuffled histories. GPT's code and files are not read.
- **Level:** trial signal, 80% + 4 of 5 shuffled histories (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Known relatives, disclosed:** the trend picker (one model on all bars of 93 coins, lost to shuffled histories) and the rule library. New here: the model judges only the signals of a wide detector, on all pairs.

## 1. Data and the first stage
All pairs of our 15m archive incl. delisted, 4h bars, 2017-11 .. 2023-12. **2024-26 are not used.** Fill at the next open, cost 0.30%, no capital limit, exits: `p6_depth.exit_b`.
- **P6** frozen (`p6_core.entries`).
- **A**, my reading of "repeated activation": an unconfirmed watch stays alive for 18 more bars while its swing low holds; the first bar that meets P6's confirmation becomes a signal.
- **D**, my reading of "breakout after a correction": first close above the 12 previous closes, after a fall of at least 1 daily volatility from the 42-bar high to the low of those 12 bars; not within 6 bars of the last one.

These are re-creations: the numbers need not equal GPT's.

## 2. The second stage
CatBoost with the bot's settings (300 trees, depth 4, step 0.05, seed 42), target = entry in the first third of a multi-day uptrend. Features: the picker's 18 own and 8 market ones (market = all pairs) and the source.
One model a year for 2020, 2021, 2022, 2023, trained on signals older than the year by 120 days. A signal is kept when its score is above the quantile of the previous 90 days' scores (same model), so nothing later is used.

## 3. Judgement, 2020-2023
- **Uptrend start caught** = at least one early signal in that uptrend. **Random thinning** with the same share kept: 1 - (1 - p)^m per uptrend with m early signals, exact.
- **Q1, does the model separate?** Half of the alerts kept: starts kept minus random thinning, and AUC. Passes when above at least 4 of 5 shuffled histories.
- **Q2, GPT's goal:** half of the false alerts removed with at least 95% of the full cycles kept.
- **Q3, usable alerts:** the best 1.5 a day (at most 2). Passes when mean net > 0, money minus all first-stage signals of the same day > 0 in 80% of month draws, and that money is above 4 of 5 shuffled histories.
- Beside it: the first stage itself (coverage, share early, signals a day) on real and shuffled histories; keep shares of 72%, 25%, 10%; the bypass "P6 and A pass, the model filters D".

If Q3 passes, the next step is one look at 2024-25, the operator's call. If it fails, 2024-25 stays closed for this ensemble.

## 4. Tests before the code (`trader/test_alert_cascade.py`)
A and D use closed bars only and do not change when later bars change; A never repeats a P6 signal; training rows end 120 days before the year; the threshold uses earlier days only; random thinning; uptrends are counted once; cap of 2 a day.

## 5. Log
### 2026-12-26 — result on 2020-2023 (code 7e7691a, `ALERT_CASCADE.json`): Q1 no, Q2 no, Q3 no
| | real | five shuffled histories |
|---|---|---|
| first stage: alerts a day | 77 | 84-85 |
| first stage: uptrend starts caught | 76.5% | 77.1-79.8% |
| first stage: share early | 15.0% | 12.7-13.4% |
| AUC of the second model | 0.640 | 0.690-0.733 |
| half of the alerts kept: starts kept minus random thinning | +8.0 pp | +21.5..+26.5 |
| half kept: false alerts removed / full cycles kept | 51% / 78.6% | 54-55% / 86-89% |
| best 1.5 a day: money minus the day's signals | +0.65 pp [-0.15, 1.44], p 0.85 | +0.86..+2.83 |

- **Catching 3 of 4 starts needs no knowledge of the market:** with 77 alerts a day the same share is caught where the order of the bars is random.
- The second model does better than random thinning, but it does that better still on shuffled histories: it learns the place above the last low, not the future of the coin.
- Best 0-2 a day: 788 alerts in four years (0.54 a day), 27.7% early, net +3.51%, median -2.92%; 3.1% of the starts and 2.1% of the full cycles are kept. Ahead of none of the five shuffled histories.
- Bypass "P6 and A pass": 86% of the cycles kept, false alerts only 42% fewer; again worse than on shuffled histories.
- 2024-26 stay closed for this ensemble.

### 2026-12-26 — exploratory, written after the verdict
The mean trade of ALL first-stage alerts is higher on the real history (+2.42%) than on every shuffled one (+0.25..+1.53). `alert_cascade.py ordinary` asks whether this comes from the entries:
alerts minus ordinary bars (every 11th, not within 6 bars after an alert) of the same month, same exit. It decides nothing.

## 6. GPT's model B (third report, 2026-12-26), registered before its first run
GPT changed the target of the second model to a full cycle (early entry and a profitable sale near the peak), lets P6 and A pass, keeps the best 35% of the rest, and reports 54.5% of false alerts removed with 96.3% of the
cycles kept. Same data, folds, features and shuffled histories as above; `trader/alert_cascade_full.py`; 2024-26 not used.
- **Q4, does the forecast of a cycle separate?** Cycles kept minus random thinning of the filtered stream with the same count in every month. Passes when above at least 4 of 5 shuffled histories.
- **Q5, usable alerts:** the best 1.5 a day by this score, no bypass; same conditions as Q3.
- Reported beside it: false alerts removed next to alerts removed, cycles kept by the bypass alone.
- Tests: `trader/test_alert_cascade_full.py`.

### Ordinary bars, exploratory (`ALERT_CASCADE_ORDINARY.json`)
Money of the alerts minus ordinary bars of the same month, 80% interval: all -0.64 pp [-0.96, -0.32], D -0.81 [-1.17, -0.45] (negative in all four years), P6 and A +0.07 [-0.25, 0.39], P6 +0.42 [-0.03, 0.86].
So the +2.42% mean is the market of 2020-23 and the patient exit, not the detector: an ordinary bar gives +1.95%, on shuffled histories +0.75..+1.02%. The order of real bars helps HOLDING, not these entries. The P6 line
is not a reason to reopen it: against bars in the same position 2024-25 gave +0.12 pp [-0.31, 0.59].

### 2026-12-26 — model B (code 9249f25, `ALERT_CASCADE_FULL.json`): Q4 no, Q5 no
| | real | five shuffled histories |
|---|---|---|
| false alerts removed / all alerts removed | 55.1% / 51.8% | 56.2-56.5% / 52.2-52.5% |
| full cycles kept, minus random thinning | 80.3%, +17.8 pp | 82.7-85.1%, +22.5..+24.2 pp |
| AUC for a full cycle | 0.705 | 0.734-0.745 |
| best 1.5 a day: net; money minus the day's alerts | +3.28%; +0.44 pp [-0.17, 1.05] | -0.46, +0.43, +1.48, +1.56, +2.16 pp: ahead of 2 of 5 |

"54.5% of false alerts removed" comes from sending 53.5% fewer alerts; it is not a skill of the model. Its gain over random thinning is real as arithmetic, and larger still where nothing can be predicted.
**Closed on 2020-23:** this detector set with a CatBoost filter on these price features, for both targets. Do not re-test other shares, bypasses or thresholds. Every further filter must be shown next to five shuffled histories.

### 2026-12-26 — correction: "minus all signals of the same day" is a flattering benchmark
Found while reviewing GPT's fourth report. Taking simply the FIRST two alerts of a UTC day, with no model, gives +0.23 pp against the day's alerts on the real history and +0.52..+1.48 on the shuffled ones (P6 and A first inside a bar), but
-0.42 and -0.36..+0.44 pp against the alerts of the same 4h bar: an alert that comes earlier in the day also takes the rise of that day. Q3 and Q5 above used the same benchmark and took the first two alerts above the floor, so
their money figures are too good. Both verdicts were "failed" and stay. From now on alerts are compared with alerts or ordinary bars of the SAME BAR.
