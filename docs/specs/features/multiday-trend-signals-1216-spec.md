# Multi-day uptrend signals: enter at the start, exit at the end (2026-12-16)

- **Slug:** `multiday-trend-signals-1216`
- **Status:** pre-registered. Offline research; nothing in the bot changes.
- **Owner:** operator + Claude.
- **Trigger:** TRXUSDT 2026-12-05..16, about +10% in 11 days with daily moves of 0.7–3.6%. The bot recorded two
  short trades (+0.41%, +0.18%).
- **Operator, chat 2026-12-16 (goal update):** «найди правила, позволяющие сигнализировать о начале такого
  возрастающего тренда, даже если более кратковременные флуктуации пройдут незамеченными. ловить в начале
  многодневный возрастающий тренд и выходить из него в конце тренда — это цель сигнального бота».
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-07, TH-08, TH-10, TH-11, TH-13.

## 1. What is already known

| test | what it covered | what it leaves open |
|---|---|---|
| 2b086d1 (2026-07-13), daily trend-start alert | 420 days, 105 coins; +7d mean −1.6..−2.0% | judged at a FIXED +7 days, no trend exit |
| MD-U (10-28) | 20-day breakout, dip, volume; top-100 spot; fixed hold of 2/5/10 days | fixed hold, no trend exit |
| TF-ENS (11-18) | Donchian ensemble with a trailing stop, top-20 pairs, 2024–25; no better than random timing | a portfolio with 10% exposure, not per-coin signals on the bot's 93 coins |
| trend-start-detector (08-20) | ML on 1h bars, 419 days: +20% moves rankable across coins (which), not in time (when) | no exit, no longer history |
| 12-11 TA on 1d/1w/1M | costs are 1–10% of the move; lag-1 autocorrelation ≈ 0 | — |

The prior is low. A ZigZag finds "trends" in a pure random walk too: with a reversal of R, up-legs have an
exponential size with mean R. So finding trends in hindsight proves nothing; only a causal entry and exit does.

## 2. Data

- The bot's 93 coins. 15m bars from `trader/runtime/history_bh` (to 2022) and `trader/runtime/history` (2023 to
  2026-11-04), extended to 2026-12-15 by `history/<sym>_15m_419d.csv`. Data files are read, no trader module is
  imported.
- Bars are aggregated to 4h (UTC). A 4h bar needs at least 12 of its 16 bars, otherwise it is missing.
- **Survivorship:** today's watchlist holds coins that survived, so absolute results of the early years are too good.
  The delay control (§6) uses the same coins and the same months and is not affected. The winner is also run on every
  pair in the store, delisted included, as a reference.
- **Train:** 2018-01-01 .. 2023-12-31. **Test:** 2024-01-01 .. 2026-12-15, opened once, for one frozen rule.
- **Disclosure:** 2023–2025 was seen by MD-U and TF-ENS, and 2025-05..2026-07 by the July alert, with other rules.
  The TRX case lies in the test window; it shaped the trend definition (§3) and no rule.

## 3. The target, defined in hindsight and used only for scoring

- σ = standard deviation of daily log returns over the trailing 60 days (at least 30), clipped to [1%, 12%], taken at
  the trough.
- An up-leg runs from a trough to the highest 4h close before the price falls 2.5σ (log) from that peak.
- It is a **multi-day uptrend** when the gain is ≥ max(8%, 4σ) and the trough-to-peak time is ≥ 4 days.
- An unfinished last leg is not scored.

## 4. Candidate rules (216)

Everything is computed from closes up to the decision bar; the fill is the next 4h bar's open. Windows are in days.

| part | options |
|---|---|
| entry (9) | `DON5` `DON10` `DON20`: close above the highest close of the previous N days · `MA7_25` `MA3_10`: the fast average crosses above the slow one while the close is above the fast one · `TURN2` `TURN3`: the close rises 2σ / 3σ above the lowest close of 20 days · `GRIND4` `GRIND6`: a steady climb, regression of log price over N days with R² ≥ 0.7 and a fitted rise ≥ 0.5σ·√N |
| filter (3) | `F0` none · `F1` at least half of the watchlist is above its 25-day average · `F2` the coin's 7-day return is above the watchlist median |
| exit (4) | `TR2` `TR3`: the close falls 2σ / 3σ from the highest close since entry · `MA10`: the close falls below the 10-day average · `DL5`: the close falls below the lowest close of the previous 5 days |
| cadence (2) | `H4` decide on every 4h bar · `D1` decide once, on the last 4h bar of the UTC day |

- `MA`, `TURN` and `GRIND` fire only when the condition becomes true; `DON` fires on any new high while flat.
- `MA10` and `DL5` also carry the 3σ trailing stop.
- One position per coin; no entry on the bar of an exit.
- **Cost:** 0.30% per round trip.

## 5. What is measured

- **early coverage** — share of uptrends in which the rule holds a position at the moment one third of the move is
  done. Its base rate is the share of time in position, and the lift is printed beside it.
- **captured share** — part of the trend's log gain earned while in position.
- **signals per day** for 93 coins.
- **net return per trade**, mean and median, share of trades that fall inside an uptrend.
- **excess per trade** — net log return minus (bars held × the coin's mean log return per bar in that calendar year).
  It removes the drift that any long position earns.

## 6. Selection and verdict

**Train.** A candidate is eligible when early coverage ≥ 40%, signals ≤ 3 a day, and trades ≥ 300. Among the eligible
the winner has the largest t-statistic of the excess per trade, clustered by entry month. It is admitted when:
1. the mean net return per trade has a 95% lower bound > 0 (bootstrap by entry month, 2 000 draws);
2. the mean excess is above the 95th percentile of the **delay control**: the same entries on the same coin delayed
   by 7–60 days, the same exit, 200 draws. Delays only: an earlier shift would use the future.
3. the mean excess is > 0 in at least 4 of the 6 years.

Nothing admitted → STOP: the test is not opened, and the trade-off table from train is the answer.

**Test, one look, k = 1.** Verdicts:
- **ACCEPT** — conditions 1 and 2 hold, early coverage ≥ 40% and signals ≤ 3 a day. Next step: shadow in the bot
  behind a flag, by the operator's decision.
- **SIGNAL ONLY** — condition 2, coverage and signal rate hold, condition 1 fails: the rule marks trend starts better
  than chance, but following it does not pay.
- **REJECT** — otherwise.

Reported beside the verdict and not part of it: each year; the winner on all pairs with the delisted ones; the bot's
own trades since 2026-03-01 measured with the same trend labels; the TRX case.

## 7. Tests before the code (`files/test_multiday_trend_1216.py`)

1. 15m → 4h aggregation and the 12-bar rule.
2. σ uses past days only, and its clipping.
3. Labels: size, duration, a shallow pullback does not end the trend, the unfinished leg is dropped.
4. Each entry on a hand-made path; the rising edge.
5. No look-ahead: changing later closes does not change earlier signals.
6. Simulation: fill at the next open, trailing stop from the highest close, no entry on the exit bar, cost, daily
   cadence, missing bars, end of data.
7. Metrics: early coverage at one third, captured share, exposure.
8. The delay control never moves an entry earlier.
9. Selection: each eligibility rule, the winner, STOP; the test needs an admitted winner and opens once.

## 8. Log

### 2026-12-16 — code, before any result

`files/multiday_trend.py`, `files/_backtest_multiday_trend.py`, `files/test_multiday_trend_1216.py`: 24 of 24 tests failed
before the code (no modules), 24 of 24 pass after it. Two details the text left open, fixed here:
- an uptrend counts as caught early when the position is open at the bar where one third of its log gain is done; a
  position opened before the trough and still open counts too;
- equal closes at a low move the trough to the last of them.

### 2026-12-16 — train 2018–2023: winner admitted, before the test was opened

2 079 uptrends (median +43%, 11.8 days). 7 of 216 candidates are eligible. Winner `H4|F1|DON5|TR3`, code 114f923:
- n 2 497, 2.5 signals a day; net per trade +9.62% [+3.21, +17.30], median −3.74%, 41% positive;
- mean excess +1.891% against the delay control's median +0.822% and p95 +1.403%, but t = 0.94;
- early coverage 45% against 43% of time in position (lift 1.06), captured share 58%;
- excess by year: 2019 +3.51, 2020 +8.20, 2021 +0.87, 2022 +2.73, 2023 −0.06; no trades in 2018.

Result `docs/audit/results/MDT_TRAIN.json`. The operator approved the single test look in chat on 2026-12-16.

### 2026-12-16 — test 2024-01..2026-12-15, the single look: REJECT

`H4|F1|DON5|TR3`, code 114f923, 2 172 uptrends (median +36%, 10.2 days), result `docs/audit/results/MDT_TEST.json`.

| | train 2018–23 | test 2024–26 |
|---|---|---|
| trades, signals a day | 2 497, 2.5 | 3 156, 2.96 |
| early coverage / time in position | 45% / 43% | **36% / 37%** |
| captured share | 58% | 53% |
| net per trade, mean [95%] | +9.62% [+3.21, +17.30] | **−0.71% [−5.45, +4.25]** |
| median, share positive | −3.74%, 41% | −7.01%, 33% |
| excess per trade, t | +1.89%, 0.94 | −0.56%, −0.25 |
| delay control median / p95 | +0.82 / +1.40 | −1.00 / −0.60 |

Net by year: 2024 +3.36%, 2025 −6.53%, 2026 +1.44%.

- **REJECT by §6:** early coverage 36% < 40%. The delay control is beaten by a hair (−0.562 vs −0.595), the net lower bound
  is < 0. Early coverage equals the time in position, so the rule marks the start of a trend no better than chance.
- **TRX 12-05..16:** no signal. The first 5-day high came on 12-12 at 0.2724, when about 70% of the rise to 0.2809 was
  done, and fewer than half of the coins were above their 25-day average.
- **The bot on the same labels since 2026-03-01** (542 uptrends, 7 008 trades, median hold 2.1 h): in position at the first
  third in 16.8% of them, captured share 6.7%, time in position 3.7%. It enters trends early more often than its exposure
  alone would give, and leaves within hours. Descriptive only; times are rounded to 4h bars.
- **Not run:** the reference on all pairs with the delisted ones (§2). It could only lower the absolute numbers.
- The other 215 candidates were not looked at on the test. Do not re-test this grid on these years.

### 2026-12-16 — correction after the GPT review: label bug, and the wording "no better than chance"

GPT reviewed this study and reproduced its numbers. Its findings were checked here; the verdict stays **REJECT**.

- **Bug in `label_trends` (fixed, test first).** One 4h bar that fell from the peak to or below the trough reset the
  state before the finished uptrend was recorded. Lost: 2 uptrends on train (2 079 → 2 081), 8 on test (2 172 → 2 180).
  The train selection rerun with the fixed labels gives the same 7 eligible candidates and the same winner. The
  winner's test early coverage moves 36.37% → 36.33%, captured share 52.6% unchanged. Trades and money do not depend
  on the labels. `MDT_TRAIN.json` and `MDT_TEST.json` keep the values of the original run.
- **"Marks the start no better than chance" was too strong.** The early-coverage metric also counts positions opened
  before the trough: on test, of 790 early hits 227 were already open before the trough, 164 were signalled on the bar
  that reached the first third, and 399 (18% of uptrends) were fresh entries. Share of entries decided between the
  trough and the first third (labels before the fix; delays 7–60 days, 15 draws):

| | rule | delayed entries, mean (max) | any bar |
|---|---|---|---|
| train 2018–23 | 20.5% | 11.8% (13.0%) | 10.7% |
| test 2024–26 | 12.6% | 8.4% (9.2%) | 8.0% |

  So the rule does sense trend starts, about 1.5 times more often than delayed entries. It does not pay: 87% of the test
  entries are elsewhere and the mean trade is −0.71%. This cut is **post hoc** and is not a new look for a verdict.
- **Full cycle.** A fresh early entry that also exits within 24 h of the peak: 123 of 2 172 uptrends (5.7%); the median
  exit comes 52 h after the peak, 13% below it. This metric is closer to the operator's goal than early coverage and
  should be pre-registered in the next test.
- **Also not run:** a portfolio with shared capital.
- **GPT's own rule** (24-hour high, 2–3 ATR trailing exit on 4h bars; 2026 data), rechecked read-only: no edge shown.
  - 8.5% of its signals are early by its own label, against 8.1% of all bars.
  - Mean trade over all signals: 2 ATR −0.89% [−2.10, +0.34], 3 ATR −1.56% [−3.43, +0.50]; the same entries delayed
    give −0.99% and −1.55%.
