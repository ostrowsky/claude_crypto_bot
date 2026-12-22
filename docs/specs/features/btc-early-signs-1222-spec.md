# BTC surge of 2026-12-22: why the bot was silent, and was there an early sign (2026-12-22)

Operator: "BTC started rising 2 hours ago, look for early signs; the bot reacted with other coins but not BTC; find the cause."
Research only: no change of the bot. Rules of section 3 were written after ONE case was seen and before any history was read for them.

## 1. The case (UTC, Binance)
- 19:53-19:59: first wave. Perp volume 704 contracts in a minute (usual 20-150), 74% taker buys. By 20:00 97% of the watchlist was up since 19:30, median
  +0.90%, BTC only +0.44%. The bot entered RUNE and DOGE at 20:01.
- 20:25-20:29: BTC 45 561 -> 46 602, open interest +1.4%. High 49 588 at 22:15 (+6.4% from 46 602).
- Open interest, long/short ratios and the Coinbase premium showed nothing before 20:25.

## 2. Why the bot did not signal BTC
20:30:08 UTC, price 46 602: BTC fired TWO rules, surge and impulse. The chain:
1. surge outranks impulse in `monitor.py`, so the mode is `impulse_speed`;
2. `impulse_speed` is paused (14-day mean -0.031% on 25 trades), so it is renamed `trend`;
3. `trend` has a cap RSI <= 72 (`TREND_15M_QUALITY_RSI_MAX`); BTC had 78.7: blocked.
INJ fired impulse ONLY on the same bar, kept the mode `impulse`, which has no such cap, and was entered with RSI 75.3.
Later 1h candidates: ML goal gate 21:11 (0.0024 < 0.0030), ranker veto 21:39, chop filter 22:02 (ADX 17).

## 3. Questions on 2018-2025, 15m bars, watchlist coins (2026 is not read)
99.17% intervals (0.05 / 3, two-sided by whole months resampled). One pass, no other threshold decides.
- **Q1, market-wide move before BTC.** Event: over the last 2 bars at least 90% of the coins (>= 30 with data) are up, their median is >= +0.7%, and BTC made
  at most 0.6 of the median; first event in 4 h. Outcome: BTC return over the next 4 h minus the mean of 20 bars of the same month closest by BTC's own
  30-minute return and one-day volatility, none within 4 h of an event. **SIGN** if the lower bound > 0. Also: share of BTC surges (+2% in an hour)
  with an event in the hour before, against the share of ordinary hours, and how often an event is followed by a surge.
- **Q2, does BTC go on after its own impulse?** Bars where the bot's impulse rule fires on BTC. Entry at the close, the bot's trail (k 2, floor 1.2%, 96 bars),
  0.2% costs, minus the mean BTC drift of that month over the same hold. **CONTINUES** if the lower bound > 0.
- **Q3, the routing.** All coins, bars where impulse fires. A = surge fires too and RSI > 72 (blocked today while the mode is paused), B = impulse only
  (entered today). Same exit and costs, minus the mean of the coins over the same bars. **FIX_SUPPORTED** if A minus B has a lower bound > -0.10 pp (not
  worse than what the bot already accepts) AND the mean of A is above 0.
Limits: today's watchlist (survivors) in all groups; other gates are not replayed; bull-day relaxations are off.

## 4. Results
One run, 93 coins (`docs/audit/results/BTC_EARLY_SIGNS.json`). Before it only the speed of the script was changed (indicators computed in one pass and
tested equal to the bot's), no rule.
- **Q1: SIGN by the rule, but not usable.** 3 388 events. BTC over the next 4 h minus matched bars +0.13 pp [+0.03, +0.23]; 24 h +0.23 [-0.11, +0.64].
  This is below the 0.2% round trip. BTC surges had such an event in the hour before in 4.5% of cases, ordinary hours in 4.8%: it does not announce
  surges. After an event BTC touches +2% within 4 h in 9.9% of cases, after any bar in 8.1%.
- **Q2: NOT_SHOWN.** 89 BTC impulses: +0.03 pp [-0.72, +0.89], 39% winners, median -0.52%.
- **Q3: FIX_NOT_SUPPORTED.** A (blocked today) 2 170 bars: -0.35 pp [-0.50, -0.18], negative in all 8 years. B (entered today) 8 647: -0.38 [-0.47, -0.29].
  A minus B +0.03 [-0.14, +0.23]. The RSI cap does not lose money here; the impulse entry itself loses, with this exit. This is a short exit (a day at most), not
  the multi-day goal.

## 5. What did come before this BTC surge (looked up after the run, one case, no base rate)
- 19:50-19:55: **Zcash +5.5% in 5 minutes on 7.7 M USDT against about 0.3 M in the bars before**, 35 minutes before BTC; +16% by 20:10. BTC +0.3% then.
- The press links both moves to Anthropic's publication of cryptography notes that name Bitcoin and Zcash. The link is likely, not proven.
- ZEC is not in the bot's 93 coins, and the bot reads no news. A rule "news coin jumps, then BTC" is not tested.

## 6. Side finding: the ML goal gate fell back to the old rule on 2026-12-22
The nightly run started 01:30 local on 12-22 and was still running 22.5 h later, with 44 minutes of CPU used by its main process: the machine is at 100% load from other programs. The goal
model is trained after the rl_memory step, whose last line is from 17:38, so its floor passed 36 h at 21:39 UTC and the gate used the old rule. The ranker retrain hit its
15-minute limit. While the run lasts, the next night's run does not start (IgnoreNew). Proposed, not done: train the goal model right after the ML signal model.

## 7. Truth Harness
TH-01: event share is shown next to the share of ordinary hours. TH-03: rules use closed bars only; the case itself is outside the tested years. TH-08: all three negative
answers are recorded with numbers. TH-13: the block chain was read from the bot's own events. Validation: `files/test_btc_early_signs.py` (6 tests).
