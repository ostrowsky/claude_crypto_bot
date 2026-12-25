# A separate BTC trend signal (2026-12-25)

- **Status:** pre-registered. Offline research; nothing in the bot changes. Code in `trader/btc_trend.py` (it needs the exit and the null tools there).
- **Operator, 2026-12-25:** «где сигналы BTC?», then «Yes, test it» to a BTC signal outside the shared coin limits.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.

## 1. The case and its cause
From 2026-12-22 20:30 UTC the bot blocked BTC 264 times and entered 0 times. At the start of the move (12-24 05:45, 47 577; then +6.4% with a 0.1% dip) the
correlation guard blocked it: ETH and BCH held both slots. An entry would have been closed within hours by the bot's exits. So the question is a signal with its own
slot and a long exit, not one more filter.

## 2. What is closed and is not re-tested
TM (daily BTC/ETH in/out by return, average, volatility, funding), TF-ENS, the 216-rule grid pooled over 93 coins, P6, lifting the RSI cap. Overlap, disclosed: HIGH5,
HIGH20 and REBOUND resemble entries of the 216 grid (`DON5`, `DON20`, `TURN2`); there they were judged on 93 coins together, never on BTC alone, and not with these exits.

## 3. Data and windows
BTCUSDT spot, 4h bars from 2017-11: the 15m archive to 2026-11-04, then public 4h klines. Missing 4h bars (exchange outages) are filled flat at the previous close.
- **Choice:** 2018-03-01 .. 2022-12-31. **Look:** 2023-01-01 .. 2026-12-21, once, one frozen pair of entry and exit. The case (12-22..25) is outside both.
- The look is **not blind**: everybody knows BTC of 2023-25, and TM and TF-ENS used it. A pass can only lead to a shadow signal in the bot, not to money.

## 4. Candidates: 4 entries x 2 exits
Decision at a 4h close, fill at the next open, one position at a time, 0.30% per round trip. sd = daily volatility of the last 60 days.
- `HIGH5`, `HIGH20`: the close is above every close of the previous 5 / 20 days.
- `REBOUND`: the close first gets 2 sd above the causal swing low.
- `SURGE`: a rise of at least 1.5 sd in 8 hours, no close below its starting close since, and at least 2 bars later the first close above every close since the surge; the
  surge is at most 5 days old. This one is shaped by the case, so the case is no evidence for it.
- Exits: `B` = `p6_depth.exit_b` (4 ATR, 6 ATR after three rising closes and +2 ATR, 85% lock, sale zone); `WIDE` = the close is 2.5 sd (at the entry) below the
  highest close since the entry. 2.5 sd is also the fall that ends a trend in the hindsight labels.

## 5. Measures
Trend = `p6_core.rises`: gain >= max(8%, 4 sd), >= 4 days, ended by a fall of 2.5 sd.
- **caught** — share of trends with a position open when one third of the rise is done;
- **kept** — share of the trends' log gain earned in position;
- **early / false** — share of signals in the first third of a trend / outside any trend;
- **net** — mean trade after costs; signals per year; time in position; full cycles are not required.
- **Control:** the same rule on shuffled BTC bars (`p6_null.shuffle`, 60-day blocks), which keep the drift, the size of the moves and the geometry and hold no trend to predict.
  300 worlds. The shuffle also removes volatility clustering; stated, not corrected.

## 6. Choice and verdict
Choice: eligible with caught >= 40% and >= 20 signals; the winner has the largest z of **kept** against its shuffled worlds. Nothing eligible -> STOP.
The look is taken for the winner whatever its z is, because the operator asked for the numbers; a weak z is reported.
- **SHADOW** — on the look caught >= 40%, kept above the 95th percentile of the worlds, net > 0 and above the 95th percentile of the worlds.
- **INFO_ONLY** — caught and kept hold, net does not.
- **NOT_PASSED** — otherwise. About 10 trends a year: a small real effect can fail, so this would mean "not shown", unless the value is at or below the worlds' median.

Beside the verdict: the other candidates on the choice window, years, and what the winner would have done on 12-22..25 (one case, no evidence).

## 7. Tests before the code (`trader/test_btc_trend.py`)
Gap filling; every entry on a hand-made path; no look-ahead; one position at a time; WIDE exit and its cost; caught / kept / early / false on a known path; the choice rule and the
verdict; the look needs a saved choice and opens once.

## 8. Log
### 2026-12-25 — choice on 2018-03..2022-12, written before the look
16 tests; `docs/audit/results/BTC_TREND_CHOICE.json`. 38 trends. Eligible: HIGH5|B, REBOUND|B, REBOUND|WIDE. Winner **REBOUND|WIDE**: caught 47% (shuffled bars 49%), kept 70%
(70%), early 20% (22%), false 54%, net +2.33% a trade (+1.27%, p95 +2.97), z of kept **0.29**. It is not distinguishable from the same rule on shuffled bars, so the expected
result of the look is NOT_PASSED.
Seen beside it, not chosen: `HIGH20|B` catches only 29% of the trends (below the 40% bar), but shuffled bars give 16% (p95 25%), signals in the first third 13% against 9% (p95 13%),
false 22%, net +2.81% (+1.59%, p95 +3.32). Best of 8 on one window, so an observation only; it is not looked at on 2023-26 here.

### 2026-12-25 — the single look, 2023-01..2026-12-21: NOT_PASSED
Code 7a483a7, `docs/audit/results/BTC_TREND_LOOK.json`. REBOUND|WIDE, 38 trends, 82 signals (21 a year), 11.6 days in a trade on average.

| | rule | shuffled bars: median (95th percentile) |
|---|---|---|
| caught at one third | 37% (bar 40%) | 50% (63%) |
| kept | 71% | 70% (74%) |
| time in position | 66% | 62% |
| signals in the first third | 12% | 24% (31%) |
| signals outside any trend | 59% | 52% (59%) |
| net per trade | +1.08%, median -2.00%, 38% positive | +0.92% (+2.03%) |

By year: 2023 +4.96%, 2024 +3.37%, 2025 -0.83%, 2026 -1.64%. It keeps 71% of the rises because it is in the market 66% of the time, not because it knows when. Caught and
early are below the worlds' median, so a useful early signal is refuted for this rule, not only "not shown". Do not re-test it, and do not re-test the other seven pairs on
2018-22; they were not looked at on 2023-26.
**The case (no evidence):** the rule bought on 12-19 at 46 935 and still held on 12-25, +5.9%; HIGH5 the same from 47 248. SURGE and HIGH20 gave no signal. So a long exit with its own slot
does hold such a move, but the same rule gives 59% false signals.

## 9. Second look: HIGH20|B on 2023-01..2026-12-21 (pre-registered 2026-12-25, operator: «Yes, check it»)
Frozen: entry at a 4h close above every close of the previous 20 days, exit B, everything else as in sections 3-5, the same 300 worlds. One look, `BTC_TREND_LOOK2.json`.
- **The 40% bar of caught is dropped for this look.** The rule failed it on 2018-22 (29%), so it can only be a rarer, later signal. Said before the look; the price is a new question: does it
  catch more trends than the same rule on shuffled bars?
- It is the second look at this window and the best of 8 on the choice window, so each comparison needs the value above at least **97.5%** of the worlds.
- **SHADOW** — caught and net each above 97.5% of the worlds, and net > 0. **INFO_ONLY** — caught passes, net does not. **NOT_PASSED** — caught does not pass. When caught is at or below the
  worlds' median the leftover is refuted, otherwise "not shown". Power is low: 38 trends, one more or less is 2.6 pp.
- After this look the BTC entry rules of section 4 are finished on this window, whatever the result.

### 2026-12-25 — second look: NOT_PASSED, not shown
Code 3b29062, `BTC_TREND_LOOK2.json`. HIGH20|B, 54 signals (14 a year), 7.8 days in a trade.

| | rule | shuffled bars: median (95th percentile) | share of worlds below |
|---|---|---|---|
| caught at one third | 18% (7 of 38) | 15% (24%) | 72% (needed 97.5%) |
| kept | 36% | 37% (43%) | 37% |
| signals outside any trend | 26% | 18% (26%) | 94% |
| net per trade | +1.41%, median -1.87%, 39% positive | +0.83% (+2.16%) | 78% (needed 97.5%) |

By year: 2023 +1.87%, 2024 +1.72%, 2025 +1.28%, 2026 +0.08%. The advantage of 2018-22 (29% against 16%) shrank to 18% against 15%. Above the median, so not refuted, but 38 trends cannot
show an effect of this size. The BTC entry rules of section 4 are finished on this window.
